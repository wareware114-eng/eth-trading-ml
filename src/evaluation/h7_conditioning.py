"""H7 週末流動性とETH/BTCボラ比レジームによる条件付け (研究計画v2).

(a) TSMOM14保有中の日次PnLが週末 (土日) と平日で違うか。
(b) ETH/BTC 30日RV比レジーム (拡大中央値で二分) でTSMOM14の成績が違うか。
採用バー: 差が >=5bp/日 かつ 前後半 (2020-22 / 2023-26) で同符号。族-wiseの多重検定に注意。
使い方: python -m src.evaluation.h7_conditioning
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.evaluation.h1_ensemble_momentum import tsmom14_pos, run_strategy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default="data/processed/panel_daily.parquet")
    ap.add_argument("--out-result", default="experiments/h7_result.json")
    a = ap.parse_args()
    panel = pd.read_parquet(a.panel); panel.index = pd.to_datetime(panel.index)
    eth = panel["ETHUSDT"].dropna().sort_index()
    btc = panel["BTCUSDT"].reindex(eth.index)
    pos = tsmom14_pos(eth)
    pnl = run_strategy(eth, pos, 0.0010)
    long_days = pos.shift(1).fillna(0) > 0
    df = pd.DataFrame({"pnl": pnl, "long": long_days, "dow": eth.index.dayofweek}, index=eth.index)
    df = df[df.index >= "2020-03-01"]
    out = {}
    # (a) 週末 vs 平日 (ロング保有日のみ)
    ld = df[df["long"]]
    for half, sub in [("2020_22", ld[ld.index < "2023-01-01"]), ("2023_26", ld[ld.index >= "2023-01-01"]), ("all", ld)]:
        we = sub[sub["dow"] >= 5]["pnl"]; wd = sub[sub["dow"] < 5]["pnl"]
        out[f"weekend_{half}"] = {"weekend_mean_bp": float(we.mean() * 1e4), "weekday_mean_bp": float(wd.mean() * 1e4),
                                  "diff_bp": float((we.mean() - wd.mean()) * 1e4), "n_weekend": int(len(we)), "n_weekday": int(len(wd))}
    # (b) RV比レジーム
    r_eth = np.log(eth / eth.shift(1)); r_btc = np.log(btc / btc.shift(1))
    ratio = r_eth.rolling(30).std() / r_btc.rolling(30).std()
    med = ratio.expanding(min_periods=365).median()
    regime_high = (ratio > med).shift(1).fillna(False)
    df["high"] = regime_high.reindex(df.index).fillna(False).astype(bool)
    for half, sub in [("2020_22", df[df.index < "2023-01-01"]), ("2023_26", df[df.index >= "2023-01-01"]), ("all", df)]:
        hi = sub[sub["high"]]["pnl"]; lo = sub[~sub["high"]]["pnl"]
        out[f"rvratio_{half}"] = {"high_mean_bp": float(hi.mean() * 1e4), "low_mean_bp": float(lo.mean() * 1e4),
                                  "diff_bp": float((hi.mean() - lo.mean()) * 1e4)}
    a_ok = abs(out["weekend_all"]["diff_bp"]) >= 5 and np.sign(out["weekend_2020_22"]["diff_bp"]) == np.sign(out["weekend_2023_26"]["diff_bp"])
    b_ok = abs(out["rvratio_all"]["diff_bp"]) >= 5 and np.sign(out["rvratio_2020_22"]["diff_bp"]) == np.sign(out["rvratio_2023_26"]["diff_bp"])
    out["verdict"] = {"weekend_effect_adoptable": bool(a_ok), "rvratio_effect_adoptable": bool(b_ok)}
    Path(a.out_result).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out_result).write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
