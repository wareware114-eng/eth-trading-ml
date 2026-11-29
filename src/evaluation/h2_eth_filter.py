"""H2-E: H2の知見をETH予測へ縮小した検証 (ユーザーの取捨選択指示による派生仮説).

H2本体 (複数銘柄L/Sポートフォリオ) はETH専用マンデート外として採用しない。
移転可能な知見は1つだけ: 「fundingが相対的に高い銘柄はその後アンダーパフォームする」。
ETH版: ETHの7日平均fundingの銘柄間パーセンタイル順位が高い (= 混雑ロング) 週は
TSMOM14のロングを見送るフィルタとして機能するか。

判定基準 (事前登録): 2025-26で Sharpe改善 >= +0.10 かつ 全期間Sharpeの悪化 <= 0.05。
使い方: python -m src.evaluation.h2_eth_filter
出力: experiments/h2_eth_filter_result.json
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.evaluation.h1_ensemble_momentum import tsmom14_pos, run_strategy, metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--funding", default="data/processed/perp_funding_daily.parquet")
    ap.add_argument("--panel", default="data/processed/panel_daily.parquet")
    ap.add_argument("--out-result", default="experiments/h2_eth_filter_result.json")
    a = ap.parse_args()
    fund = pd.read_parquet(a.funding); fund.index = pd.to_datetime(fund.index)
    fund7 = fund.rolling(7).mean()
    eth_rank = fund7.rank(axis=1, pct=True)["ETHUSDT"]
    panel = pd.read_parquet(a.panel); panel.index = pd.to_datetime(panel.index)
    close = panel["ETHUSDT"].dropna().sort_index()
    rank = eth_rank.reindex(close.index)
    # 週次判定日 (tsmom14_pos と同じ i%7==0) のランクでフィルタ
    pos_base = tsmom14_pos(close)
    crowded = pd.Series(False, index=close.index)
    cur = False
    for i in range(len(close)):
        if i % 7 == 0:
            r = rank.iloc[i]
            cur = bool(not np.isnan(r) and r >= 2 / 3)
        crowded.iloc[i] = cur
    pos_filt = pos_base.where(~crowded, 0.0)
    result = {}
    for label, pos in [("tsmom14", pos_base), ("tsmom14_eth_rank_filter", pos_filt)]:
        pnl = run_strategy(close, pos, 0.0010)
        row = {}
        for wname, mask in [("all", close.index), ("2025_26", close.index[close.index >= "2025-01-01"])]:
            m = metrics(pnl.loc[mask], pos.loc[mask])
            row[wname] = {"sharpe": m["sharpe"], "total_return": m["total_return"], "max_dd": m["max_dd"]}
        result[label] = row
    # イベントスタディ: 混雑週 vs 非混雑週のETH翌7日リターン (週次判定日, 非重複)
    ret = np.log(close / close.shift(1))
    fwd7 = ret.rolling(7).sum().shift(-7)
    dec_days = close.index[::7]
    ev = pd.DataFrame({"rank": rank.loc[dec_days], "fwd7": fwd7.loc[dec_days]}).dropna()
    hi = ev[ev["rank"] >= 2 / 3]["fwd7"]; lo = ev[ev["rank"] < 1 / 3]["fwd7"]
    result["event_study"] = {"n_weeks": int(len(ev)), "n_crowded": int(len(hi)),
                             "fwd7_crowded_mean": float(hi.mean()), "fwd7_low_mean": float(lo.mean()),
                             "spread": float(lo.mean() - hi.mean())}
    gain = result["tsmom14_eth_rank_filter"]["2025_26"]["sharpe"] - result["tsmom14"]["2025_26"]["sharpe"]
    allchg = result["tsmom14_eth_rank_filter"]["all"]["sharpe"] - result["tsmom14"]["all"]["sharpe"]
    result["verdict"] = {"sharpe_gain_2025_26": float(gain), "sharpe_change_all": float(allchg),
                         "adopt_filter": bool(gain >= 0.10 and allchg >= -0.05)}
    Path(a.out_result).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out_result).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
