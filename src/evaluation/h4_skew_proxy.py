"""H4プロキシ: Deribit約定履歴から 25Δスキューとターム構造を近似再構築し、
TSMOM14 のクラッシュ・フィルタとして検証する (研究計画v2 H4 の縮小版).

注意: これは約定ベースの近似であり、クォート/OI加重の本物のサーフェスではない。
再構築: 日次で、フロント限月 (満期7〜45日) の約定について Black-Scholes デルタを計算し、
|Δ|∈[0.15,0.35] のプット/コールのIV中央値から RR = IVcall − IVput を作る。
ターム構造: ATM (|log(K/S)|<0.05) IV の「バック限月 (45〜120日) − フロント限月」。
フィルタ: TS反転 (slope<0) または RR の5日変化が過去1年90%ile超 → 翌週 TSMOM ロング半減。
判定 (計画の基準を日次フィルタ向けに適用): 2023-26で トリガー日数 10〜300、
CVaR95 (日次PnL下位5%平均) の改善 >=10%、Sharpe低下 <=0.1 を全て満たせば採用候補。
使い方: python -m src.evaluation.h4_skew_proxy
"""
import argparse, glob, json, re, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.evaluation.h1_ensemble_momentum import tsmom14_pos, run_strategy

PAT = re.compile(r"ETH-(\d{1,2}[A-Z]{3}\d{2})-(\d+(?:\.\d+)?)-([CP])")


def bs_delta(S, K, T, iv_pct, cp):
    iv = iv_pct / 100.0
    if T <= 0 or iv <= 0:
        return np.nan
    d1 = (np.log(S / K) + 0.5 * iv * iv * T) / (iv * np.sqrt(T))
    return norm.cdf(d1) if cp == "C" else norm.cdf(d1) - 1.0


def build_daily() -> pd.DataFrame:
    rows = []
    for f in sorted(glob.glob("data/cache/deribit_trades/ETH_*.parquet")):
        day = pd.Timestamp(f.split("ETH_")[1].replace(".parquet", ""), tz="UTC")
        df = pd.read_parquet(f)
        if df.empty or "index_price" not in df or df["index_price"].isna().all():
            continue
        m = df["instrument_name"].str.extract(PAT)
        df["expiry"] = pd.to_datetime(m[0], format="%d%b%y", utc=True)
        df["strike"] = m[1].astype(float)
        df["cp"] = m[2]
        df = df.dropna(subset=["expiry", "iv", "index_price"])
        df["dte"] = (df["expiry"] - day).dt.days
        S = float(df["index_price"].median())
        front = df[(df["dte"] >= 7) & (df["dte"] <= 45)]
        back = df[(df["dte"] > 45) & (df["dte"] <= 120)]
        if len(front) < 20:
            continue
        T = front["dte"] / 365.0
        front = front.assign(delta=[bs_delta(s, k, t, iv, cp) for s, k, t, iv, cp
                                    in zip(front["index_price"], front["strike"], T, front["iv"], front["cp"])])
        puts = front[(front["cp"] == "P") & (front["delta"].abs().between(0.15, 0.35))]
        calls = front[(front["cp"] == "C") & (front["delta"].abs().between(0.15, 0.35))]
        atm_f = front[(np.log(front["strike"] / front["index_price"]).abs() < 0.05)]
        atm_b = back[(np.log(back["strike"] / back["index_price"]).abs() < 0.05)]
        rows.append({"date": day,
                     "rr25": float(calls["iv"].median() - puts["iv"].median()) if len(puts) >= 3 and len(calls) >= 3 else np.nan,
                     "ts_slope": float(atm_b["iv"].median() - atm_f["iv"].median()) if len(atm_f) >= 3 and len(atm_b) >= 3 else np.nan,
                     "n_trades": int(len(df))})
    return pd.DataFrame(rows).set_index("date").sort_index()


def cvar95(pnl: pd.Series) -> float:
    k = max(1, int(len(pnl) * 0.05))
    return float(pnl.nsmallest(k).mean())


def sharpe(pnl: pd.Series) -> float:
    return float(pnl.mean() / pnl.std() * np.sqrt(365)) if pnl.std() > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default="data/processed/panel_daily.parquet")
    ap.add_argument("--out-result", default="experiments/h4_result.json")
    ap.add_argument("--out-series", default="experiments/h4_skew_series.csv")
    a = ap.parse_args()
    daily = build_daily()
    daily.to_csv(a.out_series)
    panel = pd.read_parquet(a.panel); panel.index = pd.to_datetime(panel.index)
    close = panel["ETHUSDT"].dropna().sort_index()
    feat = daily.reindex(close.index)
    rr_chg5 = feat["rr25"].diff(5)
    thresh = rr_chg5.rolling(365, min_periods=180).quantile(0.9)
    trigger = ((feat["ts_slope"] < 0) | (rr_chg5 > thresh)).shift(1).fillna(False)
    pos = tsmom14_pos(close)
    pnl_base = run_strategy(close, pos, 0.0010)
    pnl_filt = run_strategy(close, pos * np.where(trigger.values, 0.5, 1.0), 0.0010)
    win = (close.index >= "2023-01-01")
    trig_days = int(trigger[win].sum())
    result = {"series_days": int(daily["rr25"].notna().sum()), "trigger_days_2023_26": trig_days,
              "base_2023_26": {"sharpe": sharpe(pnl_base[win]), "cvar95": cvar95(pnl_base[win])},
              "filtered_2023_26": {"sharpe": sharpe(pnl_filt[win]), "cvar95": cvar95(pnl_filt[win])}}
    result["cvar_improvement_pct"] = float((result["filtered_2023_26"]["cvar95"] - result["base_2023_26"]["cvar95"])
                                           / abs(result["base_2023_26"]["cvar95"]) * 100)
    result["adopt"] = bool(10 <= trig_days <= 300 and result["cvar_improvement_pct"] >= 10
                           and result["base_2023_26"]["sharpe"] - result["filtered_2023_26"]["sharpe"] <= 0.1)
    Path(a.out_result).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out_result).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
