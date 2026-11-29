"""Exp.4 取引所フロー (日次版, Coin Metrics Community) — 研究計画v1の保留実験を無料データで実施。

仮説: 取引所への大きな純流入 (売り圧力) はETHのその後のリターンを押し下げる。
(A) イベントスタディ: 純流入 zスコア (90日) の上位10%日 → 翌1日/7日リターン vs 全体 (CI付き)。
(B) オーバーレイ: 週次判定日に「過去7日純流入の1年パーセンタイル >= 90%」なら TSMOM14 ロング見送り。
採用基準 (共通テンプレート): 2025-26 Sharpe改善 >= +0.10 かつ 全期間の悪化 <= 0.05。
使い方: python -m src.evaluation.exp4_flows
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.evaluation.h1_ensemble_momentum import tsmom14_pos, run_strategy, metrics


def ci(x: pd.Series) -> tuple[float, float]:
    se = x.std() / np.sqrt(len(x))
    return float(x.mean() - 1.96 * se), float(x.mean() + 1.96 * se)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flows", default="data/processed/eth_exchange_flows.parquet")
    ap.add_argument("--panel", default="data/processed/panel_daily.parquet")
    ap.add_argument("--out-result", default="experiments/exp4_result.json")
    a = ap.parse_args()
    flows = pd.read_parquet(a.flows); flows.index = pd.to_datetime(flows.index)
    panel = pd.read_parquet(a.panel); panel.index = pd.to_datetime(panel.index)
    close = panel["ETHUSDT"].dropna().sort_index()
    net = flows["netflow_eth"].reindex(close.index)
    ret = np.log(close / close.shift(1))
    z = (net - net.rolling(90).mean()) / net.rolling(90).std()
    # (A) イベントスタディ
    ev = pd.DataFrame({"z": z, "fwd1": ret.shift(-1), "fwd7": ret.rolling(7).sum().shift(-7)}).dropna()
    hi = ev[ev["z"] >= ev["z"].quantile(0.9)]
    test_a = {}
    for h in ["fwd1", "fwd7"]:
        lo_, hi_ = ci(hi[h]); blo, bhi = ci(ev[h])
        test_a[h] = {"n_events": int(len(hi)), "event_mean": float(hi[h].mean()), "event_ci": [lo_, hi_],
                     "base_mean": float(ev[h].mean()), "base_ci": [blo, bhi]}
    # (B) オーバーレイ (週次判定)
    net7 = net.rolling(7).sum()
    pct = net7.rolling(365, min_periods=180).rank(pct=True)
    pos_base = tsmom14_pos(close)
    danger = pd.Series(False, index=close.index); cur = False
    for i in range(len(close)):
        if i % 7 == 0:
            v = pct.iloc[i]
            cur = bool(not np.isnan(v) and v >= 0.9)
        danger.iloc[i] = cur
    pos_filt = pos_base.where(~danger, 0.0)
    result = {"test_a_event_study": test_a, "variants": {}}
    for label, pos in [("tsmom14", pos_base), ("tsmom14_flow_filter", pos_filt)]:
        pnl = run_strategy(close, pos, 0.0010)
        row = {}
        for wname, mask in [("all", close.index), ("2025_26", close.index[close.index >= "2025-01-01"])]:
            m = metrics(pnl.loc[mask], pos.loc[mask])
            row[wname] = {"sharpe": m["sharpe"], "total_return": m["total_return"], "max_dd": m["max_dd"]}
        result["variants"][label] = row
    gain = result["variants"]["tsmom14_flow_filter"]["2025_26"]["sharpe"] - result["variants"]["tsmom14"]["2025_26"]["sharpe"]
    allchg = result["variants"]["tsmom14_flow_filter"]["all"]["sharpe"] - result["variants"]["tsmom14"]["all"]["sharpe"]
    result["verdict"] = {"sharpe_gain_2025_26": float(gain), "sharpe_change_all": float(allchg),
                         "adopt_filter": bool(gain >= 0.10 and allchg >= -0.05)}
    Path(a.out_result).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out_result).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
