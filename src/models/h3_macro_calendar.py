"""H3 マクロカレンダーによる分散スケーリング (研究計画v2).

(a) HAR + 発表日ダミー (FOMC / NFP近似) が素のHARより翌日RVを良く予測するか (QLIKE + DM)。
(b) TSMOM14 のポジションを FOMC 日に 0.5倍にすると、ワースト日の損益と Sharpe はどう変わるか。

棄却基準: (a) 2024-26で DM p>0.05 相当 (|DM|<1.96) または QLIKE改善 <2%。
(b) ワースト10%日の平均損益の改善 <15% または Sharpe低下 >0.1。

使い方: python -m src.models.h3_macro_calendar
出力: experiments/h3_result.json
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.models.exp2_volatility import daily_frame, har_features, qlike, dm_test
from src.data.macro_calendar import release_dummy
from src.evaluation.h1_ensemble_momentum import tsmom14_pos, run_strategy, metrics


def har_with_dummy(daily: pd.DataFrame, min_train: int = 365) -> pd.DataFrame:
    feats = har_features(daily["rv_var"])
    Xb = feats.values
    dum_same = release_dummy(pd.DatetimeIndex(daily["date"]), "fomc").values
    dum_lead = np.r_[dum_same[1:], 0.0]  # 「翌日が発表日」: カレンダーは事前公表なので先読みではない
    Xx = np.c_[Xb, dum_lead]
    y = daily["rv_var"].values
    rows, cb, cx = [], None, None
    for t in range(min_train, len(daily) - 1):
        if (t - min_train) % 30 == 0 or cb is None:
            idx = np.arange(22, t - 1)
            cb, *_ = np.linalg.lstsq(np.c_[np.ones(len(idx)), Xb[idx]], y[idx + 1], rcond=None)
            cx, *_ = np.linalg.lstsq(np.c_[np.ones(len(idx)), Xx[idx]], y[idx + 1], rcond=None)
        floor = float(np.percentile(y[:t], 1))
        rows.append({"date": daily["date"].iloc[t + 1], "actual_var": y[t + 1],
                     "pred_har": max(float(np.r_[1.0, Xb[t]] @ cb), floor),
                     "pred_har_cal": max(float(np.r_[1.0, Xx[t]] @ cx), floor)})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/features/eth_1h_features.parquet")
    ap.add_argument("--oof", default="experiments/oof_predictions.parquet")
    ap.add_argument("--panel", default="data/processed/panel_daily.parquet")
    ap.add_argument("--out-result", default="experiments/h3_result.json")
    a = ap.parse_args()
    result = {"notes": "CPI not included in v1; NFP dates are first-Friday approximations (unused in primary tests)"}
    # (a) HAR + FOMCダミー
    src = a.features if Path(a.features).exists() else a.oof
    daily = daily_frame(pd.read_parquet(src))
    daily["date"] = pd.to_datetime(daily["date"])
    fc = har_with_dummy(daily)
    recent = fc[fc["date"] >= "2024-01-01"]
    lh = qlike(recent["actual_var"].values, recent["pred_har"].values)
    lx = qlike(recent["actual_var"].values, recent["pred_har_cal"].values)
    result["a_har_calendar_2024_26"] = {
        "n_days": int(len(recent)), "qlike_har": float(lh.mean()), "qlike_har_cal": float(lx.mean()),
        "qlike_improvement_pct": float((lh.mean() - lx.mean()) / lh.mean() * 100),
        "dm_cal_vs_har": dm_test(lx, lh)}
    result["a_success"] = bool(result["a_har_calendar_2024_26"]["dm_cal_vs_har"] < -1.96
                               and result["a_har_calendar_2024_26"]["qlike_improvement_pct"] >= 2.0)
    # (b) TSMOM14 × FOMC日 0.5倍
    panel = pd.read_parquet(a.panel)
    panel.index = pd.to_datetime(panel.index)
    close = panel["ETHUSDT"].dropna().sort_index()
    pos = tsmom14_pos(close)
    fomc = release_dummy(close.index, "fomc")
    pos_scaled = pos * np.where(fomc.values > 0, 0.5, 1.0)
    out_b = {}
    for label, p in [("base", pos), ("fomc_half", pd.Series(pos_scaled, index=close.index))]:
        pnl = run_strategy(close, p, 0.0010)
        recent_pnl = pnl[pnl.index >= "2023-01-01"]
        worst_decile = recent_pnl.nsmallest(max(10, len(recent_pnl) // 10)).mean()
        out_b[label] = {"sharpe_2023_26": float(recent_pnl.mean() / recent_pnl.std() * np.sqrt(365)),
                        "worst_decile_mean": float(worst_decile),
                        "total_return_all": float((1 + pnl).prod() - 1)}
    result["b_tsmom_fomc_scaling"] = out_b
    imp = (out_b["fomc_half"]["worst_decile_mean"] - out_b["base"]["worst_decile_mean"]) / abs(out_b["base"]["worst_decile_mean"]) * 100
    result["b_worst_decile_improvement_pct"] = float(imp)
    result["b_success"] = bool(imp >= 15 and (out_b["base"]["sharpe_2023_26"] - out_b["fomc_half"]["sharpe_2023_26"]) <= 0.1)
    Path(a.out_result).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out_result).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
