"""Exp.7 分散状態モデル HAR-X (研究計画 docs/RESEARCH_PLAN.md).

仮説: DVOL (インプライド・ボラ) と VRP (IV分散 − 実現分散) が
HAR を超えて翌日実現分散を予測する。方向予測には使わない。
清算データは無料の長期履歴が存在しないため本実験では扱わない (結果JSONに明記)。

評価: QLIKE + Diebold-Mariano (HAR-X vs HAR)。
成功: DM で HAR-X が HAR に有意勝ち。棄却: DVOLが何も足さない。

使い方: python -m src.models.exp7_harx
入力: 特徴量Parquet (RV計算用), data/processed/eth_dvol_daily.parquet
出力: experiments/exp7_result.json, experiments/exp7_forecast.csv
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.models.exp2_volatility import daily_frame, har_features, qlike, dm_test


def walk_forward_x(daily: pd.DataFrame, min_train: int = 365) -> pd.DataFrame:
    feats = har_features(daily["rv_var"])
    iv_var = (daily["dvol"] / 100.0) ** 2 / 365.0
    X = feats.assign(iv=iv_var, vrp=iv_var - daily["rv_var"]).values  # rv_d, rv_w, rv_m, iv, vrp
    y = daily["rv_var"].values
    rows, coef_har, coef_x = [], None, None
    for t in range(min_train, len(daily) - 1):
        if (t - min_train) % 30 == 0 or coef_har is None:
            idx = np.arange(22, t - 1)
            A = np.c_[np.ones(len(idx)), X[idx][:, :3]]
            coef_har, *_ = np.linalg.lstsq(A, y[idx + 1], rcond=None)
            A2 = np.c_[np.ones(len(idx)), X[idx]]
            coef_x, *_ = np.linalg.lstsq(A2, y[idx + 1], rcond=None)
        floor = float(np.percentile(y[:t], 1))
        row = {"date": daily["date"].iloc[t + 1], "actual_var": y[t + 1],
               "pred_har": max(float(np.r_[1.0, X[t][:3]] @ coef_har), floor),
               "pred_harx": max(float(np.r_[1.0, X[t]] @ coef_x), floor)}
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/features/eth_1h_features.parquet")
    ap.add_argument("--oof", default="experiments/oof_predictions.parquet")
    ap.add_argument("--dvol", default="data/processed/eth_dvol_daily.parquet")
    ap.add_argument("--out-fc", default="experiments/exp7_forecast.csv")
    ap.add_argument("--out-result", default="experiments/exp7_result.json")
    a = ap.parse_args()
    src = a.features if Path(a.features).exists() else a.oof
    daily = daily_frame(pd.read_parquet(src))
    dvol = pd.read_parquet(a.dvol)
    dvol["date"] = pd.to_datetime(dvol["date"])
    daily["date"] = pd.to_datetime(daily["date"])
    daily = daily.merge(dvol, on="date", how="inner").sort_values("date").reset_index(drop=True)
    print(f"merged days with DVOL: {len(daily)}, {daily.date.min()} .. {daily.date.max()}")
    fc = walk_forward_x(daily)
    Path(a.out_fc).parent.mkdir(parents=True, exist_ok=True)
    fc.to_csv(a.out_fc, index=False)
    lh = qlike(fc["actual_var"].values, fc["pred_har"].values)
    lx = qlike(fc["actual_var"].values, fc["pred_harx"].values)
    result = {"n_days": int(len(fc)),
              "qlike_har": float(lh.mean()), "qlike_harx": float(lx.mean()),
              "dm_harx_vs_har": dm_test(lx, lh),
              "liquidations": "not_included: no free long history (self-archiving required)",
              "success": bool(dm_test(lx, lh) < -1.96)}
    Path(a.out_result).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
