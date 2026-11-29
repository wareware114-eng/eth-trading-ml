"""閾値スイープ + コスト前評価。

目的: モデルの粗い優位性 (コスト前) と、取引コスト負けを切り分ける。
- diagnostics: 予測と実現リターンの相関、モデルMAE vs ナイーブ(予測0)MAE、
  符号一致率、Buy&Hold のグロスリターン
- sweep: pred_return の閾値ごとに long/flat 戦略を評価し、
  gross (コストなし) と net (手数料+スリッページ) を両方出す。
  追加で up_prob 閾値との組み合わせも評価する。

使い方:
  python -m src.evaluation.threshold_sweep \
      --oof experiments/oof_predictions.parquet \
      --out experiments/threshold_sweep.csv
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

FEE = 0.001
SLIPPAGE = 0.0005
RETURN_THRESHOLDS = [0.0, 0.0005, 0.001, 0.0015, 0.002, 0.0025, 0.003, 0.004, 0.005, 0.0075, 0.01]
PROB_THRESHOLDS = [0.50, 0.55, 0.60, 0.65]


def _stats(pnl: np.ndarray) -> dict:
    equity = np.cumprod(1 + pnl)
    sharpe = float(np.mean(pnl) / np.std(pnl) * np.sqrt(24 * 365)) if np.std(pnl) > 0 else 0.0
    maxdd = float(np.min(equity / np.maximum.accumulate(equity) - 1)) if len(equity) else 0.0
    return {"total": float(equity[-1] - 1) if len(equity) else 0.0, "sharpe": sharpe, "max_dd": maxdd}


def evaluate_positions(returns: np.ndarray, pos: np.ndarray, fee=FEE, slippage=SLIPPAGE) -> dict:
    turnover = np.abs(np.diff(np.r_[0.0, pos]))
    gross = pos * returns
    net = gross - turnover * (fee + slippage)
    g, n = _stats(gross), _stats(net)
    return {
        "exposure": float(np.mean(pos > 0)),
        "trades": int(turnover.sum()),
        "gross_pnl": g["total"], "gross_sharpe": g["sharpe"],
        "net_pnl": n["total"], "net_sharpe": n["sharpe"], "net_max_dd": n["max_dd"],
    }


def diagnostics(df: pd.DataFrame) -> dict:
    d = df.dropna(subset=["pred_return", "log_return_1h_fwd"])
    y, p = d["log_return_1h_fwd"].values, d["pred_return"].values
    return {
        "n_oof": int(len(d)),
        "corr_pearson": float(np.corrcoef(p, y)[0, 1]),
        "corr_spearman": float(np.corrcoef(pd.Series(p).rank(), pd.Series(y).rank())[0, 1]),
        "mae_model": float(np.mean(np.abs(y - p))),
        "mae_naive_zero": float(np.mean(np.abs(y))),
        "sign_accuracy": float(np.mean((p > 0) == (y > 0))),
        "buyhold_gross": float(np.prod(1 + y) - 1),
        "pred_return_mean": float(np.mean(p)), "pred_return_std": float(np.std(p)),
        "realized_std": float(np.std(y)),
    }


def sweep(df: pd.DataFrame) -> pd.DataFrame:
    d = df.dropna(subset=["pred_return", "log_return_1h_fwd"]).sort_values("timestamp")
    y = d["log_return_1h_fwd"].values
    rows = []
    for th in RETURN_THRESHOLDS:
        pos = (d["pred_return"].values > th).astype(float)
        rows.append({"kind": "return_threshold", "threshold": th, "prob_threshold": None,
                     **evaluate_positions(y, pos)})
    if "up_prob" in d.columns:
        for pt in PROB_THRESHOLDS:
            pos = ((d["pred_return"].values > 0) & (d["up_prob"].values >= pt)).astype(float)
            rows.append({"kind": "prob_threshold", "threshold": 0.0, "prob_threshold": pt,
                         **evaluate_positions(y, pos)})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof", default="experiments/oof_predictions.parquet")
    ap.add_argument("--out", default="experiments/threshold_sweep.csv")
    ap.add_argument("--diag-out", default="experiments/diagnostics.json")
    a = ap.parse_args()
    import json
    df = pd.read_parquet(a.oof)
    diag = diagnostics(df)
    print("diagnostics:", json.dumps(diag, indent=2))
    Path(a.diag_out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.diag_out).write_text(json.dumps(diag, indent=2))
    result = sweep(df)
    result.to_csv(a.out, index=False)
    print(result.to_string(index=False))
    print(f"saved -> {a.out}, {a.diag_out}")


if __name__ == "__main__":
    main()
