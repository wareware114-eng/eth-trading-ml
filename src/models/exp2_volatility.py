"""Exp.2 ボラティリティ予測 + ボラターゲット・サイジング (研究計画 docs/RESEARCH_PLAN.md).

- 日次実現ボラティリティ (RV) を1h対数リターンの二乗和から作る
- 翌日RV(分散)予測を Walk-Forward で比較: Naive / EWMA / HAR (日・週・月) / LightGBM(任意)
- 評価は QLIKE + Diebold-Mariano検定 (vs Naive, Newey-West)
- 勝ち負けに関わらず HAR予測でボラターゲット・サイジング (w = σ*/σ̂, 上限2) を
  ロングとTSMOM(7日)に重ね、MaxDD・実現ボラ・リターン保持率を見る

使い方: python -m src.models.exp2_volatility
入力: data/features/eth_1h_features.parquet (無ければ experiments/oof_predictions.parquet)
出力: experiments/exp2_vol_forecast.csv, experiments/exp2_result.json
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd

COST = 0.0015


def daily_frame(df: pd.DataFrame) -> pd.DataFrame:
    d = df[["timestamp", "log_return_1h"]].copy()
    d["date"] = pd.to_datetime(d["timestamp"]).dt.floor("D")
    g = d.groupby("date")["log_return_1h"]
    out = pd.DataFrame({"rv_var": g.apply(lambda s: float(np.sum(s.dropna() ** 2))),
                        "ret": g.sum(), "n_hours": g.count()})
    out = out[out["n_hours"] >= 20].reset_index()  # 不完全な日を除外
    out["rv"] = np.sqrt(out["rv_var"])
    return out


def har_features(rv_var: pd.Series) -> pd.DataFrame:
    return pd.DataFrame({
        "rv_d": rv_var,
        "rv_w": rv_var.rolling(5).mean(),
        "rv_m": rv_var.rolling(22).mean(),
    })


def qlike(y: np.ndarray, f: np.ndarray) -> np.ndarray:
    f = np.clip(f, 1e-12, None)
    r = y / f
    return r - np.log(r) - 1


def dm_test(loss_a: np.ndarray, loss_b: np.ndarray, lag: int = 5) -> float:
    """DM統計量 (loss_a - loss_b)。負で a の方が良い。簡易Newey-West。"""
    d = loss_a - loss_b
    n = len(d)
    mu = d.mean()
    x = d - mu
    var = np.dot(x, x) / n
    for L in range(1, lag + 1):
        w = 1 - L / (lag + 1)
        var += 2 * w * np.dot(x[L:], x[:-L]) / n
    se = np.sqrt(var / n)
    return float(mu / se) if se > 0 else 0.0


def walk_forward(daily: pd.DataFrame, min_train: int = 365) -> pd.DataFrame:
    feats = har_features(daily["rv_var"])
    X = feats.values
    y = daily["rv_var"].values
    rows = []
    coef = None
    lgbm = None
    try:
        import lightgbm as lgb
        has_lgb = True
    except Exception:
        has_lgb = False
    ewma_var = y[0]
    for t in range(min_train, len(daily) - 1):
        # HAR: 月次で再学習 (拡張窓)。学習ペア: 特徴量は日s (s>=22), 目的は s+1 の分散
        if (t - min_train) % 30 == 0 or coef is None:
            idx = np.arange(22, t - 1)
            A = np.c_[np.ones(len(idx)), X[idx]]
            coef, *_ = np.linalg.lstsq(A, y[idx + 1], rcond=None)
            if has_lgb:
                # 対数分散を予測する (分散そのものだとゼロ近傍予測でQLIKEが爆発するため)
                idx = np.arange(22, t - 1)
                lgbm = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=15, verbose=-1)
                lgbm.fit(X[idx], np.log(y[idx + 1]))
        ewma_var = 0.94 * ewma_var + 0.06 * y[t]
        pred = {"naive": y[t], "ewma": ewma_var}
        if coef is not None:
            pred["har"] = float(np.r_[1.0, X[t]] @ coef)
        if lgbm is not None:
            pred["lgbm"] = float(np.exp(lgbm.predict(X[t].reshape(1, -1))[0]))
        # 全モデル共通フロア: 学習済み履歴の分散1パーセンタイル未満にはしない
        floor = float(np.percentile(y[:t], 1)) if t > 100 else 1e-10
        pred = {k: max(v, floor) for k, v in pred.items()}
        row = {"date": daily["date"].iloc[t + 1], "actual_var": y[t + 1], "ret_next": daily["ret"].iloc[t + 1]}
        for k, v in pred.items():
            row[f"pred_{k}"] = max(float(v), 1e-10)
        rows.append(row)
    return pd.DataFrame(rows)


def overlay_eval(fc: pd.DataFrame, vol_col: str = "pred_har") -> dict:
    d = fc.dropna(subset=[vol_col]).copy()
    target = float(np.median(np.sqrt(d["actual_var"].values)))  # 日次ボラの中央値を目標に
    sigma = np.sqrt(np.clip(d[vol_col].values.astype(float), 1e-10, None))
    w = np.clip(target / sigma, 0.0, 2.0)
    ret = d["ret_next"].values.astype(float)
    mom = np.sign(pd.Series(ret).rolling(7).sum().shift(1).values)  # 参考: TSMOMは別途厳密には価格から作る
    results = {}
    for name, base_pos in [("long", np.ones(len(d))), ("tsmom7_longflat", (pd.Series(ret).rolling(7).sum().shift(1).fillna(0).values > 0).astype(float))]:
        for label, pos in [("base", base_pos), ("vol_target", base_pos * w)]:
            turn = np.abs(np.diff(np.r_[0.0, pos]))
            pnl = pos * ret - turn * COST
            eq = np.cumprod(1 + pnl)
            results[f"{name}_{label}"] = {
                "total_return": float(eq[-1] - 1),
                "sharpe": float(np.mean(pnl) / np.std(pnl) * np.sqrt(365)) if np.std(pnl) > 0 else 0.0,
                "max_dd": float(np.min(eq / np.maximum.accumulate(eq) - 1)),
                "realized_vol_daily": float(np.std(pnl)),
                "mean_exposure": float(np.mean(pos)),
            }
    return {"target_vol_daily": target, "strategies": results}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/features/eth_1h_features.parquet")
    ap.add_argument("--oof", default="experiments/oof_predictions.parquet")
    ap.add_argument("--out-fc", default="experiments/exp2_vol_forecast.csv")
    ap.add_argument("--out-result", default="experiments/exp2_result.json")
    a = ap.parse_args()
    src = a.features if Path(a.features).exists() else a.oof
    print("input:", src)
    df = pd.read_parquet(src)
    daily = daily_frame(df)
    print(f"daily rows: {len(daily)}  {daily.date.min()}..{daily.date.max()}")
    fc = walk_forward(daily)
    Path(a.out_fc).parent.mkdir(parents=True, exist_ok=True)
    fc.to_csv(a.out_fc, index=False)
    scores = {}
    for col in [c for c in fc.columns if c.startswith("pred_")]:
        loss = qlike(fc["actual_var"].values, fc[col].values)
        scores[col.replace("pred_", "")] = {"qlike": float(np.mean(loss))}
    if "pred_har" in fc.columns and "pred_naive" in fc.columns:
        scores["dm_har_vs_naive"] = dm_test(qlike(fc["actual_var"].values, fc["pred_har"].values),
                                            qlike(fc["actual_var"].values, fc["pred_naive"].values))
    if "pred_ewma" in fc.columns and "pred_naive" in fc.columns:
        scores["dm_ewma_vs_naive"] = dm_test(qlike(fc["actual_var"].values, fc["pred_ewma"].values),
                                             qlike(fc["actual_var"].values, fc["pred_naive"].values))
    ov = overlay_eval(fc, "pred_har" if "pred_har" in fc.columns else "pred_ewma")
    result = {"forecast_scores": scores, "overlay": ov}
    # 成功/棄却 (計画書): HARがQLIKEでDM p<0.05相当 (|DM|>1.96) でNaiveに勝つこと
    dm = scores.get("dm_har_vs_naive", 0.0)
    result["forecast_success"] = bool(dm < -1.96)
    lo, lv = ov["strategies"].get("long_base"), ov["strategies"].get("long_vol_target")
    if lo and lv and lo["total_return"] > -1:
        result["overlay_dd_reduction"] = float(1 - abs(lv["max_dd"]) / abs(lo["max_dd"])) if lo["max_dd"] != 0 else 0.0
    Path(a.out_result).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
