"""モデル横断比較 (ベイクオフ): LightGBM以外のモデルクラスを同一土俵で評価する.

これまでMLモデルはLightGBMのみだった。本モジュールは「モデルクラスを変えれば
結果が変わるのか」を証拠で答えるため、2つのタスクで横断比較する。

Task A (日次方向予測, 週次判定):
  特徴量 (日次, 時点情報のみ): 過去リターン 1/7/14/28/60/120日, ボラ 14/28日,
  60日高値からの下落率, ETH funding 7/28日平均。
  目的変数: 翌7日リターンの符号。判定は系列の7日毎 (Exp.5と同一グリッド),
  ロング/フラット, コスト片道15bp。Walk-Forward: 学習は判定日までに
  目的変数の窓が閉じたサンプルのみ (7日エンバーゴ相当)。
  比較対象: ロジスティック回帰 / Ridge回帰 / ランダムフォレスト / LightGBM /
  XGBoost / MLP / LSTM (torch利用時)。基準は TSMOM14 ロングフラット。
  採用条件: 全期間と2025-26の両方でTSMOM14のSharpeを超えること。

Task B (翌日分散予測):
  Exp.2と同一のWalk-Forward (最小学習365日, 30日毎再学習, 共通フロア適用)。
  比較対象: Naive / EWMA / HAR(OLS) / GARCH(1,1) / ランダムフォレスト /
  LightGBM / MLP。評価はQLIKE + DM検定 (vs HAR)。
  採用条件: QLIKEでHARにDM有意 (|DM|>1.96) で勝つこと。

ハイパーパラメータは各モデルの「妥当なデフォルト」を事前に固定し、
評価窓でのチューニングはしない (モデル間の公平性と適応的過学習の回避)。

使い方: python -m src.evaluation.model_bakeoff --task A|B|all
出力: experiments/bakeoff_result.json, experiments/bakeoff_taskA.csv,
      experiments/bakeoff_taskB_forecast.csv
"""
import argparse, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
COST = 0.0015
EVAL_START = "2022-01-01"


# ---------------------------------------------------------------- Task A
def build_task_a() -> tuple[pd.Series, pd.DataFrame, pd.Series]:
    panel = pd.read_parquet("data/processed/panel_daily.parquet")
    close = panel["ETHUSDT"].copy()
    close.index = pd.to_datetime(close.index).tz_localize(None)
    fund = pd.read_parquet("data/processed/perp_funding_daily.parquet")["ETHUSDT"]
    fund.index = pd.to_datetime(fund.index).tz_localize(None)
    fund = fund.reindex(close.index).ffill()
    ret = np.log(close / close.shift(1))
    feats = pd.DataFrame({
        "r1": ret,
        "r7": np.log(close / close.shift(7)),
        "r14": np.log(close / close.shift(14)),
        "r28": np.log(close / close.shift(28)),
        "r60": np.log(close / close.shift(60)),
        "r120": np.log(close / close.shift(120)),
        "vol14": ret.rolling(14).std(),
        "vol28": ret.rolling(28).std(),
        "dd60": close / close.rolling(60).max() - 1.0,
        "fund7": fund.rolling(7).mean(),
        "fund28": fund.rolling(28).mean(),
    }, index=close.index)
    fwd7 = np.log(close.shift(-7) / close)
    return close, feats, fwd7


def make_models_a():
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    import lightgbm as lgb
    models = {
        "logistic": (make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1.0)), "clf"),
        "ridge": (make_pipeline(StandardScaler(), Ridge(alpha=10.0)), "reg"),
        "random_forest": (RandomForestClassifier(n_estimators=300, max_depth=6,
                                                  min_samples_leaf=20, n_jobs=-1, random_state=0), "clf"),
        "lightgbm": (lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05,
                                        num_leaves=15, verbose=-1), "clf"),
        "mlp": (make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(32, 16),
                                                              alpha=0.1, max_iter=300, random_state=0)), "clf"),
    }
    try:
        from xgboost import XGBClassifier
        models["xgboost"] = (XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05,
                                           subsample=0.9, colsample_bytree=0.9,
                                           eval_metric="logloss"), "clf")
    except Exception:
        pass
    return models


class LstmModel:
    """30日系列 [r1, r7/7, vol14] → 翌7日上昇確率。小規模LSTM (torch)。"""

    SEQ_FEATS = ["r1", "r7", "vol14"]
    WIN = 30

    def __init__(self):
        import torch
        self.torch = torch
        torch.manual_seed(0)

    def _seqs(self, feats: pd.DataFrame, idxs: np.ndarray, mu, sd) -> np.ndarray:
        X = feats[self.SEQ_FEATS].values
        out = np.empty((len(idxs), self.WIN, len(self.SEQ_FEATS)), dtype=np.float32)
        for k, s in enumerate(idxs):
            out[k] = (X[s - self.WIN + 1: s + 1] - mu) / sd
        return out

    def fit_predict(self, feats, y_all, train_s, target_s):
        torch = self.torch
        import torch.nn as nn
        raw = feats[self.SEQ_FEATS].values
        mu = np.nanmean(raw[:train_s[-1] + 1], axis=0)
        sd = np.nanstd(raw[:train_s[-1] + 1], axis=0) + 1e-9
        tr = np.array([s for s in train_s if s >= self.WIN - 1])
        Xtr = self._seqs(feats, tr, mu, sd)
        ytr = torch.tensor(y_all[tr], dtype=torch.float32).reshape(-1, 1)
        net = nn.Sequential()
        lstm = nn.LSTM(len(self.SEQ_FEATS), 32, batch_first=True)
        head = nn.Linear(32, 1)

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.lstm, self.head = lstm, head

            def forward(self, x):
                out, _ = self.lstm(x)
                return self.head(out[:, -1, :])

        model = Net()
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        lossf = nn.BCEWithLogitsLoss()
        X = torch.tensor(Xtr)
        for _ in range(12):
            perm = torch.randperm(len(X))
            for i in range(0, len(X), 64):
                b = perm[i:i + 64]
                opt.zero_grad()
                loss = lossf(model(X[b]), ytr[b])
                loss.backward()
                opt.step()
        with torch.no_grad():
            xq = torch.tensor(self._seqs(feats, np.array([target_s]), mu, sd))
            return float(torch.sigmoid(model(xq))[0, 0])


def strat_metrics(pnl: pd.Series, pos: pd.Series) -> dict:
    eq = (1 + pnl).cumprod()
    return {"total_return": float(eq.iloc[-1] - 1),
            "sharpe": float(pnl.mean() / pnl.std() * np.sqrt(365)) if pnl.std() > 0 else 0.0,
            "max_dd": float((eq / eq.cummax() - 1).min())}


def run_task_a() -> dict:
    from scipy.stats import spearmanr
    from src.evaluation.exp5_momentum import tsmom
    close, feats, fwd7 = build_task_a()
    ret = np.log(close / close.shift(1))
    y_bin = (fwd7 > 0).astype(float)
    decisions = [i for i in range(len(close))
                 if i % 7 == 0 and close.index[i] >= pd.Timestamp(EVAL_START)
                 and i + 7 < len(close) and not feats.iloc[i].isna().any()]
    print(f"Task A: {len(decisions)} weekly decisions, {decisions[0]}..{decisions[-1]}")
    models = make_models_a()
    try:
        lstm = LstmModel()
        has_lstm = True
    except Exception as e:
        print("LSTM unavailable:", e)
        lstm, has_lstm = None, False
    scores: dict[str, dict[int, float]] = {k: {} for k in models}
    if has_lstm:
        scores["lstm"] = {}
    lstm_cache: dict[int, float] = {}
    for n, i in enumerate(decisions):
        train_s = np.arange(120, i - 7 + 1)
        tr_mask = ~feats.iloc[train_s].isna().any(axis=1).values
        train_s = train_s[tr_mask]
        Xtr = feats.iloc[train_s]
        Xq = feats.iloc[[i]]
        for name, (model, kind) in models.items():
            if kind == "clf":
                model.fit(Xtr, y_bin.iloc[train_s])
                scores[name][i] = float(model.predict_proba(Xq)[0, 1])
            else:
                model.fit(Xtr, fwd7.iloc[train_s])
                scores[name][i] = float(model.predict(Xq)[0])
        if has_lstm:
            if n % 4 == 0 or (n - 1) not in lstm_cache and n > 0 and (n % 4) != 0:
                pass
            if n % 4 == 0:
                p = lstm.fit_predict(feats, y_bin.values, train_s, i)
                for k in range(4):
                    lstm_cache[n + k] = p
            scores["lstm"][i] = lstm_cache.get(n, 0.5)
        if n % 50 == 0:
            print(f"  decision {n}/{len(decisions)}")
    # ポジション/PnL構築 (Exp.5と同一メカニクス: 判定日に決め翌日から保有)
    results = {}
    dec_dates = close.index[decisions]
    realized = fwd7.iloc[decisions]
    bench_pnl, bench_pos = tsmom(close, 14, False)

    def window_metrics(pnl, pos, mask):
        return strat_metrics(pnl[mask], pos[mask])

    for name, sc in scores.items():
        kind = "reg" if name == "ridge" else "clf"
        pos = pd.Series(0.0, index=close.index)
        cur = 0.0
        sc_series = pd.Series(sc)
        for i, dt in enumerate(close.index):
            if i in sc:
                v = sc[i]
                cur = 1.0 if (v > 0 if kind == "reg" else v > 0.5) else 0.0
            pos.iloc[i] = cur
        pos = pos.shift(1).fillna(0.0)
        pnl = pos * ret.fillna(0.0) - pos.diff().abs().fillna(0.0) * COST
        m_all = window_metrics(pnl, pos, pnl.index >= dec_dates[0])
        m_2526 = window_metrics(pnl, pos, pnl.index >= pd.Timestamp("2025-01-01"))
        sv = sc_series.reindex(decisions)
        ic = spearmanr(sv.values, realized.values, nan_policy="omit").statistic
        acc = float(((sv.values > (0 if kind == "reg" else 0.5)) == (realized.values > 0)).mean())
        results[name] = {"all": m_all, "y2025_26": m_2526,
                         "ic": float(ic), "decision_accuracy": acc}
    bench = {"all": window_metrics(bench_pnl, bench_pos, bench_pnl.index >= dec_dates[0]),
             "y2025_26": window_metrics(bench_pnl, bench_pos, bench_pnl.index >= pd.Timestamp("2025-01-01"))}
    return {"baseline_tsmom14_lf": bench, "models": results,
            "n_decisions": len(decisions)}


# ---------------------------------------------------------------- Task B
def run_task_b(oof_path: str) -> dict:
    from src.models.exp2_volatility import daily_frame, har_features, qlike, dm_test
    df = pd.read_parquet(oof_path)
    daily = daily_frame(df)
    print(f"Task B: daily rows {len(daily)}  {daily.date.min()}..{daily.date.max()}")
    feats_har = har_features(daily["rv_var"])
    logvar = np.log(daily["rv_var"].values)
    log_lags = pd.DataFrame({f"loglag{k}": pd.Series(logvar).shift(k) for k in [1, 2, 3, 7, 14]})
    X_rf = pd.concat([feats_har.reset_index(drop=True),
                      log_lags.reset_index(drop=True)], axis=1).values
    X_har = feats_har.values
    y = daily["rv_var"].values
    rets = daily["ret"].values
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    import lightgbm as lgb
    try:
        from arch import arch_model
        has_arch = True
    except Exception:
        has_arch = False
    min_train = 365
    fitted: dict = {}
    rows = []
    ewma_var = y[0]
    for t in range(min_train, len(daily) - 1):
        if (t - min_train) % 30 == 0 or not fitted:
            idx = np.arange(22, t - 1)
            A = np.c_[np.ones(len(idx)), X_har[idx]]
            coef, *_ = np.linalg.lstsq(A, y[idx + 1], rcond=None)
            fitted["har"] = coef
            m = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=15, verbose=-1)
            m.fit(X_har[idx], np.log(y[idx + 1]))
            fitted["lgbm"] = m
            rf = RandomForestRegressor(n_estimators=300, max_depth=6, min_samples_leaf=10,
                                       n_jobs=-1, random_state=0)
            ok = ~np.isnan(X_rf[idx]).any(axis=1)
            rf.fit(X_rf[idx][ok], np.log(y[idx + 1][ok]))
            fitted["rf"] = rf
            mlp = make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(32, 16),
                                                               alpha=0.1, max_iter=300, random_state=0))
            mlp.fit(X_rf[idx][ok], np.log(y[idx + 1][ok]))
            fitted["mlp"] = mlp
            if has_arch:
                try:
                    am = arch_model(rets[:t + 1] * 100, mean="Zero", vol="Garch", p=1, q=1)
                    fitted["garch_res"] = am.fit(disp="off")
                except Exception:
                    fitted["garch_res"] = None
        ewma_var = 0.94 * ewma_var + 0.06 * y[t]
        pred = {"naive": y[t], "ewma": ewma_var,
                "har": float(np.r_[1.0, X_har[t]] @ fitted["har"]),
                "lgbm": float(np.exp(fitted["lgbm"].predict(X_har[t].reshape(1, -1))[0])),
                "rf": float(np.exp(fitted["rf"].predict(X_rf[t].reshape(1, -1))[0])),
                "mlp": float(np.exp(fitted["mlp"].predict(X_rf[t].reshape(1, -1))[0]))}
        if has_arch and fitted.get("garch_res") is not None:
            try:
                fc = fitted["garch_res"].forecast(horizon=1, reindex=False)
                pred["garch"] = float(fc.variance.values[-1, 0]) / 10000.0
            except Exception:
                pred["garch"] = ewma_var
        else:
            pred["garch"] = ewma_var
        floor = float(np.percentile(y[:t], 1)) if t > 100 else 1e-10
        row = {"date": daily["date"].iloc[t + 1], "actual_var": y[t + 1]}
        for k, v in pred.items():
            row[f"pred_{k}"] = max(float(v), floor, 1e-10)
        rows.append(row)
    fc = pd.DataFrame(rows)
    fc.to_csv("experiments/bakeoff_taskB_forecast.csv", index=False)
    scores = {}
    har_loss = qlike(fc["actual_var"].values, fc["pred_har"].values)
    for col in [c for c in fc.columns if c.startswith("pred_")]:
        name = col.replace("pred_", "")
        loss = qlike(fc["actual_var"].values, fc[col].values)
        scores[name] = {"qlike": float(np.mean(loss)),
                        "dm_vs_har": float(dm_test(loss, har_loss)) if name != "har" else 0.0}
    return {"scores": scores, "n_forecast_days": len(fc)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="all", choices=["A", "B", "all"])
    ap.add_argument("--oof", default="experiments/oof_predictions.parquet")
    a = ap.parse_args()
    out_path = Path("experiments/bakeoff_result.json")
    out = json.loads(out_path.read_text()) if out_path.exists() else {}
    if a.task in ("A", "all"):
        ta = run_task_a()
        out["task_a"] = ta
        rows = [{"model": k, "sharpe_all": v["all"]["sharpe"], "total_all": v["all"]["total_return"],
                 "maxdd_all": v["all"]["max_dd"], "sharpe_2025_26": v["y2025_26"]["sharpe"],
                 "total_2025_26": v["y2025_26"]["total_return"], "ic": v["ic"],
                 "accuracy": v["decision_accuracy"]} for k, v in ta["models"].items()]
        pd.DataFrame(rows).to_csv("experiments/bakeoff_taskA.csv", index=False)
        b = ta["baseline_tsmom14_lf"]
        print(f"TSMOM14 baseline: Sharpe all {b['all']['sharpe']:.2f} / 2025-26 {b['y2025_26']['sharpe']:.2f}")
        for k, v in ta["models"].items():
            print(f"  {k:14s} Sharpe all {v['all']['sharpe']:+.2f}  2025-26 {v['y2025_26']['sharpe']:+.2f}  IC {v['ic']:+.3f}")
    if a.task in ("B", "all"):
        tb = run_task_b(a.oof)
        out["task_b"] = tb
        for k, v in tb["scores"].items():
            print(f"  {k:8s} QLIKE {v['qlike']:.3f}  DM vs HAR {v['dm_vs_har']:+.2f}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print("saved", out_path)


if __name__ == "__main__":
    main()
