"""LightGBM Walk-Forward ベースライン (回帰+分類)。
Purged/Embargo: 各テスト開始直前の embargo_h 時間は学習から除外。
"""
from pathlib import Path
import json, numpy as np, pandas as pd, yaml, lightgbm as lgb
from src.evaluation.metrics import regression_metrics, classification_metrics, simple_backtest

CFG = yaml.safe_load(Path("config/model.yaml").read_text())
FEATURES = yaml.safe_load(Path("config/features.yaml").read_text())["feature_sets"]["mvp"]

def walk_forward(df):
    v = CFG["validation"]; results, oof = [], df.copy()
    oof["pred_return"] = np.nan; oof["up_prob"] = np.nan
    start = df.timestamp.min() + pd.Timedelta(days=v["initial_train_days"])
    end_max = df.timestamp.max()
    while start < end_max:
        test_end = start + pd.Timedelta(days=v["test_days"])
        train = df[(df.timestamp < start - pd.Timedelta(hours=v["embargo_h"]))]
        test_mask = (df.timestamp >= start) & (df.timestamp < test_end)
        test = df[test_mask]
        if len(test)==0 or len(train)<1000: break
        reg = lgb.LGBMRegressor(**CFG["lightgbm"]["regression"], n_estimators=500)
        clf = lgb.LGBMClassifier(**CFG["lightgbm"]["classification"], n_estimators=500)
        reg.fit(train[FEATURES], train["log_return_1h_fwd"])
        clf.fit(train[FEATURES], train["direction_1h_fwd"])
        oof.loc[test_mask, "pred_return"] = reg.predict(test[FEATURES])
        oof.loc[test_mask, "up_prob"] = clf.predict_proba(test[FEATURES])[:,1]
        m = {**regression_metrics(test["log_return_1h_fwd"], oof.loc[test_mask,"pred_return"]),
             **classification_metrics(test["direction_1h_fwd"], oof.loc[test_mask,"up_prob"]),
             "period": f"{start.date()}..{test_end.date()}", "n_test": int(len(test))}
        results.append(m); print(m)
        start = test_end
    valid = oof.dropna(subset=["pred_return"])
    bt = simple_backtest(valid["log_return_1h_fwd"].values, (valid["pred_return"]>CFG["trading"]["threshold"]).astype(int).values,
                         CFG["trading"]["fee_rate"], CFG["trading"]["slippage_rate"])
    print("backtest:", bt)
    Path("experiments").mkdir(exist_ok=True)
    pd.DataFrame(results).to_csv("experiments/walk_forward_results.csv", index=False)
    valid.to_parquet("experiments/oof_predictions.parquet", compression="zstd", index=False)
    # 最終モデル (全データ) を保存 — Phase 4 MoEのOOF入力にも使う
    reg = lgb.LGBMRegressor(**CFG["lightgbm"]["regression"], n_estimators=500); reg.fit(df[FEATURES], df["log_return_1h_fwd"])
    clf = lgb.LGBMClassifier(**CFG["lightgbm"]["classification"], n_estimators=500); clf.fit(df[FEATURES], df["direction_1h_fwd"])
    Path("models").mkdir(exist_ok=True); reg.booster_.save_model("models/lgbm_reg.txt"); clf.booster_.save_model("models/lgbm_clf.txt")
    Path("models/model_meta.json").write_text(json.dumps({"model_version": CFG["model_version"], "features": FEATURES}, indent=2))
    return results, bt

def main():
    df = pd.read_parquet("data/features/eth_1h_features.parquet")
    walk_forward(df)

if __name__ == "__main__":
    main()
