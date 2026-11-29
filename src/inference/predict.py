"""推論: 最新足からJSON契約で予測を出力する。"""
import argparse, json
from pathlib import Path
import pandas as pd, lightgbm as lgb

def latest():
    meta = json.loads(Path("models/model_meta.json").read_text())
    feats = meta["features"]
    df = pd.read_parquet("data/features/eth_1h_features.parquet")
    row = df.iloc[-1]
    reg = lgb.Booster(model_file="models/lgbm_reg.txt"); clf = lgb.Booster(model_file="models/lgbm_clf.txt")
    X = pd.DataFrame([row[feats].values], columns=feats)
    out = {"timestamp": str(row.timestamp), "asset": "ETH", "horizon": "1h",
           "pred_return": float(reg.predict(X)[0]), "up_prob": float(clf.predict(X)[0]),
           "volatility": float(row.get("realized_vol_24h", 0.0)), "model_version": meta["model_version"]}
    print(json.dumps(out, indent=2)); return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--latest", action="store_true"); ap.parse_args()
    latest()
