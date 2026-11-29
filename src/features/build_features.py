"""特徴量 + ラベル生成 (MVP, 1h足)。
リーク防止: 特徴量は過去のみ (shift/rollingは後方), ラベルだけが未来を見る。
"""
from pathlib import Path
import numpy as np, pandas as pd

def rsi(close: pd.Series, n=14):
    d = close.diff()
    up = d.clip(lower=0).rolling(n).mean()
    down = (-d.clip(upper=0)).rolling(n).mean()
    rs = up / down.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    return out.where(down != 0, 100.0)  # no losses in window -> RSI 100

def atr(df: pd.DataFrame, n=14):
    tr = pd.concat([(df.high-df.low), (df.high-df.close.shift()).abs(), (df.low-df.close.shift()).abs()], axis=1).max(axis=1)
    return tr.rolling(n).mean()

def build(eth_path="data/raw/ETH_USDT_1h.parquet", btc_path="data/raw/BTC_USDT_1h.parquet"):
    eth = pd.read_parquet(eth_path).sort_values("timestamp")
    df = eth[["timestamp","available_at","open","high","low","close","volume"]].copy()
    logp = np.log(df.close)
    df["log_return_1h"] = logp.diff(1)
    df["log_return_24h"] = logp.diff(24)
    df["realized_vol_24h"] = df["log_return_1h"].rolling(24).std()
    df["realized_vol_72h"] = df["log_return_1h"].rolling(72).std()
    for w in (7,24,72,168):
        df[f"ma_{w}"] = df.close.rolling(w).mean()
    df["ma_ratio_7_24"] = df.ma_7 / df.ma_24 - 1
    df["ma_ratio_24_72"] = df.ma_24 / df.ma_72 - 1
    ema12, ema26 = df.close.ewm(span=12).mean(), df.close.ewm(span=26).mean()
    df["ema_diff_ratio"] = ema12/df.close - ema26/df.close
    df["macd_ratio"] = (ema12-ema26)/df.close
    df["rsi_14"] = rsi(df.close)
    df["atr_ratio"] = atr(df)/df.close
    ma20, sd20 = df.close.rolling(20).mean(), df.close.rolling(20).std()
    df["bb_position"] = (df.close-ma20)/(2*sd20)
    df["volume_change_24h"] = df.volume.pct_change(24)
    df["volume_ma_ratio"] = df.volume/df.volume.rolling(24).mean() - 1
    df["high_low_range"] = (df.high-df.low)/df.close
    if Path(btc_path).exists():
        btc = pd.read_parquet(btc_path)[["timestamp","close"]].rename(columns={"close":"btc_close"})
        df = df.merge(btc, on="timestamp", how="left")
        df["btc_log_return_1h"] = np.log(df.btc_close).diff(1)
        df["btc_log_return_24h"] = np.log(df.btc_close).diff(24)
        df["eth_btc_return_diff"] = df.log_return_1h - df.btc_log_return_1h
    else:
        df["btc_log_return_1h"]=df["btc_log_return_24h"]=df["eth_btc_return_diff"]=np.nan
    # ラベル (未来, 学習専用 — 推論では使わない)
    df["log_return_1h_fwd"] = logp.shift(-1) - logp
    df["log_return_4h_fwd"] = logp.shift(-4) - logp
    df["direction_1h_fwd"] = (df["log_return_1h_fwd"] > 0).astype(int)
    df["realized_vol_1h_fwd"] = df["log_return_1h"].shift(-1).abs()  # MVP簡易版
    return df.dropna().reset_index(drop=True)

def main():
    df = build()
    out = Path("data/features/eth_1h_features.parquet"); out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, compression="zstd", index=False)
    print(f"saved {len(df)} rows, {len(df.columns)} cols -> {out}")

if __name__ == "__main__":
    main()
