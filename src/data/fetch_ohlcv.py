"""OHLCV取得: CCXT経由で公開データを取得し Parquet+Zstd で保存する。
使い方: python -m src.data.fetch_ohlcv --symbol ETH/USDT --timeframe 1h --since 2020-01-01
"""
import argparse, time
from pathlib import Path
import pandas as pd

def fetch(symbol: str, timeframe: str, since: str, exchange_id: str = "binance") -> pd.DataFrame:
    import ccxt
    ex = getattr(ccxt, exchange_id)({"enableRateLimit": True})
    since_ms = ex.parse8601(f"{since}T00:00:00Z")
    rows, limit = [], 1000
    while True:
        batch = ex.fetch_ohlcv(symbol, timeframe=timeframe, since=since_ms, limit=limit)
        if not batch:
            break
        rows.extend(batch)
        since_ms = batch[-1][0] + 1
        if len(batch) < limit:
            break
        time.sleep(ex.rateLimit / 1000)
    df = pd.DataFrame(rows, columns=["timestamp_ms","open","high","low","close","volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp_ms"], unit="ms", utc=True)
    df["available_at"] = df["timestamp"]  # OHLCVは足確定後に利用可能というMVP簡略化。本番では確定時刻を厳密化
    df["symbol"] = symbol
    return df.drop_duplicates("timestamp").sort_values("timestamp")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="ETH/USDT")
    ap.add_argument("--timeframe", default="1h")
    ap.add_argument("--since", default="2020-01-01")
    ap.add_argument("--exchange", default="binance")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    df = fetch(a.symbol, a.timeframe, a.since, a.exchange)
    out = Path(a.out or f"data/raw/{a.symbol.replace('/','_')}_{a.timeframe}.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, compression="zstd", index=False)
    print(f"saved {len(df)} rows -> {out}  range={df.timestamp.min()}..{df.timestamp.max()}")

if __name__ == "__main__":
    main()
