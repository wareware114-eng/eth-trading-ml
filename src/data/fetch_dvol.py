"""Deribit DVOL (ETHオプションIV指数) を公開APIから取得する (Exp.7用).

無料・認証不要。日次DVOL (OHLC) を年単位でキャッシュする。
使い方: python -m src.data.fetch_dvol
出力: data/processed/eth_dvol_daily.parquet (date, dvol_close)
"""
import argparse, time
from pathlib import Path
import pandas as pd
import requests

API = "https://www.deribit.com/api/v2/public/get_volatility_index_data"


def fetch_year(year: int, cache: Path) -> pd.DataFrame:
    cf = cache / f"dvol_{year}.parquet"
    if cf.exists():
        return pd.read_parquet(cf)
    start = int(pd.Timestamp(f"{year}-01-01", tz="UTC").timestamp() * 1000)
    end = int(min(pd.Timestamp(f"{year + 1}-01-01", tz="UTC"), pd.Timestamp.now(tz="UTC")).timestamp() * 1000)
    rows = []
    cur = start
    while cur < end:
        r = requests.get(API, params={"currency": "ETH", "start_timestamp": cur,
                                      "end_timestamp": end, "resolution": "1D"}, timeout=30)
        r.raise_for_status()
        data = r.json()["result"]["data"]
        if not data:
            break
        rows.extend(data)
        last = data[-1][0]
        if last <= cur:
            break
        cur = last + 24 * 3600 * 1000
        time.sleep(0.2)
    df = pd.DataFrame(rows, columns=["ts_ms", "open", "high", "low", "close"])
    df["date"] = pd.to_datetime(df["ts_ms"], unit="ms", utc=True).dt.floor("D")
    out = df[["date", "close"]].rename(columns={"close": "dvol"}).drop_duplicates("date")
    cache.mkdir(parents=True, exist_ok=True)
    out.to_parquet(cf)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-year", type=int, default=2021)
    ap.add_argument("--cache-dir", default="data/cache/deribit")
    ap.add_argument("--out", default="data/processed/eth_dvol_daily.parquet")
    a = ap.parse_args()
    now_year = pd.Timestamp.now(tz="UTC").year
    parts = [fetch_year(y, Path(a.cache_dir)) for y in range(a.start_year, now_year + 1)]
    df = pd.concat(parts).sort_values("date").drop_duplicates("date")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.out, index=False)
    print(f"saved {a.out}: {len(df)} days, {df.date.min()} .. {df.date.max()}")


if __name__ == "__main__":
    main()
