"""Binance USD-M 先物のデリバティブデータを Binance Vision から取得する (Exp.3用).

取得するもの (すべて8hグリッドに整列):
- funding rate (月次zip, 8h毎)
- premium index klines = basis代理 (月次zip, 1h → 8h最終値)
- metrics (日次zip, 5分スナップショット → 8h最終値): OI (数量/金額), ロングショート比率

再利用ポリシー: 確定した月/日は不変なので data/cache/binance_vision_deriv/ に
Parquetキャッシュし、不足分だけダウンロードする (スポット版 fetch_ohlcv と同じ考え方)。

使い方:
  python -m src.data.fetch_derivatives --since 2020-01-01
出力: data/processed/eth_derivatives_8h.parquet
"""
import argparse, io, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import requests

BASE = "https://data.binance.vision/data/futures/um"
SYMBOL = "ETHUSDT"


def _read_zip_csv(content: bytes) -> pd.DataFrame:
    z = zipfile.ZipFile(io.BytesIO(content))
    name = z.namelist()[0]
    raw = z.read(name).decode()
    first = raw.splitlines()[0]
    header = 0 if any(ch.isalpha() for ch in first.split(",")[0]) else None
    return pd.read_csv(io.StringIO(raw), header=header)


def _get(url: str) -> bytes | None:
    r = requests.get(url, timeout=60)
    if r.status_code == 404:
        return None
    r.raise_for_status()
    return r.content


def fetch_funding(since: str, until: str, cache: Path) -> pd.DataFrame:
    cache.mkdir(parents=True, exist_ok=True)
    parts = []
    for per in pd.period_range(since, until, freq="M"):
        cf = cache / f"funding_{per}.parquet"
        if cf.exists():
            parts.append(pd.read_parquet(cf)); continue
        content = _get(f"{BASE}/monthly/fundingRate/{SYMBOL}/{SYMBOL}-fundingRate-{per}.zip")
        if content is None:
            continue
        df = _read_zip_csv(content)
        df.columns = ["calc_time", "interval_h", "funding_rate"][: len(df.columns)]
        ts = pd.to_datetime(df["calc_time"], unit="ms", utc=True).dt.floor("h")
        out = pd.DataFrame({"timestamp": ts, "funding_rate": df["funding_rate"].astype(float)})
        out = out.drop_duplicates(subset=["timestamp"], keep="last")
        out.to_parquet(cf)
        parts.append(out)
    return pd.concat(parts).sort_values("timestamp") if parts else pd.DataFrame()


def fetch_premium(since: str, until: str, cache: Path) -> pd.DataFrame:
    cache.mkdir(parents=True, exist_ok=True)
    parts = []
    for per in pd.period_range(since, until, freq="M"):
        cf = cache / f"premium_{per}.parquet"
        if cf.exists():
            parts.append(pd.read_parquet(cf)); continue
        content = _get(f"{BASE}/monthly/premiumIndexKlines/{SYMBOL}/1h/{SYMBOL}-1h-{per}.zip")
        if content is None:
            continue
        df = _read_zip_csv(content)
        df.columns = ["open_time", "open", "high", "low", "close", "volume", "close_time",
                      "qv", "count", "tbv", "tbqv", "ignore"][: len(df.columns)]
        ts = pd.to_datetime(df["open_time"], unit="ms", utc=True)
        out = pd.DataFrame({"timestamp": ts, "premium": df["close"].astype(float)})
        out.to_parquet(cf)
        parts.append(out)
    if not parts:
        return pd.DataFrame()
    d = pd.concat(parts).sort_values("timestamp").set_index("timestamp")
    return d["premium"].resample("8h").last().rename("premium").reset_index()


def _metrics_day(day: pd.Timestamp, cache: Path) -> pd.DataFrame | None:
    cf = cache / f"metrics_{day.date()}.parquet"
    if cf.exists():
        return pd.read_parquet(cf)
    content = _get(f"{BASE}/daily/metrics/{SYMBOL}/{SYMBOL}-metrics-{day.date()}.zip")
    if content is None:
        return None
    df = _read_zip_csv(content)
    df.columns = ["create_time", "symbol", "oi", "oi_value", "top_ls", "top_ls_sum",
                  "ls_ratio", "taker_ls"][: len(df.columns)]
    ts = pd.to_datetime(df["create_time"], utc=True)
    d = pd.DataFrame({"timestamp": ts,
                      "oi": df["oi"].astype(float), "oi_value": df["oi_value"].astype(float),
                      "ls_ratio": df["ls_ratio"].astype(float), "taker_ls": df["taker_ls"].astype(float)})
    out = d.set_index("timestamp").resample("8h").last().dropna(subset=["oi"]).reset_index()
    out.to_parquet(cf)
    return out


def fetch_metrics(since: str, until: str, cache: Path) -> pd.DataFrame:
    cache.mkdir(parents=True, exist_ok=True)
    days = pd.date_range(since, until, freq="D", tz="UTC")
    with ThreadPoolExecutor(max_workers=16) as ex:
        parts = [p for p in ex.map(lambda d: _metrics_day(d, cache), days) if p is not None]
    return pd.concat(parts).sort_values("timestamp") if parts else pd.DataFrame()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default="2020-01-01")
    ap.add_argument("--until", default=None)
    ap.add_argument("--cache-dir", default="data/cache/binance_vision_deriv")
    ap.add_argument("--out", default="data/processed/eth_derivatives_8h.parquet")
    a = ap.parse_args()
    until = a.until or str(pd.Timestamp.now(tz="UTC").date())
    cache = Path(a.cache_dir) / SYMBOL
    funding = fetch_funding(a.since, until, cache)
    premium = fetch_premium(a.since, until, cache)
    metrics = fetch_metrics(a.since, until, cache)
    print(f"funding rows={len(funding)}, premium rows={len(premium)}, metrics rows={len(metrics)}")
    df = funding.merge(premium, on="timestamp", how="outer").merge(metrics, on="timestamp", how="outer")
    df = df.sort_values("timestamp")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.out, index=False)
    print(f"saved {a.out}: {len(df)} rows, {df.timestamp.min()} .. {df.timestamp.max()}")
    print(df.head(3).to_string())


if __name__ == "__main__":
    main()
