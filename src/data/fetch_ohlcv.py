"""OHLCV取得 (Colab対応版).

Binance.com の取引APIは米国IP (Google Colab) から 451 で地域制限されるため、
デフォルトでは取引APIを使わない2系統を使う:

1. binance_vision (デフォルト): Binance公式の公開データアーカイブ
   https://data.binance.vision/ から月次/日次 klines zip を取得。
   静的ファイル配信なので地域制限を受けず、Binance現物そのものの価格が取れる。
2. coinbase: Coinbase Exchange 公開REST (米国から利用可)。ETH/USDT は無いので
   ETH/USD, BTC/USD に自動変換する。Visionが使えない場合のフォールバック。

使い方:
  python -m src.data.fetch_ohlcv --symbol ETH/USDT --timeframe 1h --since 2020-01-01
  python -m src.data.fetch_ohlcv --symbol ETH/USDT --source coinbase
"""
import argparse, io, zipfile
from datetime import date, timedelta
from pathlib import Path
import pandas as pd
import requests

VISION = "https://data.binance.vision/data/spot"
COLS = ["timestamp_ms", "open", "high", "low", "close", "volume"]


def _parse_kline_csv(raw: bytes) -> pd.DataFrame:
    # 新しいファイルはヘッダー付き、古いファイルは無し。両対応にする
    text_head = raw[:200].decode("utf-8", errors="ignore")
    has_header = "open_time" in text_head
    df = pd.read_csv(io.BytesIO(raw), header=0 if has_header else None)
    if not has_header:
        df.columns = ["open_time", "open", "high", "low", "close", "volume",
                      "close_time", "qav", "trades", "tbb", "tbq", "ignore"][:len(df.columns)]
    out = pd.DataFrame({
        "timestamp_ms": pd.to_numeric(df["open_time"], errors="coerce"),
        "open": pd.to_numeric(df["open"], errors="coerce"),
        "high": pd.to_numeric(df["high"], errors="coerce"),
        "low": pd.to_numeric(df["low"], errors="coerce"),
        "close": pd.to_numeric(df["close"], errors="coerce"),
        "volume": pd.to_numeric(df["volume"], errors="coerce"),
    })
    return out.dropna()


def _download_zip_csv(url: str):
    r = requests.get(url, timeout=60)
    if r.status_code != 200:
        return None
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        return _parse_kline_csv(z.read(z.namelist()[0]))


def _cached_download(url: str, cache_path, use_cache: bool, stats: dict):
    """月次(確定済み)・日次(過去日)ファイルは不変なので Parquet でキャッシュし再利用する。
    キャッシュ先: data/cache/binance_vision/<PAIR>_<tf>/monthly_YYYY-MM.parquet 等。
    Drive上のプロジェクトに置かれるため、Colabを再起動しても残る。"""
    if use_cache and cache_path is not None and Path(cache_path).exists():
        stats["cache_hits"] += 1
        return pd.read_parquet(cache_path)
    df = _download_zip_csv(url)
    if df is not None:
        stats["downloads"] += 1
        if use_cache and cache_path is not None:
            Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(cache_path, compression="zstd", index=False)
    return df


def fetch_binance_vision(symbol: str, timeframe: str, since: str,
                         cache_dir="data/cache/binance_vision", use_cache: bool = True) -> pd.DataFrame:
    if timeframe != "1h":
        raise ValueError("binance_vision path currently supports 1h only")
    pair = symbol.replace("/", "")
    start = date.fromisoformat(since)
    today = date.today()
    stats = {"cache_hits": 0, "downloads": 0}
    base = Path(cache_dir) / f"{pair}_{timeframe}" if use_cache else None
    frames = []
    y, m = start.year, start.month
    while (y, m) < (today.year, today.month):
        url = f"{VISION}/monthly/klines/{pair}/{timeframe}/{pair}-{timeframe}-{y:04d}-{m:02d}.zip"
        cp = base / f"monthly_{y:04d}-{m:02d}.parquet" if base else None
        df = _cached_download(url, cp, use_cache, stats)
        if df is not None:
            frames.append(df)
        m = m + 1 if m < 12 else 1
        y = y + 1 if m == 1 else y
    d = date(today.year, today.month, 1)
    while d < today:
        url = f"{VISION}/daily/klines/{pair}/{timeframe}/{pair}-{timeframe}-{d.isoformat()}.zip"
        cp = base / f"daily_{d.isoformat()}.parquet" if base else None
        df = _cached_download(url, cp, use_cache, stats)
        if df is not None:
            frames.append(df)
        d += timedelta(days=1)
    print(f"cache: hits={stats['cache_hits']}, downloads={stats['downloads']}")
    if not frames:
        raise RuntimeError("Binance Vision returned no data")
    return pd.concat(frames, ignore_index=True)


def fetch_coinbase(symbol: str, timeframe: str, since: str) -> pd.DataFrame:
    if timeframe != "1h":
        raise ValueError("coinbase path currently supports 1h only")
    product = symbol.replace("/USDT", "/USD").replace("/", "-")
    start = pd.Timestamp(since, tz="UTC")
    end_all = pd.Timestamp.now(tz="UTC").floor("h")
    frames, cur = [], start
    session = requests.Session()
    while cur < end_all:
        nxt = min(cur + pd.Timedelta(hours=300), end_all)
        r = session.get(f"https://api.exchange.coinbase.com/products/{product}/candles",
                        params={"start": cur.isoformat(), "end": nxt.isoformat(), "granularity": 3600},
                        timeout=30)
        r.raise_for_status()
        rows = r.json()
        if rows:
            f = pd.DataFrame(rows, columns=["ts_s", "low", "high", "open", "close", "volume"])
            f["timestamp_ms"] = f["ts_s"] * 1000
            frames.append(f[COLS])
        cur = nxt
    if not frames:
        raise RuntimeError("Coinbase returned no data")
    return pd.concat(frames, ignore_index=True)


def fetch(symbol, timeframe, since, source="auto", cache_dir="data/cache/binance_vision", use_cache=True):
    if source in ("auto", "binance_vision"):
        try:
            raw = fetch_binance_vision(symbol, timeframe, since, cache_dir=cache_dir, use_cache=use_cache)
            print("source: binance_vision")
        except Exception as e:
            if source == "binance_vision":
                raise
            print(f"binance_vision failed ({e}); falling back to coinbase")
            raw = fetch_coinbase(symbol, timeframe, since)
            print("source: coinbase")
    elif source == "coinbase":
        raw = fetch_coinbase(symbol, timeframe, since)
        print("source: coinbase")
    else:
        raise ValueError(f"unknown source: {source}")
    df = raw.copy()
    df.loc[df["timestamp_ms"] > 10**14, "timestamp_ms"] = df["timestamp_ms"] // 1000
    df["timestamp"] = pd.to_datetime(df["timestamp_ms"], unit="ms", utc=True)
    df = df[df["timestamp"] >= pd.Timestamp(since, tz="UTC")]
    df["available_at"] = df["timestamp"] + pd.Timedelta(hours=1)
    df["symbol"] = symbol
    return df.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="ETH/USDT")
    ap.add_argument("--timeframe", default="1h")
    ap.add_argument("--since", default="2020-01-01")
    ap.add_argument("--source", default="auto", choices=["auto", "binance_vision", "coinbase"])
    ap.add_argument("--exchange", default=None, help="compat, unused")
    ap.add_argument("--cache-dir", default="data/cache/binance_vision")
    ap.add_argument("--no-cache", action="store_true", help="キャッシュを使わず全件ダウンロードする")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    df = fetch(a.symbol, a.timeframe, a.since, a.source, cache_dir=a.cache_dir, use_cache=not a.no_cache)
    out = Path(a.out or f"data/raw/{a.symbol.replace('/', '_')}_{a.timeframe}.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, compression="zstd", index=False)
    print(f"saved {len(df)} rows -> {out}  range={df.timestamp.min()}..{df.timestamp.max()}")


if __name__ == "__main__":
    main()
