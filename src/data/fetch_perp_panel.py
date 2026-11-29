"""H2用: Binance USD-M perp 複数銘柄の funding (8h) と日次klines を取得する。

月次zipをキャッシュしながら並列取得する (data/cache/binance_vision_deriv)。
使い方: python -m src.data.fetch_perp_panel
出力: data/processed/perp_funding_daily.parquet (date × 銘柄, 日次funding合計)
      data/processed/perp_close_daily.parquet   (date × 銘柄, perp日次終値)
      data/processed/perp_qvol_daily.parquet    (date × 銘柄, 日次quote出来高)
"""
import io, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import requests

BASE = "https://data.binance.vision/data/futures/um"
UNIVERSE = ["BTCUSDT", "ETHUSDT", "XRPUSDT", "LTCUSDT", "BCHUSDT", "ADAUSDT", "LINKUSDT",
            "XLMUSDT", "TRXUSDT", "EOSUSDT", "SOLUSDT", "DOGEUSDT", "DOTUSDT", "UNIUSDT",
            "AVAXUSDT", "MATICUSDT", "ATOMUSDT", "ETCUSDT", "FILUSDT", "NEARUSDT",
            # 追加検証用: 上場廃止銘柄 (LUNA, FTT, SRM, WAVES, OCEAN等) と往年の主要銘柄を含む拡張候補。
            # 実際のメンバー入りは「上場1年以上+出来高>$10m」の時点条件で決まる。
            "LUNAUSDT", "FTTUSDT", "SRMUSDT", "WAVESUSDT", "OCEANUSDT", "ZILUSDT", "ONTUSDT",
            "IOTAUSDT", "BATUSDT", "ZRXUSDT", "OMGUSDT", "ALGOUSDT", "DASHUSDT", "ZECUSDT",
            "XTZUSDT", "VETUSDT", "THETAUSDT", "XMRUSDT", "COMPUSDT", "SNXUSDT", "MKRUSDT",
            "YFIUSDT", "SUSHIUSDT", "AAVEUSDT", "CRVUSDT", "SANDUSDT", "MANAUSDT", "AXSUSDT",
            "CHZUSDT", "ENJUSDT", "GRTUSDT", "KSMUSDT", "FETUSDT", "INJUSDT", "SUIUSDT",
            "ARBUSDT", "OPUSDT", "APTUSDT", "LDOUSDT", "STXUSDT", "IMXUSDT", "GMTUSDT",
            "APEUSDT", "GALAUSDT", "DYDXUSDT", "BLURUSDT", "WLDUSDT", "SEIUSDT", "TIAUSDT"]


def _zip_csv(content: bytes) -> pd.DataFrame:
    z = zipfile.ZipFile(io.BytesIO(content))
    raw = z.read(z.namelist()[0]).decode()
    first = raw.splitlines()[0]
    header = 0 if any(ch.isalpha() for ch in first.split(",")[0]) else None
    return pd.read_csv(io.StringIO(raw), header=header)


def _get(url: str):
    r = requests.get(url, timeout=60)
    return None if r.status_code == 404 else r.content


def _funding_month(args) -> pd.DataFrame | None:
    sym, per, cache = args
    cf = cache / sym / f"funding_{per}.parquet"
    if cf.exists():
        return pd.read_parquet(cf)
    content = _get(f"{BASE}/monthly/fundingRate/{sym}/{sym}-fundingRate-{per}.zip")
    if content is None:
        return None
    df = _zip_csv(content)
    df.columns = ["calc_time", "interval_h", "funding_rate"][: len(df.columns)]
    ts = pd.to_datetime(df["calc_time"], unit="ms", utc=True).dt.floor("h")
    out = pd.DataFrame({"timestamp": ts, "funding_rate": df["funding_rate"].astype(float)})
    out = out.drop_duplicates(subset=["timestamp"], keep="last")
    cf.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(cf)
    return out


def _kline_month(args) -> pd.DataFrame | None:
    sym, per, cache = args
    cf = cache / sym / f"klines1d_{per}.parquet"
    if cf.exists():
        return pd.read_parquet(cf)
    content = _get(f"{BASE}/monthly/klines/{sym}/1d/{sym}-1d-{per}.zip")
    if content is None:
        return None
    df = _zip_csv(content)
    df.columns = ["open_time", "open", "high", "low", "close", "volume", "close_time",
                  "quote_volume", "count", "tbv", "tbqv", "ignore"][: len(df.columns)]
    v = df["open_time"].astype("int64").values
    v = np.where(v > 10**15, v, v * 1000)
    out = pd.DataFrame({"date": pd.to_datetime(v, unit="us", utc=True).floor("D"),
                        "close": df["close"].astype(float), "quote_volume": df["quote_volume"].astype(float)})
    cf.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(cf)
    return out


def main():
    cache = Path("data/cache/binance_vision_deriv")
    periods = [str(p) for p in pd.period_range("2020-01", "2026-11", freq="M")]
    jobs_f = [(s, p, cache) for s in UNIVERSE for p in periods]
    jobs_k = [(s, p, cache) for s in UNIVERSE for p in periods]
    with ThreadPoolExecutor(max_workers=16) as ex:
        f_parts = list(ex.map(_funding_month, jobs_f))
        k_parts = list(ex.map(_kline_month, jobs_k))
    fund = {}
    for (sym, _, _), part in zip(jobs_f, f_parts):
        if part is not None:
            fund.setdefault(sym, []).append(part)
    close, qvol = {}, {}
    for (sym, _, _), part in zip(jobs_k, k_parts):
        if part is not None:
            close.setdefault(sym, []).append(part)
    f_daily = {}
    for sym, parts in fund.items():
        d = pd.concat(parts)
        d["date"] = d["timestamp"].dt.floor("D")
        f_daily[sym] = d.groupby("date")["funding_rate"].sum()
    c_daily, q_daily = {}, {}
    for sym, parts in close.items():
        d = pd.concat(parts).drop_duplicates("date").set_index("date").sort_index()
        c_daily[sym] = d["close"]; q_daily[sym] = d["quote_volume"]
    out = Path("data/processed"); out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(f_daily).to_parquet(out / "perp_funding_daily.parquet")
    pd.DataFrame(c_daily).to_parquet(out / "perp_close_daily.parquet")
    pd.DataFrame(q_daily).to_parquet(out / "perp_qvol_daily.parquet")
    print("funding panel:", pd.DataFrame(f_daily).shape, "| close panel:", pd.DataFrame(c_daily).shape)


if __name__ == "__main__":
    main()
