"""Exp.6用: ユニバース銘柄の日次終値パネルを作る (スポットのキャッシュを再利用)。

使い方: python -m src.data.fetch_panel
出力: data/processed/panel_daily.parquet (index=date, columns=銘柄)
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.fetch_ohlcv import fetch_binance_vision
from src.evaluation.exp6_cross_asset import UNIVERSE


def main():
    cols = {}
    for sym in UNIVERSE:
        pair = sym.replace("USDT", "/USDT")
        df = fetch_binance_vision(pair, "1h", "2020-01-01", cache_dir="data/cache/binance_vision")
        v = df["timestamp_ms"].astype("int64").values
        v = np.where(v > 10**15, v, v * 1000)  # ms/µs混在を µs に統一
        ts = pd.to_datetime(v, unit="us", utc=True)
        cols[sym] = pd.Series(df["close"].values, index=ts).resample("1D").last()
        print(sym, len(cols[sym]))
    panel = pd.DataFrame(cols)
    out = Path("data/processed/panel_daily.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(out)
    print(f"saved {out}: {panel.shape}")


if __name__ == "__main__":
    main()
