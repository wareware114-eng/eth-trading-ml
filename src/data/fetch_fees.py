"""H6用: ETH L1 日次手数料 (ETH建て) を Coin Metrics Community API から取得する。

使い方: python -m src.data.fetch_fees
出力: data/processed/eth_fees_daily.parquet
"""
from pathlib import Path
import pandas as pd
import requests


def main():
    rows, token = [], None
    while True:
        params = {"assets": "eth", "metrics": "FeeTotNtv", "frequency": "1d",
                  "start_time": "2019-06-01", "page_size": 10000}
        if token:
            params["next_page_token"] = token
        d = requests.get("https://community-api.coinmetrics.io/v4/timeseries/asset-metrics",
                         params=params, timeout=60).json()
        rows += d.get("data", [])
        token = d.get("next_page_token")
        if not token:
            break
    s = pd.DataFrame(rows)
    s["date"] = pd.to_datetime(s["time"]).dt.tz_localize(None).dt.normalize().dt.tz_localize("UTC")
    fees = s.set_index("date")["FeeTotNtv"].astype(float).sort_index()
    out = Path("data/processed/eth_fees_daily.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    fees.to_frame("fee_eth").to_parquet(out)
    print("fees:", fees.shape, fees.index.min(), fees.index.max())


if __name__ == "__main__":
    main()
