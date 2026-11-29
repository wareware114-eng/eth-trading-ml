"""Exp.4用: ETH/BTC 日次取引所フロー (Coin Metrics Community, 無料) を取得する。

使い方: python -m src.data.fetch_flows
出力: data/processed/eth_exchange_flows.parquet (flow_in_eth, flow_out_eth, netflow_eth)
"""
from pathlib import Path
import pandas as pd
import requests


def fetch(asset: str, metrics: str) -> pd.DataFrame:
    rows, token = [], None
    while True:
        params = {"assets": asset, "metrics": metrics, "frequency": "1d",
                  "start_time": "2019-01-01", "page_size": 10000}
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
    return s.set_index("date").sort_index()


def main():
    eth = fetch("eth", "FlowInExNtv,FlowOutExNtv")
    out = pd.DataFrame({
        "flow_in_eth": eth["FlowInExNtv"].astype(float),
        "flow_out_eth": eth["FlowOutExNtv"].astype(float),
    })
    out["netflow_eth"] = out["flow_in_eth"] - out["flow_out_eth"]
    p = Path("data/processed/eth_exchange_flows.parquet")
    p.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(p)
    print("flows:", out.shape, out.index.min(), out.index.max())


if __name__ == "__main__":
    main()
