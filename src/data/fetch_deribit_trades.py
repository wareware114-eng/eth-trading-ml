"""H4プロキシ用: Deribit 公式履歴API (history.deribit.com) から ETH オプション約定を取得。

各日 最大 MAX_TRADES 件まで (時刻順サンプル)。キャッシュ: data/cache/deribit_trades/ETH_YYYY-MM-DD.parquet
使い方: python -m src.data.fetch_deribit_trades [--start 2020-01-01] [--end 2026-11-28]
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd
import requests

MAX_TRADES = 2000
URL = "https://history.deribit.com/api/v2/public/get_last_trades_by_currency_and_time"


def fetch_day(day: pd.Timestamp) -> str:
    cache = Path("data/cache/deribit_trades")
    cf = cache / f"ETH_{day.date()}.parquet"
    if cf.exists():
        return "cached"
    start = int(day.timestamp() * 1000)
    end = start + 86400000
    rows, cur = [], start
    while len(rows) < MAX_TRADES:
        r = requests.get(URL, params={"currency": "ETH", "kind": "option", "start_timestamp": cur,
                                      "end_timestamp": end, "count": 1000}, timeout=30)
        if r.status_code == 429:
            return "rate_limited"
        res = r.json().get("result", {})
        tr = res.get("trades", [])
        if not tr:
            break
        rows += tr
        if not res.get("has_more"):
            break
        cur = tr[-1]["timestamp"] + 1
    keep = ["timestamp", "instrument_name", "iv", "amount", "price", "index_price", "direction"]
    df = pd.DataFrame([{k: t.get(k) for k in keep} for t in rows[:MAX_TRADES]])
    cache.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cf)
    return f"{len(df)}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2020-01-01")
    ap.add_argument("--end", default="2026-11-28")
    a = ap.parse_args()
    days = pd.date_range(a.start, a.end, freq="D", tz="UTC")
    with ThreadPoolExecutor(max_workers=6) as ex:
        results = list(ex.map(fetch_day, days))
    rl = results.count("rate_limited")
    got = sum(1 for r in results if r not in ("cached", "rate_limited"))
    print(f"days={len(days)} newly_fetched={got} cached={results.count('cached')} rate_limited={rl}")


if __name__ == "__main__":
    main()
