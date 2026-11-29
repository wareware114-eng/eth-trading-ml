"""先行指標スキャン: ETHに先行しそうな指標の目星とリード・ラグ相関の実測.

候補は「先行する仕組みが説明できるもの」に絞る:
  暗号資産内: BTCリターン (市場全体の先行役), ETH/BTC比の変化, ETH funding水準
  マクロ日次 (Yahoo Finance): NASDAQ100, ドル指数DXY, VIX, 米10年金利,
    TLT (長期債), 金 (GLD), ドル円, 原油 (WTI), HYG (信用スプレッド代理)
  時間足: BTC→ETH のラグ 1〜6時間 (Binance Visionキャッシュ)

測り方: 日次は候補の営業日に揃え、ラグ -2..+2 (正のラグ = 候補が先行) の
相関を出す。n≈1,700 では SE≈0.024、多重比較 (約60検定) を考えると
|r| ≳ 0.085 が Bonferroni 5% の目安。前半 (2020-22) / 後半 (2023-26) で
符号が一致しないものは「先行」とは呼ばない。
時間足は n≈60,000 で何でも有意になるため、大きさと減衰の形で判断する。

これはスクリーニングであり、戦略の検証ではない。通過した候補は
別途 Walk-Forward で検証する。

使い方: python -m src.evaluation.lead_indicators
出力: experiments/lead_indicators_result.json
"""
import glob, io, json
from pathlib import Path
import numpy as np
import pandas as pd
import requests

YAHOO = {
    "nasdaq100": "%5ENDX", "dxy": "DX-Y.NYB", "vix": "%5EVIX", "us10y": "%5ETNX",
    "tlt": "TLT", "gold": "GLD", "usdjpy": "USDJPY=X", "wti": "CL=F", "hyg": "HYG",
}


def yahoo_daily(sym: str) -> pd.Series:
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}"
           "?period1=1577836800&period2=1796000000&interval=1d")
    r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
    j = r.json()["chart"]["result"][0]
    s = pd.Series(j["indicators"]["quote"][0]["close"],
                  index=pd.to_datetime(j["timestamp"], unit="s").normalize())
    return s.dropna()


def lag_corr(cand: pd.Series, eth_ret: pd.Series, lag: int) -> float:
    """lag>0: 候補が lag 日先行 (cand_t vs ETH_{t+lag})。"""
    shifted = eth_ret.shift(-lag)
    df = pd.DataFrame({"c": cand, "e": shifted}).dropna()
    return float(df["c"].corr(df["e"])) if len(df) > 100 else np.nan


def daily_scan(eth_ret: pd.Series) -> list[dict]:
    panel = pd.read_parquet("data/processed/panel_daily.parquet")
    btc = panel["BTCUSDT"].copy()
    btc.index = pd.to_datetime(btc.index).tz_localize(None).normalize()
    eth_c = panel["ETHUSDT"].copy()
    eth_c.index = btc.index
    fund = pd.read_parquet("data/processed/perp_funding_daily.parquet")["ETHUSDT"]
    fund.index = pd.to_datetime(fund.index).tz_localize(None).normalize()
    cands = {
        "btc_ret": np.log(btc / btc.shift(1)),
        "ethbtc_chg": np.log((eth_c / btc) / (eth_c / btc).shift(1)),
        "eth_funding_level": fund,  # 水準そのもの (変化でなく) が翌日と関係するか
    }
    for name, sym in YAHOO.items():
        try:
            px = yahoo_daily(sym)
            px.index = px.index.tz_localize(None)
            cands[name] = np.log(px / px.shift(1)) if name not in ("vix", "us10y") else px.diff()
        except Exception as e:
            print(f"  {name}: fetch failed ({e})")
    rows = []
    for name, cand in cands.items():
        cand = cand.dropna()
        row = {"candidate": name, "n": 0}
        base = pd.DataFrame({"c": cand, "e": eth_ret}).dropna()
        row["n"] = len(base)
        for lag in [-2, -1, 0, 1, 2]:
            row[f"lag{lag:+d}"] = lag_corr(cand, eth_ret, lag)
        for label, m in [("h1", eth_ret.index < "2023-01-01"), ("h2", eth_ret.index >= "2023-01-01")]:
            e = eth_ret[m]
            row[f"lag+1_{label}"] = lag_corr(cand.reindex(e.index), e, 1)
        rows.append(row)
    return rows


def hourly_btc_eth() -> dict:
    def load(sym: str) -> pd.Series:
        files = sorted(glob.glob(f"data/cache/binance_vision/{sym}_1h/*.parquet"))
        parts = []
        for f in files:
            d = pd.read_parquet(f)
            col = "timestamp_ms" if "timestamp_ms" in d.columns else "timestamp"
            ts = d[col]
            if not pd.api.types.is_datetime64_any_dtype(ts):
                ts = pd.to_datetime(ts, unit="ms")
            parts.append(pd.DataFrame({"timestamp": ts.dt.tz_localize(None),
                                       "close": d["close"].values}))
        d = pd.concat(parts)
        return d.drop_duplicates("timestamp").set_index("timestamp")["close"].sort_index()
    btc, eth = load("BTCUSDT"), load("ETHUSDT")
    df = pd.DataFrame({"btc": np.log(btc / btc.shift(1)), "eth": np.log(eth / eth.shift(1))}).dropna()
    out = {"n_hours": len(df), "lag0": float(df["btc"].corr(df["eth"]))}
    for k in range(1, 7):
        out[f"btc_leads_{k}h"] = float(df["btc"].corr(df["eth"].shift(-k)))
        out[f"eth_leads_{k}h"] = float(df["eth"].corr(df["btc"].shift(-k)))
    # BTCの大きな1h変動の後、ETHは追随するか (位置ベースのイベント平均)
    b, e = df["btc"].values, df["eth"].values
    ev = {}
    for label, mask in [("up", b > 0.01), ("down", b < -0.01)]:
        idx = np.where(mask)[0]
        rec = {"n": int(len(idx)), "btc_mean": float(b[idx].mean()),
               "eth_same_hour": float(e[idx].mean())}
        for k in [1, 2, 3, 6]:
            ok = idx + k < len(e)
            rec[f"eth_{k}h"] = float(e[idx[ok] + k].mean())
        ev[label] = rec
    out["event_study"] = ev
    return out


def main():
    panel = pd.read_parquet("data/processed/panel_daily.parquet")
    eth = panel["ETHUSDT"].copy()
    eth.index = pd.to_datetime(eth.index).tz_localize(None).normalize()
    eth_ret = np.log(eth / eth.shift(1))
    rows = daily_scan(eth_ret)
    print(f"{'候補':22s} {'lag-1':>7s} {'lag0':>7s} {'lag+1':>7s} {'lag+2':>7s} {'前半+1':>7s} {'後半+1':>7s} {'n':>6s}")
    for r in rows:
        print(f"{r['candidate']:22s} {r['lag-1']:+7.3f} {r['lag+0']:+7.3f} {r['lag+1']:+7.3f} {r['lag+2']:+7.3f} "
              f"{r['lag+1_h1']:+7.3f} {r['lag+1_h2']:+7.3f} {r['n']:6d}")
    h = hourly_btc_eth()
    print("\n時間足 BTC/ETH:")
    print(f"  同時 {h['lag0']:.3f} | BTC先行: " +
          " ".join(f"{k}h {h[f'btc_leads_{k}h']:+.3f}" for k in range(1, 7)))
    print(f"  ETH先行: " +
          " ".join(f"{k}h {h[f'eth_leads_{k}h']:+.3f}" for k in range(1, 7)))
    print(f"  BTCが±1%超動いた時間 (n={h['n_big_btc_hours']}, BTC平均 {h['btc_ret_big_hours_mean']*100:+.2f}%) の後のETH平均: " +
          " ".join(f"{k}h後 {h[f'eth_ret_after_big_btc_{k}h_mean']*100:+.3f}%" for k in [1, 2, 3]))
    out = {"daily": rows, "hourly_btc_eth": h}
    Path("experiments/lead_indicators_result.json").write_text(json.dumps(out, indent=2))
    print("\nsaved experiments/lead_indicators_result.json")


if __name__ == "__main__":
    main()
