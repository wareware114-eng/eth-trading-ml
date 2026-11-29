"""Exp.3 デリバティブ極端値 (研究計画 docs/RESEARCH_PLAN.md).

事前登録した仮説:
- funding / basis(premium) が expanding percentile で上位decile (=ロング混雑)
  → その後のリターンは負 (特に ΔOI>0 を伴う場合)
- 下位decile (=ショート混雑) → その後のリターンは正
線形の関係は見ない。尾部だけを見る。

評価: イベントスタディ (平均フォワードリターン + ブロックブートストラップ95%CI)、
期間前半/後半での符号安定性、非重複の tradable 版 (往復30bpコスト)。

使い方: python -m src.evaluation.exp3_derivatives
入力: data/processed/eth_derivatives_8h.parquet, 特徴量Parquet (価格)
出力: experiments/exp3_events.csv, experiments/exp3_result.json
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd

HORIZONS = {"8h": 1, "24h": 3, "72h": 9}   # 8hグリッドの本数
RT_COST = 0.0030                            # 往復 30bp
RNG = np.random.default_rng(42)


def block_bootstrap_ci(x: np.ndarray, block: int = 21, n: int = 2000) -> tuple[float, float]:
    x = x[~np.isnan(x)]
    if len(x) < 30:
        return (float("nan"), float("nan"))
    nb = int(np.ceil(len(x) / block))
    means = []
    for _ in range(n):
        starts = RNG.integers(0, len(x) - block, nb)
        sample = np.concatenate([x[s:s + block] for s in starts])[: len(x)]
        means.append(sample.mean())
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def expanding_pct(s: pd.Series, min_hist: int = 540) -> pd.Series:
    """各時点までの履歴だけを使った percentile rank (0..1)。"""
    vals = s.values
    out = np.full(len(vals), np.nan)
    hist = []
    import bisect
    for i, v in enumerate(vals):
        if not np.isnan(v):
            if len(hist) >= min_hist:
                out[i] = bisect.bisect_right(hist, v) / len(hist)
            bisect.insort(hist, v)
    return pd.Series(out, index=s.index)


def build_frame(deriv: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    px = prices[["timestamp", "close"]].copy()
    px["timestamp"] = pd.to_datetime(px["timestamp"])
    px = px.set_index("timestamp")["close"].resample("8h").last()
    d = deriv.copy()
    d["timestamp"] = pd.to_datetime(d["timestamp"]).dt.floor("8h")
    d = d.groupby("timestamp").last().sort_index()
    df = pd.DataFrame({"close": px}).join(d, how="inner")
    df["ret_fwd_8h"] = np.log(df["close"].shift(-1) / df["close"])
    df["ret_fwd_24h"] = np.log(df["close"].shift(-3) / df["close"])
    df["ret_fwd_72h"] = np.log(df["close"].shift(-9) / df["close"])
    df["oi_chg_24h"] = df["oi"].pct_change(3)
    df["funding_pct"] = expanding_pct(df["funding_rate"])
    df["premium_pct"] = expanding_pct(df["premium"])
    return df.reset_index()


def event_study(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    mid = df["timestamp"].iloc[len(df) // 2]
    events = {
        "funding_top": df["funding_pct"] >= 0.9,
        "funding_bottom": df["funding_pct"] <= 0.1,
        "funding_top_oi_up": (df["funding_pct"] >= 0.9) & (df["oi_chg_24h"] > 0),
        "premium_top": df["premium_pct"] >= 0.9,
        "premium_bottom": df["premium_pct"] <= 0.1,
    }
    rows, summary = [], {}
    for name, mask in events.items():
        for h, col in [("8h", "ret_fwd_8h"), ("24h", "ret_fwd_24h"), ("72h", "ret_fwd_72h")]:
            for period, pmask in [("all", df["timestamp"].notna()),
                                  ("first_half", df["timestamp"] < mid),
                                  ("second_half", df["timestamp"] >= mid)]:
                x = df.loc[mask & pmask, col].dropna().values
                if len(x) < 10:
                    continue
                lo, hi = block_bootstrap_ci(x) if period == "all" else (float("nan"), float("nan"))
                rows.append({"event": name, "horizon": h, "period": period, "n": len(x),
                             "mean_fwd_ret": float(np.mean(x)), "ci_lo": lo, "ci_hi": hi})
    ev = pd.DataFrame(rows)
    # スプレッド (top - bottom) funding, all期間
    for h, col in [("24h", "ret_fwd_24h"), ("72h", "ret_fwd_72h")]:
        top = df.loc[events["funding_top"], col].dropna().values
        bot = df.loc[events["funding_bottom"], col].dropna().values
        lo, hi = block_bootstrap_ci(np.r_[top, -bot])  # 参考: 結合分布の平均差近似ではなく個別CIを優先
        summary[f"funding_spread_{h}"] = {"top_mean": float(np.mean(top)), "bottom_mean": float(np.mean(bot)),
                                          "spread": float(np.mean(top) - np.mean(bot)), "n_top": len(top), "n_bottom": len(bot)}
    return ev, summary


def tradable(df: pd.DataFrame) -> dict:
    """非重複: 混雑イベントで逆張りエントリーし72h保有、往復30bp。"""
    out = {}
    for name, mask, side in [("short_crowded_long", df["funding_pct"] >= 0.9, -1.0),
                             ("long_crowded_short", df["funding_pct"] <= 0.1, 1.0)]:
        rets, i = [], 0
        idx = np.where(mask.fillna(False).values)[0]
        taken_until = -1
        for j in idx:
            if j <= taken_until or j + 9 >= len(df):
                continue
            r = side * df["ret_fwd_72h"].iloc[j] - RT_COST
            if not np.isnan(r):
                rets.append(r); taken_until = j + 9
        if rets:
            rets = np.array(rets)
            out[name] = {"trades": len(rets), "mean_net": float(rets.mean()),
                         "total_net": float(np.prod(1 + rets) - 1),
                         "win_rate": float(np.mean(rets > 0))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deriv", default="data/processed/eth_derivatives_8h.parquet")
    ap.add_argument("--features", default="data/features/eth_1h_features.parquet")
    ap.add_argument("--oof", default="experiments/oof_predictions.parquet")
    ap.add_argument("--out-events", default="experiments/exp3_events.csv")
    ap.add_argument("--out-result", default="experiments/exp3_result.json")
    a = ap.parse_args()
    deriv = pd.read_parquet(a.deriv)
    src = a.features if Path(a.features).exists() else a.oof
    prices = pd.read_parquet(src)
    df = build_frame(deriv, prices)
    print(f"frame: {len(df)} 8h bars, {df.timestamp.min()} .. {df.timestamp.max()}")
    ev, summary = event_study(df)
    tr = tradable(df)
    Path(a.out_events).parent.mkdir(parents=True, exist_ok=True)
    ev.to_csv(a.out_events, index=False)
    result = {"spreads": summary, "tradable_72h": tr}
    Path(a.out_result).write_text(json.dumps(result, indent=2))
    print(ev[ev.period == "all"].to_string(index=False))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
