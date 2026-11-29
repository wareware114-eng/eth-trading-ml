"""H2 クロスセクション型ファンディング・キャリー (研究計画v2).

週次リバランス: 過去7日平均fundingで順位付けし、下位1/3ロング / 上位1/3ショート
(perp, ドルニュートラル, 等ボラウェイト)。funding収支と価格レグ損益を分離して報告。
ユニバース条件 (時点情報): 上場から1年以上 + 過去30日出来高中央値 > $10m。

コスト: 片道5bp × 回転率。評価窓: 全期間 / 2024-26 (OOS判定窓)。
棄却基準: OOS net Sharpe <0.3 / 価格レグ損失がfunding収入を2年連続で上回る /
最良の1銘柄を除くと OOS Sharpe がマイナス / 年次ネットが米3ヶ月債 (目安 年4%→週0.077%) 以下。

使い方: python -m src.evaluation.h2_funding_carry
出力: experiments/h2_weekly.csv, experiments/h2_result.json
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd

COST = 0.0005
MIN_QVOL = 10_000_000


def weekly_strategy(fund: pd.DataFrame, close: pd.DataFrame, qvol: pd.DataFrame, frac: float = 1 / 3) -> pd.DataFrame:
    ret = np.log(close / close.shift(1))
    vol30 = ret.rolling(30).std()
    qmed30 = qvol.rolling(30).median()
    fund7 = fund.rolling(7).mean()
    first_valid = {c: fund[c].first_valid_index() for c in fund.columns}
    dates = close.index[::7]
    rows, prev_w = [], pd.Series(dtype=float)
    for d in dates:
        if d not in fund7.index:
            continue
        sig = fund7.loc[d].dropna()
        elig = [c for c in sig.index
                if first_valid[c] is not None and (d - first_valid[c]).days >= 365
                and qmed30.loc[d].get(c, 0) > MIN_QVOL and not np.isnan(vol30.loc[d].get(c, np.nan))]
        if len(elig) < 6:
            continue
        sig = sig[elig].sort_values()
        k = max(1, int(len(elig) * frac))
        longs, shorts = sig.index[:k], sig.index[-k:]
        w = pd.Series(0.0, index=close.columns)
        for side, cols in [(1.0, longs), (-1.0, shorts)]:
            iv = 1.0 / vol30.loc[d, list(cols)]
            w[list(cols)] = side * iv / iv.sum()
        # 翌週の損益: 価格レグと fundingレグ (ロングはfundingを払う: -w×fund累積)
        nxt = close.index[close.index > d]
        if len(nxt) < 7:
            break
        end = nxt[6]
        price_pnl, fund_pnl = {}, {}
        for c in close.columns:
            if w[c] == 0:
                continue
            seg_ret = ret.loc[(ret.index > d) & (ret.index <= end), c]
            seg_fund = fund.loc[(fund.index > d) & (fund.index <= end), c]
            price_pnl[c] = w[c] * seg_ret.sum()
            fund_pnl[c] = -w[c] * seg_fund.sum()
        turn = float((w - prev_w.reindex(close.columns).fillna(0.0)).abs().sum())
        rows.append({"date": d, "price_pnl": float(sum(price_pnl.values())),
                     "funding_pnl": float(sum(fund_pnl.values())),
                     "cost": turn * COST, "turnover": turn,
                     "n_long": len(longs), "n_short": len(shorts),
                     **{f"contrib_{c}": price_pnl.get(c, 0.0) + fund_pnl.get(c, 0.0) for c in close.columns}})
        prev_w = w
    return pd.DataFrame(rows)


def sharpe(x: pd.Series) -> float:
    return float(x.mean() / x.std() * np.sqrt(52)) if x.std() > 0 else 0.0


def summarize(wk: pd.DataFrame, label: str) -> dict:
    net = wk["price_pnl"] + wk["funding_pnl"] - wk["cost"]
    eq = (1 + net).cumprod()
    return {"label": label, "weeks": len(wk), "net_sharpe": sharpe(net),
            "total_net": float(eq.iloc[-1] - 1), "max_dd": float((eq / eq.cummax() - 1).min()),
            "mean_price_pnl_wk": float(wk["price_pnl"].mean()), "mean_funding_pnl_wk": float(wk["funding_pnl"].mean()),
            "mean_cost_wk": float(wk["cost"].mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--funding", default="data/processed/perp_funding_daily.parquet")
    ap.add_argument("--close", default="data/processed/perp_close_daily.parquet")
    ap.add_argument("--qvol", default="data/processed/perp_qvol_daily.parquet")
    ap.add_argument("--out-csv", default="experiments/h2_weekly.csv")
    ap.add_argument("--out-result", default="experiments/h2_result.json")
    ap.add_argument("--frac", type=float, default=1 / 3, help="ロング/ショートに使う分位 (1/3=三分位, 0.2=五分位)")
    a = ap.parse_args()
    fund = pd.read_parquet(a.funding); close = pd.read_parquet(a.close); qvol = pd.read_parquet(a.qvol)
    for df in (fund, close, qvol):
        df.index = pd.to_datetime(df.index)
    common = close.index.intersection(fund.index)
    fund, close, qvol = fund.loc[common], close.loc[common], qvol.loc[common]
    wk = weekly_strategy(fund.sort_index(), close.sort_index(), qvol.sort_index(), frac=a.frac)
    Path(a.out_csv).parent.mkdir(parents=True, exist_ok=True)
    wk.to_csv(a.out_csv, index=False)
    oos = wk[wk["date"] >= "2024-01-01"]
    result = {"all": summarize(wk, "all"), "oos_2024_26": summarize(oos, "oos")}
    # 年次: 価格レグ vs fundingレグ
    wk["year"] = pd.to_datetime(wk["date"]).dt.year
    yearly = wk.groupby("year").agg(price=("price_pnl", "sum"), funding=("funding_pnl", "sum"),
                                    cost=("cost", "sum"), weeks=("date", "count")).reset_index()
    result["yearly"] = yearly.to_dict("records")
    result["price_leg_worse_years"] = yearly[yearly.price + yearly.funding - yearly.cost < 0]["year"].tolist()
    # 最良銘柄を除いた OOS Sharpe
    contrib_cols = [c for c in wk.columns if c.startswith("contrib_")]
    oos_contrib = oos[contrib_cols].sum().sort_values(ascending=False)
    best_coin = oos_contrib.index[0].replace("contrib_", "")
    net_oos = oos["price_pnl"] + oos["funding_pnl"] - oos["cost"]
    net_ex_best = net_oos - oos[f"contrib_{best_coin}"]
    result["best_coin_oos"] = best_coin
    result["oos_sharpe_ex_best"] = sharpe(net_ex_best)
    result["kill_checks"] = {
        "oos_sharpe_lt_0.3": bool(result["oos_2024_26"]["net_sharpe"] < 0.3),
        "ex_best_negative": bool(result["oos_sharpe_ex_best"] < 0),
        "mean_net_wk_below_tbill_0.077pct": bool(net_oos.mean() < 0.00077),
    }
    result["success"] = not any(result["kill_checks"].values())
    Path(a.out_result).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
