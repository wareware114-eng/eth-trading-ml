"""Exp.5 日次モメンタム + (挑戦者) LightGBM日次 (研究計画 docs/RESEARCH_PLAN.md).

「退屈なベンチマーク」: 1〜4週の時系列モメンタム (Liu-Tsyvinski系) を
週次リバランスで評価する。以後のすべてのML結果はこれを超える必要がある。

ルール: 過去L日リターンの符号で long/flat (および long/short 版)。
位置は週の初めに決め、その週は固定。コスト片道15bp×ポジション変化量。
挑戦者: LightGBM日次 (過去リターン/ボラ特徴量 → 翌週リターン符号) が
利用可能なら Walk-Forward で併走させる。

使い方: python -m src.evaluation.exp5_momentum
出力: experiments/exp5_results.csv, experiments/exp5_result.json

注意 (2026-11-30 判明): 本モジュールの metrics は対数リターンを (1+pnl) で
複利化するため、累積リターンと Buy&Hold 比較が系統的に過小になる
(例: B&H の実価格比 +1,053% が +1.4% と表示される)。Sharpe は概ね妥当。
経済的に正しい会計 (単純リターン) と判定曜日の位相感応度は
docs/MODEL_SPEC.md 6.1/6.3 節を参照。過去の run 結果の再現性のため、
本モジュールの計算自体は変更しない。
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd

COST = 0.0015
LOOKBACKS = [7, 14, 28]


def daily_close(df: pd.DataFrame) -> pd.Series:
    d = df[["timestamp", "close"]].copy()
    d["timestamp"] = pd.to_datetime(d["timestamp"])
    return d.set_index("timestamp")["close"].resample("1D").last().dropna()


def metrics(pnl: pd.Series, pos: pd.Series) -> dict:
    eq = (1 + pnl).cumprod()
    years = len(pnl) / 365
    turnover = pos.diff().abs().sum()
    return {"total_return": float(eq.iloc[-1] - 1),
            "sharpe": float(pnl.mean() / pnl.std() * np.sqrt(365)) if pnl.std() > 0 else 0.0,
            "max_dd": float((eq / eq.cummax() - 1).min()),
            "turnover_per_year": float(turnover / years) if years else 0.0}


def tsmom(close: pd.Series, lookback: int, long_short: bool) -> tuple[pd.Series, pd.Series]:
    ret = np.log(close / close.shift(1))
    signal = np.log(close / close.shift(lookback))
    pos = pd.Series(0.0, index=close.index)
    cur = 0.0
    for i, dt in enumerate(close.index):
        if i % 7 == 0:  # 週次リバランス (系列の7日毎)
            s = signal.iloc[i]
            if np.isnan(s):
                cur = 0.0
            elif long_short:
                cur = 1.0 if s > 0 else -1.0
            else:
                cur = 1.0 if s > 0 else 0.0
        pos.iloc[i] = cur
    pos = pos.shift(1).fillna(0.0)  # 判定は前日closeまで、翌日から保有
    pnl = pos * ret.fillna(0.0) - pos.diff().abs().fillna(0.0) * COST
    return pnl, pos


def lgbm_challenger(close: pd.Series) -> dict | None:
    try:
        import lightgbm as lgb
    except Exception:
        return None
    ret = np.log(close / close.shift(1))
    feat = pd.DataFrame({
        "r1": ret, "r7": np.log(close / close.shift(7)), "r14": np.log(close / close.shift(14)),
        "r28": np.log(close / close.shift(28)), "vol14": ret.rolling(14).std(),
        "vol28": ret.rolling(28).std()})
    y = (np.log(close.shift(-7) / close) > 0).astype(float)
    data = feat.join(y.rename("y")).join(ret.rename("ret")).dropna()
    preds = pd.Series(index=data.index, dtype=float)
    years = sorted(set(data.index.year))
    for yr in years:
        tr = data[data.index.year < yr]
        te = data[data.index.year == yr]
        if len(tr) < 250 or len(te) == 0:
            continue
        m = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, verbose=-1)
        m.fit(tr[feat.columns], tr["y"])
        preds.loc[te.index] = m.predict_proba(te[feat.columns])[:, 1]
    weekly = preds.resample("7D").first()
    pos = (weekly > 0.5).astype(float)
    pos_daily = pos.reindex(close.index).ffill().shift(1).fillna(0.0)
    pnl = pos_daily * ret.fillna(0.0) - pos_daily.diff().abs().fillna(0.0) * COST
    m_all = metrics(pnl.dropna(), pos_daily.loc[pnl.dropna().index])
    return {"lgbm_daily_weekly": m_all}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/features/eth_1h_features.parquet")
    ap.add_argument("--oof", default="experiments/oof_predictions.parquet")
    ap.add_argument("--out-csv", default="experiments/exp5_results.csv")
    ap.add_argument("--out-result", default="experiments/exp5_result.json")
    a = ap.parse_args()
    src = a.features if Path(a.features).exists() else a.oof
    print("input:", src)
    close = daily_close(pd.read_parquet(src))
    print(f"daily bars: {len(close)}, {close.index.min()} .. {close.index.max()}")
    ret = np.log(close / close.shift(1))
    rows = []
    bh_pnl = ret.fillna(0.0)
    rows.append({"config": "buy_hold", "period": "all", **metrics(bh_pnl, pd.Series(1.0, index=close.index))})
    mid = close.index[len(close) // 2]
    for L in LOOKBACKS:
        for ls in [False, True]:
            pnl, pos = tsmom(close, L, ls)
            name = f"tsmom{L}_{'ls' if ls else 'lf'}"
            rows.append({"config": name, "period": "all", **metrics(pnl, pos)})
            for pname, m in [("first_half", close.index < mid), ("second_half", close.index >= mid)]:
                rows.append({"config": name, "period": pname, **metrics(pnl[m], pos[m])})
    res = pd.DataFrame(rows)
    Path(a.out_csv).parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(a.out_csv, index=False)
    out = {"table": res.to_dict("records")}
    ch = lgbm_challenger(close)
    out["challenger"] = ch
    Path(a.out_result).write_text(json.dumps(out, indent=2))
    print(res[res.period == "all"].to_string(index=False))
    print("challenger:", ch)


if __name__ == "__main__":
    main()
