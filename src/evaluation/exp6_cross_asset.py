"""Exp.6 クロスアセット・バスケット (研究計画 docs/RESEARCH_PLAN.md).

銘柄集合は2020年時点の流動性上位で固定 (サバイバーシップ回避):
BTC, ETH, XRP, LTC, BCH, ADA, LINK, XLM, TRX, EOS (USDT建て)

Test A (ETHスピルオーバー): 拡張窓リッジで「各銘柄の過去7日リターン → ETH翌7日リターン」を予測。
  all銘柄 / BTCのみ / ETH自身のみ を比較 (OOS R², 符号戦略のSharpe)。
Test B (クロスセクション): 週次で「他銘柄の平均過去7日リターン (スピルオーバー信号)」の
  上位3銘柄ロング / 下位3銘柄ショート。対照は自銘柄モメンタム信号版。

使い方: python -m src.evaluation.exp6_cross_asset
入力: data/processed/panel_daily.parquet (date × 銘柄の終値) — fetch_panel で生成可
出力: experiments/exp6_result.json
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd

COST = 0.0015
UNIVERSE = ["BTCUSDT", "ETHUSDT", "XRPUSDT", "LTCUSDT", "BCHUSDT",
            "ADAUSDT", "LINKUSDT", "XLMUSDT", "TRXUSDT", "EOSUSDT"]


def ridge_fit(X: np.ndarray, y: np.ndarray, alpha: float = 10.0) -> np.ndarray:
    X1 = np.c_[np.ones(len(X)), X]
    A = X1.T @ X1 + alpha * np.eye(X1.shape[1])
    A[0, 0] -= alpha  # 切片は罰しない
    return np.linalg.solve(A, X1.T @ y)


def sharpe(x: np.ndarray, periods: int = 52) -> float:
    return float(np.mean(x) / np.std(x) * np.sqrt(periods)) if np.std(x) > 0 else 0.0


def test_a(panel: pd.DataFrame) -> dict:
    ret7 = np.log(panel / panel.shift(7))
    eth_fwd7 = np.log(panel["ETHUSDT"].shift(-7) / panel["ETHUSDT"])
    data = ret7.join(eth_fwd7.rename("y")).dropna()
    weeks = data.iloc[::7]  # 非重複の週次サンプル
    out = {}
    for name, cols in [("all", list(panel.columns)), ("btc_only", ["BTCUSDT"]), ("eth_only", ["ETHUSDT"])]:
        X_all = weeks[cols].values
        y_all = weeks["y"].values
        preds, ys, strat = [], [], []
        prev_pos = 0.0
        for i in range(52, len(weeks)):  # 最初の1年は学習。y_j (j<i) は週iの開始時点で実現済み
            beta = ridge_fit(X_all[:i], y_all[:i])
            p = float(np.r_[1.0, X_all[i]] @ beta)
            pos = 1.0 if p > 0 else 0.0
            strat.append(pos * y_all[i] - abs(pos - prev_pos) * COST)
            prev_pos = pos
            preds.append(p); ys.append(y_all[i])
        preds, ys = np.array(preds), np.array(ys)
        ss = 1 - np.sum((ys - preds) ** 2) / np.sum(ys ** 2)
        out[name] = {"oos_r2": float(ss), "ic": float(np.corrcoef(preds, ys)[0, 1]),
                     "n_weeks": len(preds), "strategy_sharpe_weekly": sharpe(np.array(strat))}
    return out


def test_b(panel: pd.DataFrame) -> dict:
    ret7 = np.log(panel / panel.shift(7))
    fwd7 = np.log(panel.shift(-7) / panel)
    R = ret7.values
    S = np.nansum(R, axis=1, keepdims=True)
    C = np.sum(~np.isnan(R), axis=1, keepdims=True)
    others = pd.DataFrame((S - R) / np.maximum(C - 1, 1), index=ret7.index, columns=ret7.columns)  # 他銘柄平均
    idx = ret7.index[::7]
    results = {}
    for name, sig in [("spillover", others), ("own_momentum", ret7)]:
        rets, prev = [], set()
        for d in idx:
            if d not in sig.index or d not in fwd7.index:
                continue
            s = sig.loc[d].dropna()
            f = fwd7.loc[d].dropna()
            s = s[s.index.isin(f.index)]
            if len(s) < 6:
                continue
            top = set(s.nlargest(3).index); bot = set(s.nsmallest(3).index)
            r = f[list(top)].mean() - f[list(bot)].mean()
            turn = len(top.symmetric_difference(prev)) / 3 if prev else 2.0
            rets.append(r - turn * COST)
            prev = top
        rets = np.array(rets)
        half = len(rets) // 2
        results[name] = {"total_return": float(np.prod(1 + rets) - 1), "sharpe_weekly": sharpe(rets),
                         "sharpe_first_half": sharpe(rets[:half]), "sharpe_second_half": sharpe(rets[half:]),
                         "n_weeks": len(rets)}
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default="data/processed/panel_daily.parquet")
    ap.add_argument("--out-result", default="experiments/exp6_result.json")
    a = ap.parse_args()
    panel = pd.read_parquet(a.panel)
    panel.index = pd.to_datetime(panel.index)
    panel = panel.sort_index()
    print(f"panel: {panel.shape}, {panel.index.min()} .. {panel.index.max()}, missing per col:\n{panel.isna().sum().to_dict()}")
    panel = panel.ffill(limit=3)
    result = {"test_a_eth_spillover": test_a(panel), "test_b_cross_section": test_b(panel)}
    Path(a.out_result).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out_result).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
