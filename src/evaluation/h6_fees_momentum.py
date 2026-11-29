"""H6 チェーン手数料 (ETH建て) のアクティビティ・モメンタム (研究計画v2).

データ: Coin Metrics Community の FeeTotNtv (ETH L1, 日次, ETH建て)。
L2手数料は無料データでは取得できず L1のみ (計画からの縮小, 限界として記録)。
Dencun (2024-03) 以降L1手数料は構造的に低下したが、MA比はスケールフリーなので影響は緩和される。

検証: (A) 週次フォワードリターンへの増分予測力 (TSMOM信号を制御した回帰)
      (B) TSMOM14ロングを fee_mom>0 の週だけに絞るゲート
採用基準: 2025-26 Sharpe改善 >= +0.10 かつ 全期間の悪化 <= 0.05。
使い方: python -m src.evaluation.h6_fees_momentum
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.evaluation.h1_ensemble_momentum import tsmom14_pos, run_strategy, metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fees", default="data/processed/eth_fees_daily.parquet")
    ap.add_argument("--panel", default="data/processed/panel_daily.parquet")
    ap.add_argument("--out-result", default="experiments/h6_result.json")
    a = ap.parse_args()
    fees = pd.read_parquet(a.fees)["fee_eth"]; fees.index = pd.to_datetime(fees.index)
    fee_mom = np.log(fees.rolling(30).mean() / fees.rolling(90).mean())
    panel = pd.read_parquet(a.panel); panel.index = pd.to_datetime(panel.index)
    close = panel["ETHUSDT"].dropna().sort_index()
    fm = fee_mom.reindex(close.index)
    ret = np.log(close / close.shift(1))
    # (A) 週次: 判定日の tsmom符号 と fee_mom で翌7日リターンを説明
    dec = close.index[::7]
    sig = np.sign(np.log(close / close.shift(14)))
    fwd7 = ret.rolling(7).sum().shift(-7)
    ev = pd.DataFrame({"sig": sig.loc[dec], "fm": fm.loc[dec], "fwd7": fwd7.loc[dec]}).dropna()
    ev = ev[ev.index >= "2020-07-01"]
    X1 = np.c_[np.ones(len(ev)), ev["sig"]]
    X2 = np.c_[np.ones(len(ev)), ev["sig"], ev["fm"]]
    y = ev["fwd7"].values
    def ols(X):
        beta, res, *_ = np.linalg.lstsq(X, y, rcond=None)
        pred = X @ beta
        ss = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        dof = len(y) - X.shape[1]
        s2 = ((y - pred) ** 2).sum() / dof
        se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
        return beta, se, ss
    b1, _, r1 = ols(X1); b2, s2v, r2 = ols(X2)
    test_a = {"n_weeks": int(len(ev)), "r2_tsmom_only": float(r1), "r2_with_fees": float(r2),
              "fee_coef": float(b2[2]), "fee_t": float(b2[2] / s2v[2])}
    # (B) ゲート: 判定日に fee_mom<=0 ならロング見送り
    pos_base = tsmom14_pos(close)
    gate = pd.Series(True, index=close.index); cur = True
    for i in range(len(close)):
        if i % 7 == 0:
            v = fm.iloc[i]
            cur = bool(not np.isnan(v) and v > 0)
        gate.iloc[i] = cur
    pos_gate = pos_base.where(gate, 0.0)
    result = {"test_a_incremental": test_a, "variants": {}}
    for label, pos in [("tsmom14", pos_base), ("tsmom14_fee_gate", pos_gate)]:
        pnl = run_strategy(close, pos, 0.0010)
        row = {}
        for wname, mask in [("all", close.index), ("2025_26", close.index[close.index >= "2025-01-01"])]:
            m = metrics(pnl.loc[mask], pos.loc[mask])
            row[wname] = {"sharpe": m["sharpe"], "total_return": m["total_return"], "max_dd": m["max_dd"]}
        result["variants"][label] = row
    gain = result["variants"]["tsmom14_fee_gate"]["2025_26"]["sharpe"] - result["variants"]["tsmom14"]["2025_26"]["sharpe"]
    allchg = result["variants"]["tsmom14_fee_gate"]["all"]["sharpe"] - result["variants"]["tsmom14"]["all"]["sharpe"]
    result["verdict"] = {"sharpe_gain_2025_26": float(gain), "sharpe_change_all": float(allchg),
                         "adopt_gate": bool(gain >= 0.10 and allchg >= -0.05)}
    Path(a.out_result).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out_result).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
