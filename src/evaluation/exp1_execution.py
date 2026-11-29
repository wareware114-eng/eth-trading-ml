"""Exp.1 コスト前提の実行設計 (研究計画 docs/RESEARCH_PLAN.md).

既存LightGBMのOOF予測に対し、実行ルールだけを変えて検証する:
- エントリー閾値: pred_return > entry (k × 片道コスト のグリッド)
- ヒステリシス: 保有中は pred_return > exit (exit < entry) の間は維持
- リバランス・クロック: ポジション変更は 1h / 4h 毎の時刻だけ許可
- long/flat のみ

規律: グリッド選択は選択期間 (OOF前半〜2024年末) だけで行い、
ホールドアウト (2025年〜) は一度だけ評価する。試行数も記録する。
コスト: 片道 15bp を本線、30bp をストレスとして両方報告。

使い方: python -m src.evaluation.exp1_execution
出力: experiments/exp1_grid.csv, experiments/exp1_result.json
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd

COST = 0.0015           # 片道 15bp (手数料+スリッページ)
K_GRID = [1, 2, 3, 5, 7, 10, 15]
EXIT_RATIOS = [0.0, 0.5]
CLOCKS = [1, 4]
SPLIT = "2025-01-01"    # これより前=選択期間, 以降=ホールドアウト


def build_positions(pred: np.ndarray, hours: np.ndarray, entry: float, exit_: float, clock: int) -> np.ndarray:
    """ヒステリシス + クロック制約つき long/flat ポジション系列を作る。"""
    pos = np.zeros(len(pred))
    state = 0.0
    for i in range(len(pred)):
        if hours[i] % clock == 0:  # 変更可能な時刻だけ判定
            if state == 0.0 and pred[i] > entry:
                state = 1.0
            elif state == 1.0 and pred[i] <= exit_:
                state = 0.0
        pos[i] = state
    return pos


def evaluate(returns: np.ndarray, pos: np.ndarray, cost: float) -> dict:
    turnover = np.abs(np.diff(np.r_[0.0, pos]))
    pnl = pos * returns - turnover * cost
    equity = np.cumprod(1 + pnl)
    years = len(returns) / (24 * 365)
    trades = int(turnover.sum())
    # 平均保有時間: ロング区間の長さの平均
    runs, cur = [], 0
    for p in pos:
        if p > 0:
            cur += 1
        elif cur:
            runs.append(cur); cur = 0
    if cur:
        runs.append(cur)
    return {
        "net_pnl": float(equity[-1] - 1),
        "net_sharpe": float(np.mean(pnl) / np.std(pnl) * np.sqrt(24 * 365)) if np.std(pnl) > 0 else 0.0,
        "max_dd": float(np.min(equity / np.maximum.accumulate(equity) - 1)),
        "trades": trades, "trades_per_year": trades / years if years else 0.0,
        "exposure": float(np.mean(pos > 0)),
        "avg_holding_h": float(np.mean(runs)) if runs else 0.0,
    }


def run(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    d = df.dropna(subset=["pred_return", "log_return_1h_fwd"]).sort_values("timestamp").reset_index(drop=True)
    d["hour"] = pd.to_datetime(d["timestamp"]).dt.hour
    sel = d[d["timestamp"] < SPLIT]
    hold = d[d["timestamp"] >= SPLIT]
    rows = []
    for k in K_GRID:
        entry = k * COST
        for er in EXIT_RATIOS:
            for clock in CLOCKS:
                for name, part in [("selection", sel), ("holdout", hold)]:
                    pos = build_positions(part["pred_return"].values, part["hour"].values, entry, entry * er, clock)
                    m15 = evaluate(part["log_return_1h_fwd"].values, pos, COST)
                    m30 = evaluate(part["log_return_1h_fwd"].values, pos, COST * 2)
                    rows.append({"k": k, "entry": entry, "exit_ratio": er, "clock_h": clock, "period": name,
                                 **{f"{kk}": vv for kk, vv in m15.items()},
                                 "net_pnl_30bp": m30["net_pnl"], "net_sharpe_30bp": m30["net_sharpe"]})
    grid = pd.DataFrame(rows)
    # ベースライン: ホールドアウトの buy&hold
    bh = evaluate(hold["log_return_1h_fwd"].values, np.ones(len(hold)), COST)
    # 選択期間の net_sharpe (15bp) で最良configを1つ選び、ホールドアウトで評価
    sel_rows = grid[grid.period == "selection"].sort_values("net_sharpe", ascending=False)
    best = sel_rows.iloc[0]
    ho = grid[(grid.period == "holdout") & (grid.k == best.k) & (grid.exit_ratio == best.exit_ratio)
              & (grid.clock_h == best.clock_h)].iloc[0]
    n_trials = int(len(sel_rows))
    verdict = {
        "n_trials": n_trials,
        "best_config_selection": {"k": float(best.k), "entry": float(best.entry),
                                  "exit_ratio": float(best.exit_ratio), "clock_h": int(best.clock_h),
                                  "selection_net_sharpe": float(best.net_sharpe), "selection_net_pnl": float(best.net_pnl)},
        "best_config_holdout": {"net_sharpe": float(ho.net_sharpe), "net_pnl": float(ho.net_pnl),
                                "net_sharpe_30bp": float(ho.net_sharpe_30bp), "net_pnl_30bp": float(ho.net_pnl_30bp),
                                "trades_per_year": float(ho.trades_per_year), "avg_holding_h": float(ho.avg_holding_h),
                                "exposure": float(ho.exposure), "max_dd": float(ho.max_dd)},
        "buyhold_holdout": {"net_sharpe": float(bh["net_sharpe"]), "net_pnl": float(bh["net_pnl"])},
    }
    # 成功/棄却 (計画書): OOS net Sharpe>0.5, 取引<1500/年, 30bpでもlong-onlyに勝つ
    verdict["success"] = bool(ho.net_sharpe > 0.5 and ho.trades_per_year < 1500 and ho.net_sharpe_30bp > bh["net_sharpe"])
    verdict["kill"] = bool(ho.net_pnl <= 0)
    return grid, verdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof", default="experiments/oof_predictions.parquet")
    ap.add_argument("--out-grid", default="experiments/exp1_grid.csv")
    ap.add_argument("--out-result", default="experiments/exp1_result.json")
    a = ap.parse_args()
    df = pd.read_parquet(a.oof)
    grid, verdict = run(df)
    Path(a.out_grid).parent.mkdir(parents=True, exist_ok=True)
    grid.to_csv(a.out_grid, index=False)
    Path(a.out_result).write_text(json.dumps(verdict, indent=2))
    print(json.dumps(verdict, indent=2))
    print(grid[grid.period == "holdout"].sort_values("net_sharpe", ascending=False).head(10).to_string(index=False))


if __name__ == "__main__":
    main()
