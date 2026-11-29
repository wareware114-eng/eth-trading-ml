"""H1 アンサンブル・モメンタム + ボラ調整 + クラッシュ回避 (研究計画v2).

確認済み TSMOM14 を「置き換えずに強化」できるかの検証。
パラメータは計画書で事前凍結: ルックバック {7,14,30,60,120,250}、ボラ目標 年率20%
(60日RV, 上限1倍)、クラッシュ条件 = 60日DD>25% かつ 20日RV > 過去1年80%ile → 半減。

バリアント:
  tsmom14        : 素の14日 (週次判定, Exp.5と同一方式) = ベースライン
  ensemble       : ルックバック符号の平均 > 0 でロング (日次判定)
  ens_vol        : + ボラターゲット・スケーリング
  ens_vol_crash  : + クラッシュ・オーバーレイ (= H1 本体)
  donchian_vol   : Donchianブレイクアウト版アンサンブル + ボラ調整 (参考)
評価窓: all / 2023-24 (検証) / 2025-26 (最終, ここで判定)。コスト片道10bp と 20bp。
棄却基準 (2025-26): H1本体の Sharpe改善 <0.15 or MaxDD削減 <20% or 20bpで改善消失。

使い方: python -m src.evaluation.h1_ensemble_momentum
入力: data/processed/panel_daily.parquet
出力: experiments/h1_results.csv, experiments/h1_result.json
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd

LOOKBACKS = [7, 14, 30, 60, 120, 250]
TARGET_VOL = 0.20 / np.sqrt(365)   # 年率20% → 日次


def metrics(pnl: pd.Series, pos: pd.Series) -> dict:
    eq = (1 + pnl).cumprod()
    return {"total_return": float(eq.iloc[-1] - 1),
            "sharpe": float(pnl.mean() / pnl.std() * np.sqrt(365)) if pnl.std() > 0 else 0.0,
            "max_dd": float((eq / eq.cummax() - 1).min()),
            "turnover_per_year": float(pos.diff().abs().sum() / (len(pnl) / 365))}


def run_strategy(close: pd.Series, pos: pd.Series, cost: float) -> pd.Series:
    ret = np.log(close / close.shift(1)).fillna(0.0)
    p = pos.shift(1).fillna(0.0)
    return p * ret - p.diff().abs().fillna(0.0) * cost


def tsmom14_pos(close: pd.Series) -> pd.Series:
    sig = np.log(close / close.shift(14))
    pos = pd.Series(0.0, index=close.index)
    cur = 0.0
    for i in range(len(close)):
        if i % 7 == 0:
            s = sig.iloc[i]
            cur = 1.0 if (not np.isnan(s) and s > 0) else 0.0
        pos.iloc[i] = cur
    return pos


def ensemble_pos(close: pd.Series, lookbacks=LOOKBACKS) -> pd.Series:
    signs = pd.DataFrame({L: np.sign(np.log(close / close.shift(L))) for L in lookbacks})
    score = signs.mean(axis=1)
    return (score > 0).astype(float)


def donchian_pos(close: pd.Series, lookbacks=LOOKBACKS) -> pd.Series:
    states = pd.DataFrame(0.0, index=close.index, columns=lookbacks)
    for L in lookbacks:
        hi = close.rolling(L).max(); lo = close.rolling(L).min()
        st, cur = [], 0.0
        for i in range(len(close)):
            if not np.isnan(hi.iloc[i]):
                if close.iloc[i] >= hi.iloc[i]:
                    cur = 1.0
                elif close.iloc[i] <= lo.iloc[i]:
                    cur = 0.0
            st.append(cur)
        states[L] = st
    return (states.mean(axis=1) > 0.5).astype(float)


def vol_scale(close: pd.Series) -> pd.Series:
    ret = np.log(close / close.shift(1))
    rv60 = ret.rolling(60).std()
    return (TARGET_VOL / rv60).clip(upper=1.0).fillna(0.0)


def crash_factor(close: pd.Series) -> pd.Series:
    ret = np.log(close / close.shift(1))
    peak = close.rolling(60).max()
    dd = close / peak - 1
    rv20 = ret.rolling(20).std()
    thresh = rv20.rolling(365, min_periods=180).quantile(0.8)
    panic = (dd < -0.25) & (rv20 > thresh)
    return pd.Series(np.where(panic.fillna(False), 0.5, 1.0), index=close.index)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default="data/processed/panel_daily.parquet")
    ap.add_argument("--symbol", default="ETHUSDT")
    ap.add_argument("--out-csv", default="experiments/h1_results.csv")
    ap.add_argument("--out-result", default="experiments/h1_result.json")
    a = ap.parse_args()
    panel = pd.read_parquet(a.panel)
    panel.index = pd.to_datetime(panel.index)
    close = panel[a.symbol].dropna().sort_index()
    print(f"{a.symbol}: {len(close)} days, {close.index.min()} .. {close.index.max()}")
    vs = vol_scale(close); cf = crash_factor(close)
    positions = {
        "tsmom14": tsmom14_pos(close),
        "ensemble": ensemble_pos(close),
        "ens_vol": ensemble_pos(close) * vs,
        "ens_vol_crash": ensemble_pos(close) * vs * cf,
        "donchian_vol": donchian_pos(close) * vs,
    }
    windows = {"all": close.index, "2023_24": close.index[(close.index >= "2023-01-01") & (close.index < "2025-01-01")],
               "2025_26": close.index[close.index >= "2025-01-01"]}
    rows = []
    for name, pos in positions.items():
        for cost, clabel in [(0.0010, "10bp"), (0.0020, "20bp")]:
            pnl = run_strategy(close, pos, cost)
            for wname, widx in windows.items():
                m = metrics(pnl.loc[widx], pos.loc[widx])
                rows.append({"variant": name, "cost": clabel, "window": wname, **m})
    res = pd.DataFrame(rows)
    Path(a.out_csv).parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(a.out_csv, index=False)
    # 判定 (2025-26, 10bp): H1本体 vs tsmom14
    def get(v, c, w, k):
        return float(res[(res.variant == v) & (res.cost == c) & (res.window == w)][k].iloc[0])
    verdict = {
        "sharpe_tsmom14_2025_26": get("tsmom14", "10bp", "2025_26", "sharpe"),
        "sharpe_h1_2025_26": get("ens_vol_crash", "10bp", "2025_26", "sharpe"),
        "sharpe_h1_2025_26_20bp": get("ens_vol_crash", "20bp", "2025_26", "sharpe"),
        "sharpe_tsmom14_2025_26_20bp": get("tsmom14", "20bp", "2025_26", "sharpe"),
        "maxdd_tsmom14_2025_26": get("tsmom14", "10bp", "2025_26", "max_dd"),
        "maxdd_h1_2025_26": get("ens_vol_crash", "10bp", "2025_26", "max_dd"),
    }
    verdict["sharpe_gain"] = verdict["sharpe_h1_2025_26"] - verdict["sharpe_tsmom14_2025_26"]
    verdict["dd_reduction"] = 1 - abs(verdict["maxdd_h1_2025_26"]) / abs(verdict["maxdd_tsmom14_2025_26"])
    verdict["success"] = bool(verdict["sharpe_gain"] >= 0.15 and verdict["dd_reduction"] >= 0.20
                              and verdict["sharpe_h1_2025_26_20bp"] > verdict["sharpe_tsmom14_2025_26_20bp"])
    # 脆弱性: ルックバックを1つずつ抜いた ens_vol_crash の 2025-26 Sharpe
    frag = {}
    for L in LOOKBACKS:
        lbs = [x for x in LOOKBACKS if x != L]
        pos = ensemble_pos(close, lbs) * vs * cf
        pnl = run_strategy(close, pos, 0.0010)
        frag[f"drop_{L}"] = float(metrics(pnl.loc[windows["2025_26"]], pos.loc[windows["2025_26"]])["sharpe"])
    verdict["fragility_2025_26_sharpe"] = frag
    Path(a.out_result).write_text(json.dumps({"verdict": verdict, "table": res.to_dict("records")}, indent=2))
    print(res[res.cost == "10bp"].pivot(index="variant", columns="window", values="sharpe").round(3).to_string())
    print(json.dumps(verdict, indent=2))


if __name__ == "__main__":
    main()
