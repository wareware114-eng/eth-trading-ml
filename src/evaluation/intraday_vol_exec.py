"""日内検証: ボラ予測と執行タイミング (方向予測は対象外).

ユーザーの問い「変化に対応するため日内足のモデルが欲しい」に対し、
方向予測ではなく日内情報が実際に効きそうな2用途を検証する。

Exp-I1a 翌日ボラ予測への日内構造の追加:
  日次RVを1hリターンから分解した特徴量 (符号付きセミバリアンス RS+/RS-,
  ジャンプ成分, 終盤6hのRVシェア, 最大1hシェア, 日内スキュー) を
  HARに追加し、QLIKEでDM有意に勝てるか。WF/フロアはExp.2と同一。
  採用条件: DM vs HAR < -1.96。

Exp-I1b 翌6時間RVの予測可能性:
  執行タイミング判断の前提として、日内ボラ自体が予測可能かを確認する。
  持続性 (過去24h RV/4) vs 時間足HAR (log-log, 6h/24h/7d集計)。
  評価はQLIKE + DM。

Exp-I2 TSMOM14リバランスの執行タイミング:
  ポジション変更イベント毎に、判定価格 (前日終値) に対する
  インプリメンテーション・ショートフォールを候補執行価格で比較する:
  判定終値 (基準, 0) / 当日始値 / 当日VWAP / 08:00価格 / 16:00価格。
  手数料15bpは全候補共通なので差は出ない。価格ドリフト込みの正直な比較。
  採用条件: 平均改善 >= 3bp かつ 後半 (2024-26) でも改善 > 0
  かつ 改善の90%CIが0を含まない。

使い方: python -m src.evaluation.intraday_vol_exec --oof <oof_predictions.parquet>
出力: experiments/intraday_result.json
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd

from src.models.exp2_volatility import qlike, dm_test


def hourly_frame(oof_path: str) -> pd.DataFrame:
    df = pd.read_parquet(oof_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(None)
    return df.sort_values("timestamp").reset_index(drop=True)


def daily_intra(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["date"] = d["timestamp"].dt.floor("D")
    d["hour"] = d["timestamp"].dt.hour
    rows = []
    for date, g in d.groupby("date"):
        r = g["log_return_1h"].dropna().values
        if len(r) < 20:
            continue
        rv = float(np.sum(r ** 2))
        rs_p = float(np.sum(r[r > 0] ** 2))
        rs_m = float(np.sum(r[r < 0] ** 2))
        sd_h = np.std(r) if np.std(r) > 0 else np.inf
        jump = float(np.sum(r[np.abs(r) > 3 * sd_h] ** 2))
        last6 = float(np.sum(g.sort_values("timestamp")["log_return_1h"].dropna().values[-6:] ** 2))
        rows.append({"date": date, "rv_var": rv, "ret": float(np.sum(r)),
                     "rs_plus": rs_p, "rs_minus": rs_m, "jump_var": jump,
                     "last6_share": last6 / rv if rv > 0 else 0.0,
                     "maxhour_share": float(np.max(r ** 2)) / rv if rv > 0 else 0.0,
                     "intra_skew": float(pd.Series(r).skew()) if len(r) > 3 else 0.0})
    return pd.DataFrame(rows)


HAR_COLS = ["rv_d", "rv_w", "rv_m"]
RS_COLS = HAR_COLS + ["rs_plus", "rs_minus"]
INTRA_COLS = RS_COLS + ["jump_var", "last6_share", "maxhour_share", "intra_skew"]


def exp_i1a(daily: pd.DataFrame, min_train: int = 365) -> tuple[dict, pd.DataFrame]:
    rv = daily["rv_var"]
    feats = pd.DataFrame({
        "rv_d": rv, "rv_w": rv.rolling(5).mean(), "rv_m": rv.rolling(22).mean(),
        "rs_plus": daily["rs_plus"], "rs_minus": daily["rs_minus"],
        "jump_var": daily["jump_var"], "last6_share": daily["last6_share"],
        "maxhour_share": daily["maxhour_share"], "intra_skew": daily["intra_skew"],
    })
    y = rv.values
    fitted = {}
    rows = []
    import lightgbm as lgb
    for t in range(min_train, len(daily) - 1):
        if (t - min_train) % 30 == 0 or not fitted:
            idx = np.arange(22, t - 1)
            fitted = {}
            for name, cols in [("har", HAR_COLS), ("har_rs", RS_COLS), ("har_intra", INTRA_COLS)]:
                A = np.c_[np.ones(len(idx)), feats[cols].values[idx]]
                coef, *_ = np.linalg.lstsq(A, y[idx + 1], rcond=None)
                fitted[name] = (coef, cols)
            m = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=15, verbose=-1)
            m.fit(feats[INTRA_COLS].values[idx], np.log(y[idx + 1]))
            fitted["lgbm_intra"] = m
        pred = {}
        for name in ["har", "har_rs", "har_intra"]:
            coef, cols = fitted[name]
            pred[name] = float(np.r_[1.0, feats[cols].values[t]] @ coef)
        pred["lgbm_intra"] = float(np.exp(fitted["lgbm_intra"].predict(feats[INTRA_COLS].values[t].reshape(1, -1))[0]))
        floor = float(np.percentile(y[:t], 1)) if t > 100 else 1e-10
        row = {"date": daily["date"].iloc[t + 1], "actual_var": y[t + 1]}
        for k, v in pred.items():
            row[f"pred_{k}"] = max(float(v), floor, 1e-10)
        rows.append(row)
    fc = pd.DataFrame(rows)
    har_loss = qlike(fc["actual_var"].values, fc["pred_har"].values)
    scores = {}
    for col in [c for c in fc.columns if c.startswith("pred_")]:
        name = col.replace("pred_", "")
        loss = qlike(fc["actual_var"].values, fc[col].values)
        scores[name] = {"qlike": float(np.mean(loss)),
                        "dm_vs_har": float(dm_test(loss, har_loss)) if name != "har" else 0.0}
    return scores, fc


def exp_i1b(df: pd.DataFrame) -> dict:
    r = df["log_return_1h"].fillna(0.0).values
    r2 = r ** 2
    H = 6
    def roll_sum(x, w):
        return pd.Series(x).rolling(w).sum().values
    rv6, rv24, rv168 = roll_sum(r2, 6), roll_sum(r2, 24), roll_sum(r2, 168)
    # 目的変数: 時刻tの直後6時間 (t+1..t+6) のRV。累積和で計算
    cs = np.r_[0.0, np.cumsum(r2)]
    fwd_aligned = np.full(len(r2), np.nan)
    fwd_aligned[:len(r2) - H] = cs[1 + H: len(r2) + 1] - cs[1: len(r2) - H + 1]
    X = np.c_[np.log(np.clip(rv6, 1e-12, None)), np.log(np.clip(rv24, 1e-12, None)),
              np.log(np.clip(rv168, 1e-12, None))]
    y = fwd_aligned
    persist = rv24 / 4.0
    start = 24 * 180
    rows = []
    coef = None
    idx_all = np.arange(168, len(r2) - H)
    for t in idx_all:
        if t < start:
            continue
        if (t - start) % (24 * 30) == 0 or coef is None:
            tr = idx_all[idx_all < t - H]
            ok = ~np.isnan(y[tr])
            A = np.c_[np.ones(ok.sum()), X[tr][ok]]
            coef, *_ = np.linalg.lstsq(A, np.log(np.clip(y[tr][ok], 1e-12, None)), rcond=None)
        if np.isnan(y[t]):
            continue
        pred_har = float(np.exp(np.r_[1.0, X[t]] @ coef))
        rows.append({"actual": y[t], "persist": persist[t], "har_h": pred_har})
    fc = pd.DataFrame(rows)
    lp = qlike(fc["actual"].values, np.clip(fc["persist"].values, 1e-12, None))
    lh = qlike(fc["actual"].values, np.clip(fc["har_h"].values, 1e-12, None))
    return {"n": len(fc), "qlike_persist": float(np.mean(lp)), "qlike_har_hourly": float(np.mean(lh)),
            "dm_har_vs_persist": float(dm_test(lh, lp))}


def exp_i2(df: pd.DataFrame) -> dict:
    from src.evaluation.exp5_momentum import tsmom
    panel = pd.read_parquet("data/processed/panel_daily.parquet")
    close = panel["ETHUSDT"].copy()
    close.index = pd.to_datetime(close.index).tz_localize(None)
    _, pos = tsmom(close, 14, False)
    d = df.copy()
    d["date"] = d["timestamp"].dt.floor("D")
    by_day = {}
    for date, g in d.groupby("date"):
        if len(g) < 20:
            continue
        g = g.sort_values("timestamp")
        vwap = float(np.sum(g["close"].values * g["volume"].values) / np.sum(g["volume"].values))
        by_day[date] = {"open": float(g["open"].iloc[0]), "vwap": vwap,
                        "h08": float(g[g["timestamp"].dt.hour == 7]["close"].iloc[0]) if (g["timestamp"].dt.hour == 7).any() else np.nan,
                        "h16": float(g[g["timestamp"].dt.hour == 15]["close"].iloc[0]) if (g["timestamp"].dt.hour == 15).any() else np.nan}
    events = []
    dates = close.index
    for i in range(1, len(dates)):
        delta = pos.iloc[i] - pos.iloc[i - 1]
        if delta == 0:
            continue
        day = dates[i]
        prev_close = float(close.iloc[i - 1])
        if day not in by_day:
            continue
        fills = by_day[day]
        rec = {"date": day, "side": "buy" if delta > 0 else "sell"}
        for name, px in fills.items():
            if np.isnan(px):
                rec[name] = np.nan
            else:
                s = np.log(px / prev_close) * 1e4
                rec[name] = float(s if delta > 0 else -s)
        events.append(rec)
    ev = pd.DataFrame(events)
    out = {"n_events": len(ev), "n_buy": int((ev.side == "buy").sum()), "n_sell": int((ev.side == "sell").sum())}
    for name in ["open", "vwap", "h08", "h16"]:
        s = ev[name].dropna()
        imp = -s  # 改善 = ショートフォールの符号反転
        half = ev[ev.date >= pd.Timestamp("2024-01-01")][name].dropna()
        ci90 = 1.645 * imp.std() / np.sqrt(len(imp)) if len(imp) > 2 else np.nan
        out[name] = {"mean_shortfall_bp": float(s.mean()),
                     "mean_improvement_bp": float(imp.mean()),
                     "improvement_ci90_halfwidth": float(ci90),
                     "improvement_second_half_bp": float(-half.mean()) if len(half) else None,
                     "n": len(s)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof", required=True)
    ap.add_argument("--out", default="experiments/intraday_result.json")
    a = ap.parse_args()
    df = hourly_frame(a.oof)
    print(f"hourly rows: {len(df)}  {df.timestamp.min()}..{df.timestamp.max()}")
    daily = daily_intra(df)
    print(f"daily rows: {len(daily)}")
    s1a, _ = exp_i1a(daily)
    for k, v in s1a.items():
        print(f"I1a {k:12s} QLIKE {v['qlike']:.3f} DM vs HAR {v['dm_vs_har']:+.2f}")
    s1b = exp_i1b(df)
    print(f"I1b next-6h RV: persist QLIKE {s1b['qlike_persist']:.3f} / HAR-hourly {s1b['qlike_har_hourly']:.3f} / DM {s1b['dm_har_vs_persist']:+.2f} (n={s1b['n']})")
    s2 = exp_i2(df)
    print(f"I2 events: {s2['n_events']} (buy {s2['n_buy']} / sell {s2['n_sell']})")
    for name in ["open", "vwap", "h08", "h16"]:
        v = s2[name]
        print(f"I2 {name:5s} shortfall {v['mean_shortfall_bp']:+.1f}bp  improvement {v['mean_improvement_bp']:+.1f}±{v['improvement_ci90_halfwidth']:.1f}bp  2nd half {v['improvement_second_half_bp']:+.1f}bp")
    result = {"exp_i1a": s1a, "exp_i1b": s1b, "exp_i2": s2}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(result, indent=2, default=str))
    print("saved", a.out)


if __name__ == "__main__":
    main()
