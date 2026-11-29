"""戦略計算層 (Streamlit非依存)。docs/MODEL_SPEC.md v1.0 の実装。

TSMOM14ロング/フラット + HARボラ予測 + ボラ・ターゲットを、
価格データから決定論的に再計算する。研究コード (src/) を再利用し、
検証済みの計算経路と一致させる。

データは Binance Vision 公開アーカイブから取得する (地域制限なし)。
キャッシュは不変ファイルの再利用のみで、永続化は「再計算」で担保する
(Streamlit Cloud の揮発性ファイルシステムでも開くたびに全履歴を再構成できる)。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

LOOKBACK = 14
REBALANCE_DAYS = 7
COST = 0.0015
TARGET_VOL_DAILY = 0.025
W_CAP = 2.0
SINCE = "2020-01-01"


def load_hourly(cache_dir: str) -> pd.DataFrame:
    from src.data.fetch_ohlcv import fetch
    return fetch("ETH/USDT", "1h", SINCE, source="auto",
                 cache_dir=cache_dir, use_cache=True)


def daily_close(hourly: pd.DataFrame) -> pd.Series:
    d = hourly[["timestamp", "close"]].copy()
    d["timestamp"] = pd.to_datetime(d["timestamp"])
    return d.set_index("timestamp")["close"].resample("1D").last().dropna()


def tsmom_positions(close: pd.Series) -> pd.Series:
    """仕様書3章: 判定日は毎週月曜 (UTC) の終値。翌日から次回判定まで保持。

    研究時のグリッドは「系列開始から7日毎」で開始日に依存したため、
    運用定義として曜日アンカーに固定した (位相感応度は仕様書6章に明記)。
    """
    signal = np.log(close / close.shift(LOOKBACK))
    is_monday = pd.Index(close.index).weekday == 0
    pos = pd.Series(0.0, index=close.index)
    cur = 0.0
    for i in range(len(close)):
        if is_monday[i] and not np.isnan(signal.iloc[i]):
            cur = 1.0 if signal.iloc[i] > 0 else 0.0
        pos.iloc[i] = cur
    return pos.shift(1).fillna(0.0)


def pnl_from_positions(close: pd.Series, pos: pd.Series) -> pd.Series:
    """単純リターンで損益を計算する (経済的に正しい会計)。

    研究コード exp5 は対数リターンを (1+pnl) で複利化しており、累積リターンと
    Buy&Hold 比較が歪む (B&H +1,053% が +1.4% と表示される等)。アプリでは
    単純リターンに統一する。Sharpe は両方式でほぼ一致する。
    """
    sret = (close / close.shift(1) - 1.0).fillna(0.0)
    return pos * sret - pos.diff().abs().fillna(0.0) * COST


def tsmom_pnl(close: pd.Series) -> tuple[pd.Series, pd.Series]:
    pos = tsmom_positions(close)
    return pnl_from_positions(close, pos), pos


def daily_rv_frame(hourly: pd.DataFrame) -> pd.DataFrame:
    from src.models.exp2_volatility import daily_frame
    h = hourly.copy()
    h["log_return_1h"] = np.log(h["close"] / h["close"].shift(1))
    return daily_frame(h)


def har_forecasts(daily: pd.DataFrame) -> pd.DataFrame:
    from src.models.exp2_volatility import walk_forward
    return walk_forward(daily)


def har_next_day(daily: pd.DataFrame) -> float:
    """全データでHARを学習し、翌日の分散を予測する (運用時の最新予測)。"""
    from src.models.exp2_volatility import har_features
    feats = har_features(daily["rv_var"])
    X, y = feats.values, daily["rv_var"].values
    idx = np.arange(22, len(daily) - 1)
    A = np.c_[np.ones(len(idx)), X[idx]]
    coef, *_ = np.linalg.lstsq(A, y[idx + 1], rcond=None)
    pred = float(np.r_[1.0, X[-1]] @ coef)
    floor = float(np.percentile(y, 1))
    return max(pred, floor, 1e-10)


def strat_metrics(pnl: pd.Series) -> dict:
    eq = (1 + pnl).cumprod()
    return {"total_return": float(eq.iloc[-1] - 1),
            "sharpe": float(pnl.mean() / pnl.std() * np.sqrt(365)) if pnl.std() > 0 else 0.0,
            "max_dd": float((eq / eq.cummax() - 1).min())}


def current_state(close: pd.Series, daily: pd.DataFrame) -> dict:
    """最新の判定と目標ポジション (仕様書 3〜4章)。判定日は月曜アンカー。"""
    signal = np.log(close / close.shift(LOOKBACK))
    mondays = [i for i in range(len(close))
               if close.index[i].weekday() == 0 and not np.isnan(signal.iloc[i])]
    last_decision_idx = mondays[-1]
    s = float(signal.iloc[last_decision_idx])
    direction = 1.0 if s > 0 else 0.0
    pred_var = har_next_day(daily)
    pred_vol = float(np.sqrt(pred_var))
    w = float(np.clip(TARGET_VOL_DAILY / pred_vol, 0.0, W_CAP)) if pred_vol > 0 else 0.0
    decision_date = close.index[last_decision_idx]
    return {
        "last_date": close.index[-1],
        "last_close": float(close.iloc[-1]),
        "decision_date": decision_date,
        "signal_14d_logret": s,
        "direction": direction,
        "pred_vol_daily": pred_vol,
        "pred_vol_annual": pred_vol * np.sqrt(365),
        "weight": w,
        "target_position": direction * w,
        "next_decision_date": decision_date + pd.Timedelta(days=7),
    }


def overlay_pnl(close: pd.Series, pos_dir: pd.Series, fc: pd.DataFrame) -> pd.Series:
    """ボラ・ターゲット重ね掛けの運用再構成 (参考表示)。

    fc の各行は「その日付に対する前日時点の予測」なので、そのまま日次で対応付ける。
    予測が無い初期期間は w=1 とする。研究での検証値 (Exp.2) とは測定基盤が
    異なるため、アプリ上は参考表示と明記する。
    """
    ret = (close / close.shift(1) - 1.0).fillna(0.0)
    w = pd.Series(1.0, index=close.index)
    f = fc.dropna(subset=["pred_har"]).copy()
    f["date"] = pd.to_datetime(f["date"]).dt.tz_localize(None)
    close_idx = close.index.tz_localize(None) if close.index.tz is not None else close.index
    fw = pd.Series(np.clip(TARGET_VOL_DAILY / np.sqrt(f["pred_har"].values), 0.0, W_CAP),
                   index=f["date"])
    fw = fw[~fw.index.duplicated(keep="last")]
    w.loc[close_idx.isin(fw.index)] = fw.reindex(close_idx[close_idx.isin(fw.index)]).values
    pos = pos_dir * w
    pnl = pos * ret - pos.diff().abs().fillna(0.0) * COST
    return pnl


def qlike_table(fc: pd.DataFrame) -> pd.DataFrame:
    from src.models.exp2_volatility import qlike
    rows = []
    for col, name in [("pred_har", "HAR"), ("pred_naive", "Naive"), ("pred_ewma", "EWMA")]:
        if col in fc.columns:
            rows.append({"model": name,
                         "qlike_all": float(np.mean(qlike(fc["actual_var"].values, fc[col].values)))})
    out = pd.DataFrame(rows)
    tail = fc.tail(180)
    if len(tail) >= 60:
        for col, name in [("pred_har", "HAR"), ("pred_naive", "Naive")]:
            m = out["model"] == name
            out.loc[m, "qlike_last180d"] = float(np.mean(qlike(tail["actual_var"].values, tail[col].values)))
    return out
