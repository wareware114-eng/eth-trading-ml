"""ETH 日次モメンタム + HARボラ・ターゲット ダッシュボード.

docs/MODEL_SPEC.md v1.0 の運用モニタ。戦略は価格データから決定論的に
再計算されるため、常時稼働やログ保存なしに「現在の状態」と
「ペーパー損益」「ボラ予測の事後評価」を開くたびに再構成する。

実行 (リポジトリ直下から): streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import strategy  # noqa: E402

st.set_page_config(page_title="ETH TSMOM14 + HAR", layout="wide")
CACHE_DIR = str(Path(__file__).resolve().parent.parent / "data" / "cache" / "binance_vision")


@st.cache_data(ttl=3600, show_spinner="Binance Visionから価格データを取得・計算中 (初回は数分かかります)")
def load_all():
    hourly = strategy.load_hourly(CACHE_DIR)
    close = strategy.daily_close(hourly)
    pnl, pos = strategy.tsmom_pnl(close)
    daily = strategy.daily_rv_frame(hourly)
    fc = strategy.har_forecasts(daily)
    state = strategy.current_state(close, daily)
    overlay = strategy.overlay_pnl(close, pos, fc)
    bh_ret = (close / close.shift(1) - 1.0).fillna(0.0)
    curves = pd.DataFrame({
        "TSMOM14 (方向のみ)": (1 + pnl).cumprod(),
        "TSMOM14 + ボラ・ターゲット (参考)": (1 + overlay).cumprod(),
        "Buy & Hold": (1 + bh_ret).cumprod(),
    })
    metrics = pd.DataFrame({
        "TSMOM14 (方向のみ)": strategy.strat_metrics(pnl),
        "TSMOM14 + ボラ・ターゲット (参考)": strategy.strat_metrics(overlay),
        "Buy & Hold": strategy.strat_metrics(bh_ret),
    }).T
    return {"close": close, "pos": pos, "fc": fc, "state": state,
            "curves": curves, "metrics": metrics,
            "data_range": (close.index[0], close.index[-1])}


try:
    D = load_all()
except Exception as e:
    st.error(f"データ取得に失敗しました: {e}")
    st.stop()

S = D["state"]
st.title("ETH 日次モメンタム + HARボラ・ターゲット")
st.caption(f"仕様: docs/MODEL_SPEC.md v1.0 | データ: Binance Vision ETHUSDT 現物 "
           f"({D['data_range'][0].date()} 〜 {D['data_range'][1].date()}) | "
           "本画面は研究・ペーパー確認用で、投資助言ではありません")

st.subheader("現在の状態")
c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("最新終値 (USD)", f"{S['last_close']:,.0f}")
c2.metric("最新判定日", str(S["decision_date"].date()))
c3.metric("14日対数リターン", f"{S['signal_14d_logret'] * 100:+.2f}%")
c4.metric("方向", "LONG" if S["direction"] > 0 else "FLAT (キャッシュ)")
c5.metric("予測ボラ (年率)", f"{S['pred_vol_annual'] * 100:.0f}%")
c6.metric("目標ポジション", f"{S['target_position']:.2f}",
          help="方向 (0/1) × ボラ調整の重み w = clip(0.025 / 予測日次ボラ, 0, 2)")
if S["next_decision_date"] is not None:
    st.caption(f"次回判定日 (予定): {S['next_decision_date'].date()}")

st.subheader("ペーパー損益 (コスト片道15bp控除後、開始=1)")
st.line_chart(D["curves"])
mt = D["metrics"].copy()
mt["total_return"] = (mt["total_return"] * 100).map(lambda v: f"{v:+.0f}%")
mt["sharpe"] = mt["sharpe"].map(lambda v: f"{v:.2f}")
mt["max_dd"] = (mt["max_dd"] * 100).map(lambda v: f"{v:.0f}%")
st.dataframe(mt.rename(columns={"total_return": "累積リターン", "sharpe": "Sharpe",
                                "max_dd": "最大ドローダウン"}), width="stretch")
st.caption("ボラ・ターゲット版は運用形での再構成による参考表示です (研究での検証値は仕様書6.4節)。"
           "ボラ・ターゲットはSharpeの改善ではなくドローダウン制御のための部品です。")

st.subheader("ボラ予測の事後評価 (HAR Walk-Forward)")
fc = D["fc"]
qt = strategy.qlike_table(fc)
st.dataframe(qt, width="stretch")
vol_chart = pd.DataFrame({
    "実現ボラ (日次%)": np.sqrt(fc["actual_var"].values) * 100,
    "HAR予測 (日次%)": np.sqrt(fc["pred_har"].values) * 100,
}, index=pd.to_datetime(fc["date"]))
st.line_chart(vol_chart)
st.caption("QLIKEは小さいほど良好。監視基準 (仕様書10章): 直近180日のQLIKEで "
           "HARがNaiveを上回る (悪化する) 状態が続く場合はサイジング停止を検討する。")

with st.expander("パラメータ (仕様書 第5章)"):
    st.table(pd.DataFrame({
        "パラメータ": ["モメンタム・ルックバック", "リバランス間隔", "取引コスト想定",
                      "HAR特徴量窓", "HAR再学習", "目標ボラ σ*", "サイズ上限"],
        "値": ["14日", "7日", "片道15bp", "1 / 5 / 22日", "30日毎・拡張窓",
               "日次 0.025 (年率 約48%)", "2.0"],
    }))
    st.write("含まれないもの: 方向予測ML、先行指標フィルタ、執行タイミング最適化など、"
             "検証で棄却された要素は全て除外されています (仕様書 第8章)。")
