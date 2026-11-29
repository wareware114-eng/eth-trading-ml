# ETH Trading ML — MVP

ETH専用MLモデルのMVP。設計書 `ETH__ML.pdf` の 10章・11章に準拠。
いきなりMoEには行かず、LightGBMベースラインで基準性能を確立する。

## MVP仕様 (11章)
- 対象: ETH/USD 現物 1時間足, 2020年以降 (設定で変更可)
- 特徴量: OHLCV, 1hリターン/ボラ, MA/EMA, RSI, ATR, MACD, Bollinger, 出来高変化, BTCリターン
- ターゲット: 1h先対数リターン (回帰), 上昇確率 (分類), 1h実現ボラ (副次), 4h先リターン (副次)
- モデル: LightGBM 主軸, XGBoostは任意比較
- 評価: Walk-Forward + Embargo, MAE/RMSE, Accuracy/Brier, 取引シミュ (Net PnL/Sharpe/MaxDD)
- 実験管理: MLflow (未導入時はCSVログにフォールバック)
- 保存: Parquet + Zstd, `available_at` で未来情報リーク防止

## セットアップ
```bash
cd eth_trading_ml
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## 使い方
```bash
# 1) データ取得 (Binance公開API, 鍵不要 / CCXT経由)
python -m src.data.fetch_ohlcv --symbol ETH/USDT --timeframe 1h --since 2020-01-01

# BTCも特徴量用に取得
python -m src.data.fetch_ohlcv --symbol BTC/USDT --timeframe 1h --since 2020-01-01

# 2) 特徴量 + ラベル生成
python -m src.features.build_features

# 3) ベースライン学習 (Walk-Forward)
python -m src.models.train_baseline

# 4) 推論 (JSON契約で出力)
python -m src.inference.predict --latest
```

出力JSON契約 (LLM連携用):
```json
{"timestamp":"2026-01-01T00:00:00Z","asset":"ETH","horizon":"1h","pred_return":0.005,"up_prob":0.65,"volatility":0.01,"model_version":"mvp-lgbm-v1"}
```

## ロードマップ
- Phase 0: 環境・データ基盤 ← この雛形
- Phase 1: 特徴量・ラベル (実装済みの最小版)
- Phase 2: 単体モデル LightGBM/XGBoost, Walk-Forward
- Phase 3: Expert拡張 (Trend/Volatility/Derivatives/On-chain/DeFi-L2/Cross-Asset/News)
- Phase 4: MoE (OOF予測 + Gate)
- Phase 5: 検証・ストレステスト
- Phase 6: ペーパートレード・運用

## 注意
- 特徴量は必ず `available_at <= 予測時点` のものだけ使う
- ラベル期間と重なる検証データは Embargo で除外する
- これは研究用コードで、投資助言・実売買の保証ではない
