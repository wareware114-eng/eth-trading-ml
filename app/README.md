# Streamlit ダッシュボード (MODEL_SPEC v1.1)

ETH 日次モメンタム (TSMOM14) + HARボラ・ターゲットのモニタ画面。
現在のシグナル、ペーパー損益、ボラ予測の事後評価 (QLIKE) を表示する。

## 設計

- 戦略は価格データから決定論的に再計算されるため、常時稼働・cron・
  ログ保存は不要。開くたびに全履歴を再構成する (再計算による永続化)
- データは Binance Vision 公開アーカイブから取得 (地域制限なし)。
  不変ファイルは `data/cache/binance_vision/` にキャッシュされる
- 計算層は `app/strategy.py` (Streamlit非依存)、画面は `app/streamlit_app.py`
- 損益は単純リターン会計 (研究コード exp5 の対数リターン複利化の歪みを
  避けるため。詳細は docs/MODEL_SPEC.md 6.3節)
- 判定日は毎週月曜 (UTC) 終値に固定 (同 3.1節)

## ローカル実行

リポジトリ直下で:

```bash
pip install -r app/requirements.txt
streamlit run app/streamlit_app.py
```

初回は全履歴 (2020〜) のダウンロードと Walk-Forward 計算で数分かかる。
2回目以降はキャッシュと Streamlit のデータキャッシュ (TTL 1時間) で高速。

## Streamlit Community Cloud へのデプロイ

1. https://share.streamlit.io で GitHub リポジトリ
   `wareware114-eng/eth-trading-ml` を接続
2. Main file path に `app/streamlit_app.py` を指定してデプロイ
   (依存は `app/requirements.txt` が使われる。ルートの研究用
   requirements.txt とは分離されている)
3. Secrets は現状不要 (公開データのみ使用)

注意: Cloud のファイルシステムは揮発性のため、再デプロイ・再起動のたびに
価格キャッシュは再ダウンロードされる (初回表示まで数分)。戦略の状態は
全て再計算で復元されるので、実害は表示速度のみ。
