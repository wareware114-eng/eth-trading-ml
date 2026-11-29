# Google Colab で実行し、ログを Muse に見せる方法

> **【研究の再実行用】** この手順は研究パイプラインを Colab で再実行するためのものです。
> 現在のシグナル確認には `app/` の Streamlit ダッシュボードを使ってください。

おすすめは **二重保存** です。片方だけでも Muse は読めます。

## A. Google Drive に保存する (一番簡単・推奨)

1. Colab で `notebooks/02_colab_run.ipynb` を開く
2. そのまま上から実行するだけで、Drive がマウントされ、以下に保存されます:

```text
MyDrive/eth_trading_ml_runs/<YYYYMMDD_HHMMSS>/
  run.log                      # 全コマンドの stdout/stderr
  summary.json                 # Walk-Forward結果の要約
  walk_forward_results.csv
  oof_predictions.parquet
```

3. Muse は Google Drive 接続済みなので、チャットで
   「Colabの最新runを見て」と言えば Drive を検索してこのフォルダを読みます。

注意: Drive のファイルが Muse から見えるのは、あなたのアカウントで
Drive 接続が有効な範囲です。フォルダ名・RUN_ID を伝えると確実です。

## B. GitHub に結果を戻す (履歴として残したい場合)

Private リポジトリを Colab から clone / push するには PAT が必要です。

1. GitHub > Settings > Developer settings > Personal access tokens で
   `eth-trading-ml` への Contents: Read and write 権限のトークンを発行
2. Colab 左の鍵アイコン (Secrets) に名前 `GITHUB_TOKEN` で登録し、
   このノートブックへのアクセスを ON
3. ノートブックのセル2とセル6が自動で token を使います
4. 結果は `experiments/colab_runs/<RUN_ID>/summary.json` に commit されます。
   Muse は GitHub 接続でそれを読めます。

トークンはチャットに貼らないでください。Colab Secrets にだけ入れてください。

## どちらを選ぶ?

- 普段の実験: **A (Drive)** — セットアップ不要、ログ全文が残る
- 残したい節目の結果: **A + B** — GitHub に要約が履歴として残る
- MLflow を使う場合: tracking_uri を Drive 上の
  `MyDrive/eth_trading_ml_runs/mlruns` に向けると実験履歴も Drive に残ります
  (MVP の train_baseline は現状 CSV + OOF を出すので、まず A で十分です)
