# データの置き場所（コンペ別）

12-06 の user 指示（「各コンペごとにフォルダ作成して、そこにデータ保管していい」）で整理しました。
🔴 配布データは repo の外にだけ置きます（この repo は公開。gitignore のフォルダにも置かない）。

## 手元（cloud のコンテナ）

`~/drivendata-env/<コンペ>/` の下に、次のフォルダを置きます。

| フォルダ | 中身 |
|---|---|
| `data/<添付名>/` | data-cache から取ったもの（`bash tools/cloud_setup.sh <添付名>` が振り分ける） |
| `dl/` | 取ってきたままの添付（分割・sha256） |
| `audio/` | 展開した音声（Wild Features） |
| `feat/` | 作った特徴 |
| `work/` | 解析の途中のファイル・ログ |

コンペのフォルダは次の 4 つです。

| フォルダ | コンペ |
|---|---|
| `wild-features/` | Where the Wild Features Are |
| `whats-up-docs/` | What's Up Docs（終了・記録のみ） |
| `pasketti/` | On Top of Pasketti（締切済み・仕組みの流用だけ） |
| `common/` | コンペをまたぐもの（`pages`） |

- Actions では `DD_ENV` を渡すので、今までどおり `$DD_ENV/data/<添付名>/` に平らに置きます。runner はジョブごとに別なので混ざりません。
- v4・v5 は、`kout-forced-v1-s*` がデータのフォルダ（`data/wild-features/`）と同じ階層にある前提です。コンペ別にしても、この並びは変わりません。

## data-cache の添付名とコンペ

添付名からコンペを決めるのは `tools/dd_comp.sh` です。

- **新しい添付**：名前の頭に `wf-`（Wild Features）か `wud-` を付けます。`kin-`／`kout-` の後ろに付けても構いません。
  - 例：`audio-cpu` の `out_name` を `wf-forced-v2` にすると `kout-wf-forced-v2-s*` になります。
- **古い添付**：下書きリリースの編集は cloud から 403 で返されるので、名前は付け替えず、次の表で対応させます。

| 添付名 | コンペ |
|---|---|
| `wild-features`、`kout-forced-v1-s*`、`kout-forced-sent-v1-s*`、`kout-emb-v1-s*` | wild-features |
| `whats-up-docs`、`join-`／`submit-whats-up-docs`、`kin-llm-*`、`kin-tf-cpu-v1`、`kout-llm-*`、`kout-lora-v1`、`kout-tf-cpu-v1`、`v9-oof.pkl` | whats-up-docs |
| `phonetic`、`submit-literacy-speech-modeling` | pasketti |
| `pages`、その他 | common |
