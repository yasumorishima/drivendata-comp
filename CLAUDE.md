# drivendata-comp — Claude Code（cloud）向けの引き継ぎ（毎セッション最初に読む）

報告は日本語・です/ます。このファイルが作業の正本。**セッションの終わりに「現在地」と「次の一手」を更新して commit する。**
運用の細部（ワークフロー一覧・踏んだ地雷）は `DRIVENDATA_MEMO.md`、手法の説明は `README.md`。

## 🔴 user について（2026-10-20 user 指示：「わたしは日本在住、日本人　覚えておいて」）

- **user は日本在住の日本人**（米国市民・米国永住者ではない）。
- コンペを選ぶ・参加登録する前に、必ず公式ルールの参加資格をこの前提で確かめる。
  - 例：米国限定（DOE の American-Made 系など。GEMS Prize は対象外だった）、米国の制裁対象地域の除外、データ提供元の国・地域の制限。
- 「参加はできるが賞金は対象外」のコンペは、参加するかを決める前に user に伝える。

## 作業は cloud セッションで完結させる

- user に手元の PC へ持っていかせない。user にしかできない操作（下の「PC からの受け渡し」など）だけを、1 つずつ具体的に頼む。
- 方針は `kaggle-competitions` / `signate-comp` の CLAUDE.md と同じ：
  - 提出は 1 本ずつ。結果を見て考察を `notes/` に書いてから次を決める。
  - お金をかけない（この repo は公開なので GitHub Actions の標準ランナーは無料。larger runner・有料 API は使わない）。
  - 公開手法の丸パクリはしない（土台にして改良するのは可。出典を notes に書く）。

## cloud から何が届くか（2026-10-19 実測）

| 相手 | 届くか | どうするか |
|---|---|---|
| www.drivendata.org | ❌（proxy で 403） | ログイン・DL・提出は GitHub Actions に回す（Secrets にログイン情報あり） |
| GitHub（この repo） | ✅ push・`gh api`・リリース添付の取得 | ❌ リリースの作成・削除（403）＝Actions に回す |
| CPU で LLM を回す | ✅（Actions 経由） | `requests/llm-cpu.json`（LLM on CPU：20 本並列、1 本最長 6 時間。他のワークフローは待たされる） |
| Kaggle の GPU で回す | ✅（Actions 経由） | `requests/kaggle-run.json`（Kaggle Run：入力 dataset 作成→kernel push→完了待ち→出力を data-cache `kout-<name>` へ） |
| DrivenData への参加登録・提出 | ❌ | `requests/join.json`（Join Competition）・`requests/submit.json`（Submit Prediction）を push |
| www.drivendata.org のページを読む | ❌ | **`requests/pages.json` を push** → `Fetch Pages` がログインして本文を取り、`bash tools/cloud_setup.sh pages` で読める |
| GitHub Actions の dispatch | ❌（403） | **`requests/dispatch.json` を push** → `Cloud Dispatch` が代わりに起動 |
| www.kaggle.com/api/v1 | ✅（認証は proxy が付ける） | `api.kaggle.com` ではなく `www.kaggle.com/api/v1` を使う |
| Google Drive | ✅（MCP） | 今のところ DrivenData 関連のファイルは無い |

## Actions を動かす（cloud から）

```jsonc
// requests/dispatch.json を書いて push（同じ中身の再 push は動かない＝memo を変える）
{"workflow": "kaggle-train.yml",
 "inputs": {"competition_dir": "pasketti-phonetic", "model_release_tag": "phonetic-model-v6", "memo": "何を確かめるか"}}
```

- 使えるワークフローは `.github/workflows/cloud-dispatch.yml` の `ALLOWED`。
- dispatch される側のファイルは **master にも存在する必要がある**（GitHub の仕様）。新しいワークフローを作ったら master に入れてから使う。
  `data-cache.yml` は push で直接動くので master 不要。
- 状態は `gh api repos/yasumorishima/drivendata-comp/actions/runs` で読める。
- **ログは GitHub MCP の `get_job_logs`（`return_content: true`）で読む**（`gh api .../logs` は保存先の Azure が 403）。

## データ（cloud のコンテナで使う）

- 置き場所：この repo の **下書きリリース `data-cache`**（push 権限のある人にしか見えない）。添付名は `<name>__<file>`。
- 取り方：`bash tools/cloud_setup.sh [name ...]` → **`~/drivendata-env/<コンペ>/data/<name>/`** に入る（分割の結合・sha256 確認つき。コンペは添付名から `tools/dd_comp.sh` が決める。置き場所の一覧は `notes/data-map.md`）。
  - 新しい添付は名前の頭に `wf-` を付ける（例 `out_name: wf-forced-v2`）。解析の途中のファイルは `~/drivendata-env/<コンペ>/work/`。
- 入れ方は 2 通り：
  1. **DrivenData から**：`requests/data-cache.json` を push（書式はファイル先頭のコメント）。Actions が Playwright で取って上げる。
  2. **user の PC から**：`bash tools/local_push.sh <name> <ファイルかフォルダ>`（下の節）。
- 🔴 **配布データは git にも公開リリースにも Artifact の外部共有にも置かない**（DrivenData の規約で再配布禁止。この repo は公開）。
  `~/drivendata-env/` の中身を repo にコピーしない。

## メモ（notes/）

- `notes/` は user と Claude の作業メモの置き場（git 管理・公開される）。PC にあったメモもここへ集める。
  - コンペごとに `notes/<コンペ>/`。実験の記録・LB・考察・次の一手を書く。
- 公開 repo なので、**ログイン情報・API キー・配布データの中身（音声・ラベルの抜き書き）は書かない。**

## PC からの受け渡し（user にお願いする操作）

PC の Claude Code に `notes/LOCAL_HANDOFF.md` の依頼文を貼ってもらう。PC 側でやること：
1. ローカルのメモ・ノートを `notes/` に集めて commit・push。
2. ローカルにだけあるデータ（DL 済みの配布物・学習済みモデル・提出 zip など）を `tools/local_push.sh` で `data-cache` に上げる。
3. 何を上げたかを `notes/LOCAL_INVENTORY.md` に書いて push。

## コンペの進め方（`notes/automation/kaggle-methodology.md` が正本・Kaggle/SIGNATE と共通）

- **戦略判断（CV 設計・指標の解釈・勝負どころ・次の一手）も Claude が自分で決める。** user に「次どうしますか」と選択肢を投げない。
- コンペを始めたら最初に：Overview と Data ページを Markdown に整理 → 公開ベースラインを読解 → 次の実験を決めるための EDA。
- 小手先の調整（ハイパラの刻み・重みの微調整）に流れない。「この改善はコンペの本質に近づいているか」を毎回問う。

## 🔴 結果は統計で解析し、パラメータはそこから決める（2026-11-03 user 指示：「これまでの結果を、解析するべき／統計解析して、パラメータを見定めるべき／定期的にそうするルールへ」）

- **毎回の比較：** 平均と勝ち負けの数だけで決めない。fold（と seed）ごとの差で対応のある検定をし、p 値と、見つけられる差の大きさを記録する。揺れより小さい差は「差なし」と書く（「揺れの内」で済ませない）。
- **定期の解析：** 週に 1 回（再開後の最初のセッションと、その後は毎週月曜）と、提出 5 本ごとに、これまでの結果をまとめて解析する。
  - 見るもの：CV と LB の関係、揺れの大きさ、出す条件の閾値、予算・混ぜ方などの連続値。
  - 結果は `notes/<コンペ>/stats-<日付>.md` に書き、決めたパラメータはコンペの CLAUDE.md に反映する。
- **道具：** What's Up Docs は `whats-up-docs/analysis/stats.py`（入力は同じ場所の `experiments.csv`・`lb.csv`）。実験や提出のたびに CSV に 1 行足す。
- 1 回目（11-03）：`notes/whats-up-docs/stats-2026-11-03.md`。

## 評価の作法（2026-11 追記）

出典：Anthropic「Building strong safety evaluations」（2026-11-13）を、このコンペ向けに読み替えた。上の「結果は統計で解析し…」の節（15 対の対応のある検定・出す条件の閾値・定期の解析）は繰り返さない。次の評価から変えることだけを書く。

- **先に書く：** 新しい部品を試す前に、`experiments.csv` に「何を確かめるか」と主な比較（どの版の上で、何を変えるか）を 1 行で書いてから回す。閾値は上の節のものを使い、外れた判断をしたら notes に理由を書く。
- **何もしない腕を同じ run で測る：** 候補と同じ fold・seed・キャッシュの状態で、変更なしの基準（今は v28）を毎回いっしょに回す。別の日・別の設定で測った基準とは比べない。
- **条件は独立に組む：** 2 つの値（例：候補の文の数と混ぜ方の重み）を同時に変えたら、どちらが効いたか分からない。変えるのは 1 つずつか、組み合わせを網羅する。
- **区間を付ける：** p 値に加えて、15 対の差の平均の 90% 区間を `stats-<日付>.md` に書く。区間が 0 をまたぐものは「差なし」。
- **掃引の最良値はそのまま主張しない：** 値を何通りも試して一番よかったものは、別の seed（使っていない 3 本）で再現してから出す。何通り試したかも書き、多いときは Holm で補正する。
- **区分ごとに出す：** fold ごとに加えて、論文の長さ（短い・中・長い）でも差を出し、変わらなかった区分も並べる。1 つの区分だけで勝っているものは出さない。
- **驚く点はまず仕掛けを疑う：** CV が +0.003 以上動いた・LB が回帰式（LB = 0.931·CV + 0.0172）から ±0.002 以上外れたときは、検定の前に「要約の語数の分布・空の要約の数・論文の数・キャッシュの取り違え」を確かめる。
- **壊れた項目は旗を立てて外す：** 本文の取り出しに失敗した論文・LLM 要旨が空か壊れた論文は、黙って点を付けず、数を記録して CV から外す（test は落とさず、基準の方式で埋める）。
- **混入を確かめる：** 本文に著者の要旨そのものが残っていないか、LLM 要旨が論文を丸暗記していないか（著者の要旨との一致が異常に高い論文が無いか）を、新しい入力を足すたびに確かめる。
- **設定を全部残す：** `N_TOP`・語数の予算・混ぜ方・使った LLM 要旨の版・seed・fold の切り方を、版ごとに notes に残す。設定が 2 つ以上違う点は比べない。
- **LB の差は散らばりを見てから読む：** LB の 1 回の散らばりは、これまでの提出の回帰の残差から見積もる。その幅より小さい LB の差では方針を変えない。
- **（11-28 追記、出典：Anthropic「Migrating the Messages API to Rust」2026-11-25。検証のやり方を読み替えた）**
  - **負けを型でまとめる：** 負けた fold・論文・生徒を 1 件ずつ見る前に、「どの区分で・何件で・損失の何割か」の型にまとめる。大きな負けは少数の外れ値の型のことが多い（例：11-28 の Wild Features では、生徒 5 人が fold の損失の 7〜8 割を占め、原因は Whisper の繰り返し）。直したら、その型が消えたかを同じ run で確かめる。
  - **物差しに合わせただけの直しを疑う：** CV が上がっても、ルール違反（テストの分布を使う・1 件ずつ推論していない）や、本番で使えない近道で上がっていないかを、出す前に読み直す。CV は「点が合ったか」しか言わない。
  - **直した内容は規則か検査にして残す：** 踏んだ地雷は CLAUDE.md の規則か、スクリプトの検査（assert・件数の確認）にする。口頭の注意で終わらせない。

## 🔴 作業メモは非公開リポジトリの issue で回す（2026-12-01 user 指示：「コンペの確認メモとかテスト結果、プライベートのレポジトリの issue に入れる／それ見て改善まわす」）

- 置き場：**`yasumorishima/drivendata-private`**（非公開。使い方は同 repo の README）。`gh api repos/yasumorishima/drivendata-private/issues` で読み書きする。
- 1 つの案 = 1 つの issue。回す前に「何を確かめるか・比べ方」を書く（`experiments.csv` の 1 行と同じ中身）→ `running` → 結果を書き `adopted` / `on-hold` / `rejected` にして決着したら閉じる。
- 次の一手を決めるときは、まず開いている issue（`idea`・`on-hold`）と閉じた issue（同じ案の重複）を見る。
- コンペの確認の差分は issue #9 にコメント。週 1 回の解析は `[stats]` の issue を立てる。
- 正本の分担：数字は `experiments.csv`・`lb.csv`、考察の長文は `notes/`、案と判断の流れは issue、今の要約は CLAUDE.md。
- 非公開でも配布データの中身（音声・ラベル・論文本文・音声 ID）・ログイン情報・鍵は置かない。

## 🔴 賞金のあるコンペだけをやる（2026-12-01 user 指示：「練習コンペはもういい　賞金のみやる」）

- 進めるのは賞金のある開催中コンペだけ（今は **Where the Wild Features Are**）。
- What's Up Docs（練習・最高 LB 0.2031、2 位）は 12-01 で終了。提出・実験・統計解析はしない。記録（`whats-up-docs/`・`notes/whats-up-docs/`）は残す。
- 賞金の無いコンペ（SNOMED CT Benchmark・練習コンペ 5 件）も扱わない。Check Competitions では賞金のある新規コンペだけを拾う（参加資格は日本在住で確かめる）。

## 🔴 締切済みのコンペは扱わない（2026-10-19 user 指示：「締切済みはどうでもいい」）

- 開催中のコンペだけを見る。締切済みのコンペの順位の記録・データの回収・続きの作業はしない。提案もしない。
- `pasketti-*/`（On Top of Pasketti、2026-04-06 締切）は過去の作業の跡。仕組み（GPU 学習・提出 zip・自動提出）を流用するときだけ参照する。
- PC のメモも、開催中のコンペと流用できる仕組みに関係するものだけ集めればよい。

## 現在地（2026-12-24）

- **12-12（休止明け）：生データの点検（非公開 #16、data_report は drivendata-private の `wild-features/data_report.md`）・週次解析（`notes/wild-features/stats-2026-12-12.md`、非公開 #18）・部品 3 件。提出なし。**
  - 点検の要点：train と test のずれは無い（AV の AUC 0.50〜0.52）。**損失の上位 5%（27 人）が損失の 42.5%、その 93% は年度末に伸びた子**（天井効果ではない）。v5 の R² は 11,025 Hz の生徒で 0.135、16,000 Hz で 0.247。
  - CV と LB：4 点で LB = 1.45·CV + 0.017（残差の sd 0.006）。v3 以降は LB − CV が 0.12 で一定。15 位まで CV で約 +0.043 足りない。
  - 捨てたもの：標本化周波数の列（#17、−0.0004・p 0.67）、項目の行に音声の値・2PL IRT（#19、Ridge の下見で +0.0014 以下）、TabPFN に答えの 178 列・TabPFN だけ（#20、+0.0030・Holm 0.43／+0.0016・Holm 0.67）。表の側の手は出し尽くした。
  - Check Competitions：10 件、**賞金のある新規 2 件**（#9）。Data to Discovery（NASA、$380,000）は賞金が米国市民・永住者のみ → 見送り。**Speaking Fast and Slow**（$10,000、01-19 締切、Mozilla Data Collective の別サイト、英語の話し声を 1.7 倍に遅くする）は日本在住でも賞金の対象。参加には user が MDC のアカウントを作る必要がある（別サイトにログイン情報を送る取得は止めた）→ **12-12 user「それは次回進行を開始するときにキメル」：次に作業を始めるとき、最初に user に参加するかを確かめる。**
  - 毎日の Routine は 12-12 に有効に戻した。
- **12-13（毎日の Routine）：Whisper small.en の強制入力（#21）は捨てた＝提出なし。** v5 の上で、deletion 2 列の置き換え −0.0026（p 0.88）、足す +0.0010（Holm 0.55、ktea3 だけの勝ち）。base.en と 0.87 相関で情報が増えない。Check Competitions は 10 件・新規なし（#9）。Speaking Fast and Slow の参加は **まだ user の判断待ち**（12-13 user「次回再開の際に決める　今日はここまで」：user が作業を再開したときに最初に確かめる。毎日の Routine では決めない）。
- **12-21 再開：user「参加する」→ Speaking Fast and Slow に参加する**（Wild Features と並行）。
  - サイト：`competitions.mozilladatacollective.com/competitions/6/speaking-fast-and-slow/`（概要・ルールはログインなしで cloud から読める。データ・提出はログインが要る）。ログインは MDC（`mozilladatacollective.com`）の SSO で、メールとパスワードでも入れる。
  - ルールの要点：日本在住で賞金の対象（米国の制裁対象地域とロシアだけ除外）。データの再配布禁止。外部データは終了までに MDC へ公開が必要。学習済みモデルは重みが公開で用途を許すライセンスのものだけ、手元で回す（外部 API に送らない）。テストは 1 件ずつ独立に推論。入賞解は MPL で公開。1 日の提出数はログイン後のページに出る。
  - 12-21 user「あとまわし」：次の操作は user の都合のよいときに（急かさない、締切 01-19）。MDC にメールとパスワードでアカウントを作る → コンペに参加登録 → この repo の Secrets に `MDC_EMAIL`・`MDC_PASSWORD` を入れる。済んだら Actions でデータを取り、非公開の data-cache に置く。
- **12-21：deletion の音素ごとの合い方（#23、音素 CTC）は捨てた＝提出なし。** v5 の上で shape（語頭・語末・読み違い）−0.0028（p 0.98、4/15）、word（語全体）−0.0028（p 0.96、6/15）。1 本ごとの採点とは Whisper より合う（0.29 対 0.19）のに、年度末の点には足しにならない。**1 語の課題（deletion・blending）の点の取り直しは打ち止め。**
- **12-21：週次解析（`notes/wild-features/stats-2026-12-21.md`、非公開 #25）。** 表の側は出し尽くした。学習曲線はまだ少し伸びる。文の復唱は音声の 55% を占めるのに −0.007 分しか効いていない。
- **12-22：子どもの音声モデル（`drivendata/pasketti-phonetic`）で測った「同じ正誤の中での言い方の良さ」（#24）は捨てた＝提出なし。** v5 の上で −0.0020（p 0.97、4/15）。安定して測れている（信頼性 0.79）のに v5 の誤差との相関は 0.03 ＝表がすでに持っている情報。**「正答への近さ」を測る路線（#5・#21・#23・#24）は打ち止め。** 理由は write-up に使える。
  - 新しい値は CV の前に `wild-features/screen.py`（手元で 10 秒）で v5 の誤差との相関を見る。落とすためだけに使う。
- **12-22：文の復唱で声に出した音の量（#26、`compare_said.py`）は捨てた。** +0.0026（Holm 0.12）、ktea3 +0.0102（14/15）・wj4 −0.0090。v5 の誤差との相関は ktea3 0.22（偶然の sd 0.063）・wj4 0.02。→ **ktea3 の生徒にだけ効かせる案（#27、`v6.py`）は保留＝提出なし。** seed 0〜2 で +0.0076（p 0.012）、3〜5 で +0.0040（p 0.088）と、先に決めた条件（両方 p<0.05）に届かず。学校で分けた R² は 0.159→0.176。効果は少数の生徒が支えている（順位相関 0.12）。何もしない腕は v5 のまま。
  - 1 本ごとの値は手元の `feat/kid/`（data-cache の `kout-kid-phone-v1-s*`）。`Audio on CPU` は `"shards": [2]` で失敗した分だけ回せる。
- **12-22：間違え方の型 17 個（#28、`error_types.py`・`compare_err.py`）は捨てた＝提出なし。** 下見で残ったのは文の復唱の「足し」だけで、#27 と 0.81 相関。v5 の上で seed 0〜2 +0.0044（p 0.069）、3〜5 +0.0004（p 0.46）、wj4 は負け。**手で作る音声の値（近さ・量・型）は打ち止め。**
- **12-22：v7 = v5 の列のまま、学習器を Ridge・TabPFN v2・TabICL v2・TabDPT の等しい平均に（#29）→ LB 0.3681（+0.0167、216 位）。** v5 比 +0.0079（seed 0〜2、p 0.007）、seed 3〜5 で +0.0080（p 0.003）、ktea3・wj4 とも上、学校で分けた R² 0.160→0.169。**何もしない腕は今後 v7**（`wild-features/v7.py`、比べる道具は `compare_v7.py`・`compare_kemb.py`）。
  - 12-22 の順位表：参加 884、1 位 0.5220、15 位 0.4381（差 0.070）。CV と LB の式（LB = 1.45·CV + 0.017）は v7 でも合った。15 位には CV で約 +0.05 要る。
- **12-22：v8 = v7 ＋ said_ktea3（#27）→ LB 0.3663（v7 より −0.0018）。** v7 の上の CV は +0.0074（p 0.002）・+0.0042（p 0.042）だったが、下見で選んだ列なので甘い。何もしない腕は v7 のまま。最高は v7 の 0.3681。
- **12-22：点の揺れを測った（log.md）。** テスト 180 人なら v7 の R² の sd は 0.043、似た版どうしの差の sd は 0.007〜0.012。最高が使われるので、同じくらい良くて中身の違う版を多く出すだけで +0.02 前後の見込み。**枠は「CV が v7 と同じくらい・間違え方の違う本物のモデル」で埋める（選ぶのは CV と相関だけ、LB は使わない）。** 1 本目は v9（TabICL v2 だけ、LB 0.3696）。
- 🔴 **12-22：運営のフォーラム（`k12-ai-infrastructure.discourse.group/c/literacy-speech-modeling`、ログインなしで読める）の回答で進め方を変えた**（要点は `notes/wild-features/log.md`）：
  - 最終順位は private の点で、**出した全部の中の最高**が使われる。1 日 3 本のほかに上限は無い → 「p<0.10 で勝った版だけ出す」をやめ、CV の平均が v7 を下回らず中身の違う版は出してよい（1 本ずつ、結果を考察してから次）。
  - **public LB の点を見て定数・重みを決めるのは違反。** 決めるのは train の CV だけ。
- **12-22 user「はい」（提出のために毎日の自動実行を 1 月 19 日まで戻してよいかへの返事）→ Routine `trig_01Rp6L6ZKtha2GgqYrrDVvtn` を有効に戻した**（毎日 00:07 UTC＝9:07 JST、指示文も今の方針に更新）。01-20 以降は止める。（12-13 の「ルーティンいらない」はこの返事で置き換え）
- **12-23（毎日の Routine）：3 本出して最高 LB 0.3760（187 位、15 位は 0.4382）。** v10 = v8:gp 0.3120、v11 = v8:icl+gp 0.3493、v12 = v5:tabpfn+dpt **0.3760**。
  - 提出 10 本の解析（`notes/wild-features/stats-2026-12-23.md`）：said_ktea3 を使わない 7 本は LB = 1.44·CV + 0.023（r 0.98）。said_ktea3 入りの 3 本（v8・v10・v11）だけが予測より 0.016〜0.074 低い。
  - 学校の分け方 5 通り（`school_split.py`）では gp ＋ said_ktea3 は train の中で成り立つ（+0.043、伸びの 4 割は 1 校）。said_ktea3 は下見で選んだ列なので甘さは残る。
  - #32（検査ごとに効き方を変えるガウス過程、`instgp.py`）は捨てた（−0.0004、p 0.82）。
- **12-24：said_ktea3 の CV の甘さを train の中で測った（#34、`nested_said.py`）。** 選び方ごと fold の中でやり直すと、icl ＋ gp での上積みは +0.0159 → +0.0048（90% [−0.007, +0.017]）。本物と言える証拠が無いので、**比較の基準は v7 だけに戻した。新しい候補は v5 の列だけで作る。** 下見で選んだ値は、今後この形（選び方ごと fold の中）で確かめてから使う。
  - 12-23 の夜にコンテナが新しくなり、手元のデータを取り直した（`cloud_setup.sh wild-features kout-forced-v1-s* kout-kid-phone-v1-s*` → `feat/{forced,kid}` に結合）。`feat/kemb`・`work/pool` などの途中結果は無い（要るときに作り直す）。
- **12-24（毎日の Routine）：3 本出して最高は 0.3760 のまま（194 位、15 位は 0.4382）。** v13 = v8:dpt 0.3684、v14 = v8:ridge+gp 0.3273、v15 = v5:tabpfn+icl 0.3711。v5 の列の版は式どおり 0.37 前後、gp と said_ktea3 の組だけが低い。
  - #35（学習の点から学校ごとの差を取り除く、`school_adj.py`）は捨てた（v7 の上で −0.0027、p 0.96、5/15）。表で説明したあとの学校の差は sd 0〜1.7 と小さい。
  - 次は queue.md の 7〜11 番（5 本、12-26 に尽きる）。そのあとは新しい部品が無ければ出さない。
- 🔴 **12-24：Wild Features のデータは GitHub に置かない（運営の 12-23 の回答）。** 提出のときは `Submit Prediction` が毎回コンペのサイトから runner に直接落とし、音声の値も `wild-features/fresh.py` でその場で作り、終われば runner ごと消える（`requests/submit.json` は `"data": "wild-features"`・`"feats": "wild-features/fresh.py"`・`base_url` 付き）。**`Data Cache`・`Audio on CPU`・Kaggle の GPU・TPU はこのコンペでは使わない**（前の 2 つは止める確認を入れた）。
  - 12-24 user「提出上書きすればいい」：運営の返事を待たず、新しい仕組みで同じ版（まず v12 = v5:tabpfn+dpt）を出し直してから続きを出す。運営に確認の文を送ったかは user から聞いていない。
  - data-cache に残っているこのコンペの分（`wild-features`・`kout-forced*`・`kout-kid*`・`kout-wf-*`・`kout-emb-v1`・`kout-phone-ctc*`）は、user の了承が出たら消す。それまで読みにも行かない。
  - 手元の CV はいまのコンテナにあるデータで続けられる。コンテナが新しくなったら手元のデータは無くなるので、`CV on CPU` を同じ「直接落とす」形に直して回す（まだ直していない）。

## 以前（12-05 まで）

- **12-05：v5 = v4 ＋ 項目ごとの正解・出された項目の Ridge 列（#15）→ LB 0.3514（+0.0111、96 位）。** v4 比 +0.0109（seed 0〜2、p 0.0018）、使っていない seed 3〜5 で +0.0094（p 0.0001、13/15）、ktea3・wj4 とも勝ち。何もしない腕は今後 v5。今までは課題ごとの採点の平均だけで、どの項目で正解したか・どの項目が出されたか（開始・中止の規則で能力に依存）を捨てていた。
  - 15 位は 0.4138（差 0.062、12-03 は 0.072）。1 位は 0.4757 に上がった。Check Competitions は 8 件・新規なし。
  - `Submit Prediction` の結果の行が LB の点の前で改行されていたのを直した。

- **12-04：音声の埋め込み（#3、Whisper エンコーダー）は捨てた＝提出なし。** 主成分 8 本が seed 0〜2 で +0.0097（p 0.003）だったが、使っていない seed 3〜5 で −0.0016（p 0.67）と再現せず、学校で分けた CV と wj4 でも下がる。クリップ単位の学習（clip3）も +0.0024（p 0.13）。比べる計算は新しい **`CV on CPU`**（`requests/cv-cpu.json`、seed ごとに 1 ジョブ、約 20 分）で回す。Check Competitions は 8 件・新規なし。

- **12-03：文の復唱の強制入力（#14）は v4 の上で −0.001〜−0.000（p 0.55〜0.80）で捨てた＝提出なし。** 人の採点の平均と 0.6 相関する言い直しだった。Check Competitions は 8 件・新規なし（GEMS が締切で外れた）。
- **12-03：賞金の線（15 位）は public 0.4119、自分は 0.3403（98 位）＝差 0.072。** 1 位 0.4583、上位 7 人は 0.42〜0.46。+0.01 ずつの部品では間に合わないので、大きめの手を先に回す。`Submit Prediction` は今後 LB の 1 位・15 位の点も記録する。

- **12-02：user 指示「はじめたい」で休止を前倒しで終えた。** 毎日の Routine を有効に戻し、木曜の 1 回限りの予約は止めた。
- **Wild Features v3（Ridge と TabPFN v2 の平均）：15 対で +0.028（p<0.0001、15/15）、学校で分けた CV 0.136→0.149、LB 0.3336（+0.050、94 位）。** 何もしない腕は今後 v3。
  - 週 1 回の解析は `notes/wild-features/stats-2026-12-02.md`（issue #7 は閉じた）。書き起こしの列（#4）は TabPFN の上で効かない。
  - TabPFN v2 の表示の条項（公開時に「Built with PriorLabs-TabPFN」など）は `notes/wild-features/rules.md`。`tabpfn==2.0.9` に固定（新しい版の重みは非商用）。
  - **v4 = v3 ＋ deletion の強制入力の 2 列（#11）：v3 比 +0.0128（使っていない seed 3〜5、p 0.0005、13/15）、学校で分けた CV 0.162、LB 0.3403（90 位）。** 何もしない腕は今後 v4。blending の列は効かない。
  - 点付けは **`Audio on CPU`**（`.github/workflows/audio-cpu.yml`、CPU 20 本、出力は非公開 data-cache の `kout-forced-v1-s*`）。🔴 手元のコンテナは待ちの間に回収されるので、30 分を超える計算は Actions に回す。
  - LightGBM（#13）は 541 行で Ridge にも届かず捨てた（単体 0.169、Ridge との平均は v3 比 −0.006）。
- cloud 対応は 10-19〜21 に完了（`Cloud Dispatch`・`Data Cache`・`Fetch Pages`・`Join`・`Submit Prediction`・`Kaggle Run`・`LLM on CPU`）。
  - 10-22 追加：`LLM on CPU` に prep job（入力を data-cache から作り、非公開の `kin-<name>` に置く）、`Cleanup Artifacts`。
  - 🔴 **公開 repo の Actions artifact は誰でも落とせる**。論文の文を artifact に置かない（10-22 に一度置いてしまい、消す依頼を出した）。
- PC からの受け渡しは 10-20 に完了（`notes/LOCAL_INVENTORY.md`）。
  - PC の `Desktop/Kaggle/DrivenData.txt` は Discord の webhook URL（Secret `DISCORD_WEBHOOK_URL`）。Discord 側で消さない。
- **What's Up Docs：最高 LB 0.2031（2 位、v28）。前の 2 位 0.2021 を抜いた（1 位 0.98 はネットの本物の要旨と見る）。**
  - 11-29：v31（2 語の構文＝品詞・名詞句・係り受け・文の型、spaCy）は 15 対で −0.0001・p 0.69 で捨てた＝提出なし。11-28 の v30（語ごとの票・idf）も捨てた。2 語モデルに列を足す路線は打ち止め。Check Competitions は 11-23 と同じ 9 件。
  - 11-23（user 指示「1回だけ回しましょう」で Routine を 1 回だけ起動）：週 1 回の統計解析（`notes/whats-up-docs/stats-2026-11-23.md`、評価の作法を初めて適用）。v28 は同じ run の 15 対で取り直して +0.0015・14 勝。失点はモデル側の順位づけ。新しい部品 v29（隣の 2 語の LLM 票）は +0.0004・p 0.14 で保留＝提出なし。
  - 11-14（休止明け 1 日目）：v19 の部品を新しい比べ方（15 対）で測り直したら v21 の上で +0.0015・p 0.0001 → v26 として出して LB 0.2014（+0.0004）。
    失点の切り分け（上限）：候補側とモデル側がほぼ半々。候補を 40→120 文に広げた v28 が 15 対で +0.0011・p 0.021 → LB 0.2031（+0.0017、2 位）。200 文は 120 文と同じ。
  - 10-27 は v20（3 本目の LLM 要旨、0.2000）・v21（4 本目、0.2010）。10-26 は v14 0.1978・v18 0.1987。
  - 効いたのは「LLM（ゼロショット 7B）に要旨を書かせ、その要旨との一致で本文の文を選ぶ」。
  - 10-22 に試して効かなかったもの：LLM の文番号選び（v5）・2 本目の要旨（v6）・文埋め込み（v7）・14B。どれも CV ±0.001 以内。
  - 10-23：小さな cross-encoder を微調整して文ごとの点に（v8）→ CV +0.0003（揺れの内）。文ごとの点を足す路線は出し尽くした。
  - 10-24：**選び方を「1 語あたりの上積みが大きい文から組む」に変えたら LB +0.0067（v9）。** 2 語の並びごとの確率（v10）は CV 同点で出さず。
  - 10-25：**2 語の確率（v10）に文の点を 3 割混ぜ、文を , ; : で切った節からも選ぶと LB +0.0019（v11）。** 候補を全文に広げる・論文単位の特徴（v12）・もっと細かく切る（v13）は効かず。
  - 10-26：**2 語の確率モデルに「本文のどこに出るか」（最初の位置・序論／結論の節）を足すと LB +0.0025（v14）。** 2 本目の LLM 要旨・位置の追加・3 本平均で +0.0009（v18）。3 語一致・語ごとの率（v16）・予算は効かず。
  - 10-27：**読む場所を変えた LLM 要旨を増やし（結論の節・貢献を述べる文）、2 語の並びが何本の要旨に入るか（多数決）を 2 語モデルに足すと LB +0.0013・+0.0010（v20・v21）。** 要旨単体は 1 本目より著者の要旨から遠いのに効く。LLM が選んだ文・2 本の要旨の一致度（v19）は揺れの内、5 本目（v22）は同点。
  - 10-28：**出さず。** 多数決の中身を変える（v23）・LLM の文を要約に混ぜる（v24、悪化）・別系統モデル Mistral の要旨（v25）はどれも v21 と同点＝LLM 要旨の路線は飽和。
  - 2 位（0.2021）は公開解法あり（`notes/whats-up-docs/public-2nd-botabun.md`）。有料 LLM に文を選ばせる方式。
- Kaggle の GPU 週枠（30 時間、Kaggle・SIGNATE と共通）は 10-21 に使い切った。
- 🔴 **Kaggle の GPU が使えないとき（週枠切れなど）は TPU で回す**（2026-10-22 user 指示：「kaggle GPU使えないときは、TPUで。メモ」）。
  - TPU は GPU とは別の週枠（Kaggle・SIGNATE と共通）。切り替えは kernel の `kernel-metadata.json` で `"enable_gpu": "false", "enable_tpu": "true"`。
  - TPU では CUDA 前提のもの（bitsandbytes・llama.cpp の CUDA 版・vLLM）が動かない。PyTorch/XLA か JAX/Flax で書き直す。
  - 10-23 に初めて出したら TPU の空き待ちが 1 時間以上続いた。待つ間は `TF on CPU`（Actions の CPU、fold ごと 5 本）で回す。cloud から Kaggle SDK を直接使える（`DRIVENDATA_MEMO.md`）。
- GEMS は参加資格が無く見送り（10-20 user 確認）。
- 開催中コンペ（11-23 の Check Competitions）：9 件。**新規 1 件：Where the Wild Features Are**（`notes/wild-features/overview.md`）。
  - 幼稚園児の読みの検査の音声から年度末の読みの点を予測。賞金 $50,000（write-up の審査で決まる、上位 15 位が条件）。Phase 1 は 2027-01-19 まで。
  - 日本在住でも参加・受賞の資格あり。DrivenData でなく **K-12 AI Infrastructure Platform**（別のアカウント）。**11-24 に PC の Claude が参加済み**（DrivenData と同じメール・パスワードなので、ログインは既存の `DRIVENDATA_EMAIL`・`DRIVENDATA_PASSWORD`）。ルールの要点は `notes/wild-features/rules.md`（🔴 Actions のログも公開：データの中身・ファイル一覧・音声 ID・URL を出さない）。
  - データの取得：`requests/data-cache.json` に `base_url` を付けて push（`data-cache.yml` が静かに動く）。提出は `requests/submit.json` に `base_url` を付ける。
  - **11-24：データ取得から提出まで通した。** 表だけの基準 v0 が CV R² 0.136・**LB 0.2836（41 位）**。指標は R²。記録は `notes/wild-features/log.md`。
  - **11-28：** CV は生徒のランダム分割 5 fold × 3 seed（15 対）に変更（v0 0.186〜0.192。学校で分けた点は確認用に並べる）。音の形の特徴（間合い・声質）は差なし。文の復唱の書き起こし（Whisper base.en）は +0.0021・p 0.20 で保留。1 語の課題の書き起こしは聞き取れず捨てた。

  | 締切 | 分野 | 賞金 | 参加 | コンペ |
  |---|---|---|---|---|
  | 2026-12-03 | energy | $300,000 | 771 | GEMS Prize（資格なし） |
  | 2027-02-01 | health | - | 189 | SNOMED CT Entity Linking Benchmark |
  | 2027-02-08（提出は 01-19） | 音声・教育 | $50,000 | 97 | Where the Wild Features Are（K-12 の別サイト） |
  | 2027-01-19 | 音声 | $10,000 | 146 | Speaking Fast and Slow（Mozilla Data Collective の別サイト、12-21 に参加を決めた） |
  | 2027-02-23 頃 | 宇宙・健康 | $380,000 | 25 | Data to Discovery（NASA OSDR、賞金は米国市民・永住者のみ＝対象外） |
  | 2028-04-03 | development | - | 652 | What's Up, Docs? Document Summarization with LLMs |
  | 2028-07-03 以降 | - | - | - | 練習コンペ 5 件（Flu Shot・Conser-vision・Richter's・DengAI・Pump it Up） |

## 次の一手

- 🔴 **12-01：方針変更で Wild Features だけを進める**（上の節）。非公開 issue の WUD（#1・#2）と SNOMED（#6）は中止で閉じた。
- **12-06 user 指示「各コンペごとにフォルダ作成して、そこにデータ保管していい」→ 12-06 に済ませた**（user「ファイル整理だけしていい」）。手元は `~/drivendata-env/{wild-features,whats-up-docs,pasketti,common}/`、対応は `notes/data-map.md`。Actions の置き方は変えていない（`DD_ENV` を渡すと平らのまま）。12-10 は非公開 #16（data_report）から始める。
- **12-12 夜に再開した**（12-09 の user 指示「土曜の夜からスタート」）。#16（data_report）・週次解析は済んだ。毎日の Routine `trig_01Rp6L6ZKtha2GgqYrrDVvtn` は 12-13 に user 指示で無効にした。
- **データの点検は kaggle-notes の `raw-data-analysis.md` の 0 章に沿う**（12-12 に Wild Features で 1 回目を済ませた）。週次解析のときに data_report の古い点を 1 行ずつ確かめる。kaggle-notes は読むだけ、結果は非公開 repo へ。

1. **Where the Wild Features Are（提出は 2027-01-19 まで）：**
   - 12-02 に #7（週次解析）・#12（TabPFN v2、v3 LB 0.3336）・#11（deletion の強制入力、v4 LB 0.3403）・#13（LightGBM、捨てた）は済んだ。比べる道具は `wild-features/compare.py`・`compare_add.py`。
   - 🔴 **12-03：15 位まで 0.072 足りない → 大きめの手を先に。** 12-04 に音声の埋め込み・クリップ単位の学習（#3）は効かず捨てた。train と test の作りはそろっていて、CV と LB の差は分布の違いではない。
   - 12-05：項目ごとの正解・出された項目の列（#15）は効いて v5（LB 0.3514）。**何もしない腕は v5**（`wild-features/v5.py`、比べる道具は `compare_item.py`）。
   - 🔴 **12-12：表の側の手（標本化周波数・IRT・項目の行に音声の値・TabPFN に答えを直接）は全部効かなかった。** 勝負どころは右の裾（年度末に伸びた子、損失の 4 割）と音声。
   - 次の大きめの手：唯一効いた音声の部品（deletion の強制入力、v4）を強くする。Whisper base.en を small／medium（MIT）に替えて、deletion と blending の f_post・f_gap を取り直す（`Audio on CPU`）。**12-13：#21（small.en）は効かず捨てた**（`compare_small.py`）。モデルを大きくしても点の情報は同じ。**12-21：音素ごとの点（#23、`phone_ctc.py`・`compare_phone.py`）も効かず捨てた。1 語の課題の音声はここで打ち止め。次は週次解析で、残りの 0.062 がどこにあるか（全員が答えている文の復唱か、表のモデルか）を見定めてから手を選ぶ。**新しい部品は、損失の上位 10% が占める割合と標本化周波数別の R² もいっしょに出す（`compare_sr.py` の SEGMENTS）。
   - 🔴 **12-22：#24・#26・#27 も出す条件に届かず。** 次は、まだ見ていない「間違え方・話し方」を新しい値にする前に、必ず `screen.py` を検査の種類ごとにも見て、順位相関も出す（少数の生徒に支えられた相関を先に落とす）。write-up の材料（正答への近さは表と重なる・声に出した量は ktea3 だけ）は `notes/wild-features/log.md` にある。
   - 🔴 **12-22：#28 も捨て、手で作る音声の値は出し尽くした。** 次に新しい列を足す前に、15 位との差（12-05 で 0.062）がどこから来るかを調べる：公開されている情報（フォーラム・参考記事）と、生徒 541 人で届く R² の見積もり。そのうえで、列を足すのではなく学習のしかた（音声から直接・別の目的変数の補助）を変える案を issue に書いてから回す。
   - **12-22：#30（子どもの音声モデルの中間表現から直接学習した 1 列、`compare_kemb.py`）は捨てた。** adj +0.0004・−0.0026、raw +0.0026・−0.0004。項目と正誤をそろえると音声だけの R² は約 0.01。音声の平均的な表現には、採点の外の情報がほとんど無い。
   - 🔴 **次の作業（12-22 時点）：** (1) `notes/wild-features/queue.md` の順に 1 日 3 本まで出す（`variant.py`、毎日の Routine、12-22 に user が了承）。v8:icl+gp（TabICL v2 ＋ ガウス過程）は v7 比 +0.015・+0.016（seed 0〜2・3〜5）で一番良い。学校で分けた点も 0.169→0.206。**比較の基準は v7 だけ（12-24、said_ktea3 の上積みは選び方の甘さを除くと確かでない）**。提出は `variant.py`。次に出すのは queue.md の 7 番から。 #31（項目・音声の核）は捨てた。(2) 候補は 8 本ほどで頭打ちなので、並べて新しい手（今の列・学習器と違う部品）を 1 つずつ試す。
   - 小さな部品（何もしない腕は v5）：保留の #27（`v6.py`）だけ（音素 CTC は 12-21 に捨てた）。文の復唱の強制入力（#14）は 12-03 に捨てた。
   - 狙いどころ：人の 0/1 採点の外にある情報（惜しい答え・どこで崩れたか）。採点の平均を言い直すだけの列は効かない。
   - 書き起こしの細かい形（#5）は 12-22 に閉じた（#24 と同じ種類）。音声の埋め込み（#3）は 12-04 に捨てた。
   - 提出は `requests/submit.json`（`base_url` 付き）で 1 本ずつ、1 日 3 本まで（UTC で日が変わると戻る）。出してよい条件は上の「次の作業」と 12-22 の方針。
2. この branch を master に入れる（issue #8、user の了承待ち）。

## commit のルール

- モデル名は書かない。末尾に `Co-Authored-By` と `Claude-Session` の 2 行を付ける。
