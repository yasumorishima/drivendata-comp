# drivendata-comp

[DrivenData](https://www.drivendata.org/) competition pipeline — automated training, packaging, and submission.

> 🔒 **[drivendata-private](https://github.com/yasumorishima/drivendata-private/issues)** — 作業メモ・実験の判断（issue）。メンテナ用の非公開リポジトリです。

> 🔒 **[生データ解析の手法・決まり事](https://github.com/yasumorishima/kaggle-notes/blob/main/raw-data-analysis.md)**（非公開の kaggle-notes）— Kaggle・SIGNATE・DrivenData の各コンペと地震解析で共通に使う、上位解法の調査メモ。

---

## Current Competition: Where the Wild Features Are

**K-12 AI Infrastructure Platform** — $50,000 prize pool, submissions until 2027-01-19, metric **R²**

Predict a kindergartener's end-of-year reading score from the audio of their reading assessment (one row per student, many short clips per student).

### Approach (Wild Features)

| Version | What changed | CV R² (15 folds) | LB |
|---|---|---|---|
| v0 | Table features only, Ridge | 0.186 | 0.2836 |
| v3 | Average of Ridge and **TabPFN v2** regressor (same v0 columns) | 0.214 (+0.028 vs v0, p<0.0001, 15/15) | 0.3336 |
| v4 | v3 + 2 columns from **forced decoding** of the deletion task (Whisper base.en) | ≈0.226 (+0.013 vs v3 on unused seeds, p 0.0005, 13/15) | 0.3403 |
| v5 | v4 + 1 column from **per-item answers** (which words were asked, right or wrong; Ridge fitted inside each fold) | 0.234 (+0.009 vs v4 on unused seeds, p 0.0001, 13/15) | 0.3514 |
| v7 | v5 columns; average of Ridge, TabPFN v2, **TabICL v2** and **TabDPT** | 0.242 (+0.008 vs v5 on unused seeds, p 0.003, 13/15) | 0.3681 |
| v12 | v5 columns; TabPFN v2 and TabDPT only | 0.003 below v7 | 0.3760 |
| v18 | v5 columns with the **raw item answers** in place of the per-item Ridge column; Ridge, TabPFN v2 and TabICL v2 | 0.242 (level with v7; predictions correlate 0.965) | **0.3854** (best so far) |
| v22 | Equal average of four versions: v7, v18, v7 + an **answer-misfit column**, and the same with **one model per instrument** | 0.252 vs 0.237 for v7 on unused seeds (first three +0.011, p 0.0003; fourth +0.005, p 0.002) | 0.3813 |
| v23 | v7 columns + the answer-misfit column; TabICL v2 only | 0.247 (v7 0.238 on the same seeds) | 0.3813 |

Results as of 2027-01-01. Scores of similar versions differ by about 0.01 from chance alone, so leaderboard scores are not used to choose versions or weights; CV on the training students is. v22 is now the baseline for comparisons. The unused seeds re-split the same 541 students, so they are not a test on new students.

- **Evaluation:** 5-fold × 3 seeds = 15 paired folds; a change becomes the baseline only if the one-sided paired test gives p < 0.10 with a gain. Versions level with the baseline in CV but with different predictions may also be submitted. The best of a sweep is re-run on unused seeds before shipping. A school-grouped CV is reported alongside.
- **Forced decoding** (`wild-features/forced_feats.py`): for each one-word answer, Whisper scores the *expected* word instead of transcribing it. The scores are the expected word's log-probability, the gap to Whisper's own greedy reading, and its posterior/rank among the task's word list. Every clip is scored on its own. Since 2026-12-24 the audio values are computed inside each submission run (`wild-features/fresh.py`), so no competition data is kept on GitHub.
- **Rules kept:** each test student is predicted independently (one row per call, or one call for all rows that is checked against one-row calls before anything is written). No test-distribution statistics, no pseudo-labels, commercial-use licences only. Neither the repo nor the public Actions logs contain any data.
- Tried and rejected: LightGBM (541 rows — below Ridge), transcription columns on top of TabPFN, blending-task forced scores, acoustic pause/voice features, a larger Whisper (small.en), a children's speech model. Versions with a Gaussian process gained in CV but scored lower on the leaderboard (0.31–0.35).

> **Built with PriorLabs-TabPFN** — v3 and later use the TabPFN v2 regressor weights (`tabpfn==2.0.9`, Prior Labs License 1.1).

Experiment log: `notes/wild-features/log.md`; statistics: `notes/wild-features/stats-*.md`.

### Past: What's Up, Docs? (practice, ended 2026-12-01)

Extractive summarization of papers. Best LB 0.2031 (2nd) with LLM-written zero-shot summaries used to pick body sentences + a bigram probability model (`whats-up-docs/`).

<details>
<summary>Past: On Top of Pasketti (closed 2026-04-06)</summary>

**Children's Speech Recognition Challenge** — $120,000 prize pool, deadline 2026-04-06

Children's speech differs significantly from adult speech (pronunciation errors, disfluencies, unique vocabulary). This competition aims to build robust ASR models that work well on children's audio.

| | Phonetic Track ($50K) | Word Track ($70K) |
|---|---|---|
| Task | IPA phonetic transcription | Word-level transcription |
| Metric | CER (Character Error Rate) | WER (Word Error Rate) |
| Benchmark | Wav2Vec2 (HuggingFace) | Parakeet TDT 0.6B (NeMo) |
| Benchmark Score | CER 0.33 | WER 0.164 |
| Data | 1.4 GB audio | 17.3 GB audio + noise |
| Submission | Code (ZIP, Docker, GPU) | Code (ZIP, Docker, GPU) |

#### Approach

**Phonetic Track (Kaggle GPU / Colab T4 training)**
- Base model: `facebook/wav2vec2-base` with CTC head
- IPA vocabulary built from training transcripts (52 IPA characters)
- Training designed for **30-minute completion** on both Colab T4 and Kaggle P100
- Raw PyTorch training loop with crash-proof measures:
  - Gradient checkpointing (GPU ~40% VRAM savings)
  - `get_safe_batch_size` auto-selects batch size by VRAM (base models: batch=16 on 12GB+)
  - `mask_time_prob=0.0` to prevent crash on short audio
  - Periodic GC + `torch.cuda.empty_cache()` every 100 steps
  - GPU memory logging at checkpoints
- Checkpoint resume & crash recovery:
  - `--resume_from`: resume training from a saved checkpoint
  - `--drive_checkpoint_dir`: backup checkpoints to Google Drive
  - `--save_every_steps`: periodic checkpoint save (default: 500 steps)
- W&B experiment tracking is optional (runs without `WANDB_API_KEY`)
- **Colab workflow** (`train_colab.ipynb`): single-session completion (~30-60min on T4)
  - 5 epochs, batch=16, grad_accum=4
  - Drive data cache + auto-resume + final model save to Drive
- Previous: Colab T4 reached CER 0.535 (child-exp000, 20 epochs) but model lost to Drive sync failure
- TPU approach abandoned (v5-v27: OOM/idle timeout issues)

**Word Track (not yet started)**
- Base model: NVIDIA Parakeet TDT 0.6B (NeMo)
- Baseline: pretrained model export without fine-tuning (WER ~0.164)
- Noise augmentation using provided classroom noise samples (planned)

</details>

---

## Pipeline Overview

### Training & Submission (GitHub Actions + Kaggle GPU/TPU)

```
Download Data (Playwright) → Kaggle GPU Train → Release → Package ZIP 自動トリガー → 手動ZIPアップロード
```

- GPU Train完了後に**Package Submissionを自動トリガー** — ZIPアップロードのみ手動（DrivenData APIなし）
- GPU→CPU auto-fallback on quota/OOM/CUDA errors
- Preflight check: Secrets・Kaggle auth・config・kernel slugを学習前に検証
- Export-only mode: download pretrained model without training for baseline submission

## Workflows

| Workflow | Purpose | Trigger |
|---|---|---|
| **Check Competitions** | List active DrivenData competitions | `workflow_dispatch` |
| **Download Competition Data** | Playwright auto-download → Artifact | `workflow_dispatch` |
| **DrivenData Train & Validate** | CSV submission: train → validate → submission.csv | `workflow_dispatch` |
| **DrivenData GPU Train (Kaggle)** | Code submission: Kaggle P100 train → Release (`contents: write`) | `workflow_dispatch` |
| **DrivenData TPU Train (Kaggle)** | Code submission: Kaggle TPU v3-8 train → Release | `workflow_dispatch` |
| **Package DrivenData Submission** | Code submission: Release model + main.py → ZIP | `workflow_dispatch` |
| **Cloud Dispatch** | Starts an allowed workflow from a cloud session | push `requests/dispatch.json` |
| **Data Cache** | Logs in, downloads competition data into a private draft release | push `requests/data-cache.json` |
| **Fetch Pages** | Reads logged-in competition pages for a cloud session | push `requests/pages.json` |
| **Join Competition** / **Submit Prediction** | Joins / submits a CSV (DrivenData or K-12 platform via `base_url`) | push `requests/join.json` / `requests/submit.json` |
| **Audio on CPU** | Scores audio on 20 CPU runners; output to the private data cache | push `requests/audio-cpu.json` |
| **LLM on CPU** / **TF on CPU** / **Kaggle Run** | LLM inference on CPU, CPU training, Kaggle GPU/TPU kernels | push a request file |

## Quick Start

```bash
# 1. Download data
gh workflow run "Download Competition Data" \
  -f memo="initial download"

# 2a. Train on Kaggle GPU
gh workflow run "DrivenData GPU Train (Kaggle)" \
  -f competition_dir=pasketti-phonetic \
  -f model_release_tag=phonetic-model-v3 \
  -f memo="wav2vec2-base CTC baseline"

# 2b. Or train on Kaggle TPU (separate quota from GPU)
gh workflow run "DrivenData TPU Train (Kaggle)" \
  -f competition_dir=pasketti-phonetic \
  -f model_release_tag=phonetic-tpu-v1 \
  -f memo="wav2vec2-base CTC on TPU v3-8"

# 2c. Export pretrained model without training (baseline)
gh workflow run "DrivenData GPU Train (Kaggle)" \
  -f competition_dir=pasketti-word \
  -f model_release_tag=word-baseline-v1 \
  -f memo="Parakeet TDT pretrained baseline" \
  -f export_only=true

# 3. Package for submission
gh workflow run "Package DrivenData Submission" \
  -f competition_dir=pasketti-phonetic \
  -f model_release_tag=phonetic-model-v3 \
  -f memo="baseline submission"
```

## Training Flows

GPU/TPU枠は別カウント。一方が切れてももう一方で学習可能。

| Flow | Accelerator | Use Case | Quota |
|---|---|---|---|
| **Kaggle GPU** | P100 | 本番学習 / モデルエクスポート | 週30h（土曜リセット） |
| **Kaggle TPU** | TPU v3-8 (128GB HBM, bf16) | GPU枠切れ時の代替 | 週30h（GPU枠とは別） |
| **Colab GPU** | T4/A100 via [colab-mcp](https://github.com/googlecolab/colab-mcp) | 単セッション完結学習（~30-60min on T4） | 1日数時間 |

**Training strategy**: 30分以内で完走する設計（Colab T4 / Kaggle P100 両対応）。`train_colab.ipynb` はDriveデータキャッシュ + 自動リジューム + 最終モデルDrive保存で、セッション切断に強い。

### TPU Training Notes

- Kaggle TPU環境のプリインストール済み `torch_xla` をそのまま使用（再インストールするとtorchバージョン競合を起こす）
- `XLA_USE_BF16=1` + `PJRT_DEVICE=TPU` で bf16 学習を有効化
- pip installで `transformers[torch]` ではなく `transformers` を使用（`[torch]` extraがtorchを上書きしてPyTreeSpec互換性を壊す）
- HuggingFace TrainerはTPUを自動検出

### Pre-push Smoke Test (dry-run)

GPU/TPUワークフローはKaggle pushの前にCPU上でdry-runを実行する。ダミーデータで1回forward+backwardし、import・dtype・shape エラーを30秒で検出する。

```bash
# ローカルでも実行可能
python train.py --dry_run

# チェックポイントから再開（Drive保存併用）
python train.py --resume_from /path/to/checkpoint \
  --drive_checkpoint_dir /content/drive/MyDrive/pasketti/checkpoints \
  --save_every_steps 200
```

- `train.py` に `dry_run()` 関数を実装（ダミー vocab + 1秒音声 × 2サンプル）
- ワークフローの `Dry-run smoke test (CPU)` ステップで自動実行
- **新しい train.py を作る際は必ず `--dry_run` 対応を入れる**

## Tech Stack

| Component | Technology |
|---|---|
| Training | PyTorch + HuggingFace Transformers / NeMo |
| ASR Model | Wav2Vec2 (CTC) / Parakeet TDT 0.6B (NeMo) |
| Accelerator | Kaggle P100 (GPU) / Kaggle TPU v3-8 / Colab GPU ([colab-mcp](https://github.com/googlecolab/colab-mcp)) |
| CI/CD | GitHub Actions |
| Experiment Tracking | W&B (offline sync, optional) |
| Notifications | Discord Webhook |
| Data Download | Playwright (headless browser) |

## Project Structure

```
drivendata-comp/
├── .github/workflows/        # GitHub Actions pipelines
├── template/                 # CSV submission template
├── gpu-template/             # Code submission template (GPU)
├── pasketti-phonetic/        # Phonetic Track: Wav2Vec2 CTC
│   ├── train.py              # Training script (Kaggle GPU / Colab T4)
│   ├── train_colab.ipynb     # Colab notebook (single-session ~30-60min)
│   ├── main.py               # Inference script (DrivenData runtime)
│   ├── generate_notebook.py  # Embeds train.py into Kaggle notebook
│   └── kernel-metadata.json
├── pasketti-word/            # Word Track: Parakeet TDT 0.6B + Adapter
│   ├── train.py              # Training script (--export_only for baseline)
│   ├── main.py               # Inference script (DrivenData runtime)
│   ├── generate_notebook.py  # Embeds train.py into Kaggle notebook
│   └── kernel-metadata.json
├── wild-features/            # Where the Wild Features Are (v0-v4, compare.py, forced_feats.py)
├── whats-up-docs/            # What's Up, Docs? (practice, ended)
├── requests/                 # Request files that trigger workflows from a cloud session
├── tools/                    # cloud_setup.sh / local_push.sh (private data cache)
├── notes/                    # Experiment logs and statistics per competition
├── scripts/                  # Utility scripts
└── DRIVENDATA_MEMO.md        # Internal operation notes
```

## Roadmap

- [x] Pipeline: Download → Kaggle GPU Train → Release (GPU→CPU fallback)
- [x] EXP + child-exp experiment iteration via Colab + Google Drive
- [x] Runner v4.1: real-time logging, GPU enforcement, GH_TOKEN Drive fallback, heartbeat
- [x] CDP keepalive: Chrome DevTools Protocol via systemd (replaces xdotool)
- [x] Kaggle TPU v3-8 training workflow (GPU枠とは別枠で学習可能)
- [x] Pre-push dry-run smoke test (CPU上でdtype/shape/importエラーを事前検出)
- [x] Word Track pipeline: kernel-metadata + generate_notebook + export_only mode
- [x] colab-mcp integration: Claude Code → Colab GPU direct execution for experiment iteration
- [x] Crash-proof training: gradient checkpointing, auto batch size, mask_time_prob, GC, OOM handler
- [x] Fix: data to /tmp to prevent Kaggle output pollution (12K+ files in /kaggle/working/)
- [x] Checkpoint resume & Drive backup (`--resume_from`, `--drive_checkpoint_dir`, `--save_every_steps`)
- [x] W&B made optional (runs without WANDB_API_KEY)
- [x] Colab single-session workflow (`train_colab.ipynb`): 5 epochs, batch=16, ~30-60min on T4
- [x] kaggle-train.yml `permissions: contents: write` (fixes 403 on release creation)
- [x] Preflight check on all workflows (Secrets, Kaggle auth, config, kernel slug)
- [x] GPU Train → Package Submission auto-trigger
- [x] Phonetic wav2vec2-base CTC — Kaggle GPU学習完了 (v5, 5ep, Release `phonetic-model-v5`)
- [x] Phonetic Track first submission — Playwright自動提出完了、**63/65位**（wav2vec2-base 5ep baseline）
- [x] Word Track baseline — Parakeet TDT export-only実行中 (Release → Package → 自動提出)
- [x] Cloud-session pipeline: request files → Actions (data cache, pages, join, submit, CPU/GPU runs)
- [x] Wild Features: v0 → v3 (TabPFN v2) → v4 (forced decoding), LB 0.2836 → 0.3403
- [ ] Wild Features: phoneme-level scores for deletion, forced decoding for sentence repetition, audio embeddings

## Profile

- DrivenData: [Ymori](https://www.drivendata.org/users/Ymori/)
- Kaggle: [yasunorim](https://www.kaggle.com/yasunorim) (Notebooks Expert)
