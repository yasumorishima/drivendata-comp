# 提出の記録（Submit Prediction が追記）

| 日時 (UTC) | commit | script | 結果 | memo |
|---|---|---|---|---|
| 2026-11-23T22:51Z | 0c26476 | `wild-features/baseline.py` | rc=0 latest 0.2836 / best 0.2836 / rank #41 / left 2/3 | Wild Features v0：表だけの基準（Ridge、音声なし）で提出の経路を確かめる。CV R2 0.136（学校で分けた 5 fold）  |
| 2026-12-02T09:04Z | c9004c5 | `wild-features/v3.py` | rc=0 latest 0.3336 / best 0.3336 / rank #94 / left 2/3 | Wild Features v3：v0 の列で Ridge と TabPFN v2 の平均。15 対で +0.028（p<0.0001、15/15）、学校で分けた CV 0.136→0.149  |
