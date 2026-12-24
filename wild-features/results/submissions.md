# 提出の記録（Submit Prediction が追記）

| 日時 (UTC) | commit | script | 結果 | memo |
|---|---|---|---|---|
| 2026-11-23T22:51Z | 0c26476 | `wild-features/baseline.py` | rc=0 latest 0.2836 / best 0.2836 / rank #41 / left 2/3 | Wild Features v0：表だけの基準（Ridge、音声なし）で提出の経路を確かめる。CV R2 0.136（学校で分けた 5 fold）  |
| 2026-12-02T09:04Z | c9004c5 | `wild-features/v3.py` | rc=0 latest 0.3336 / best 0.3336 / rank #94 / left 2/3 | Wild Features v3：v0 の列で Ridge と TabPFN v2 の平均。15 対で +0.028（p<0.0001、15/15）、学校で分けた CV 0.136→0.149  |
| 2026-12-02T15:58Z | f5f76b6 | `wild-features/v4.py` | rc= latest ? / best ? / rank ? / left ? | Wild Features v4：v3 ＋ deletion の強制入力の 2 列（f_post・f_gap の平均）。v3 比 +0.0128（使っていない seed 3〜5、p 0.0005、13/15）、学校で分けた CV 0.149→0.162  |
| 2026-12-02T16:07Z | ae3e926 | `wild-features/v4.py` | rc=0 latest 0.3403 / best 0.3403 / rank #90 / left 1/3 | Wild Features v4（pyarrow を足して再提出）：v3 ＋ deletion の強制入力の 2 列（f_post・f_gap の平均）。v3 比 +0.0128（使っていない seed 3〜5、p 0.0005、13/15）、学校で分けた CV 0.149→0.162  |
| 2026-12-05T00:41Z | 9775cc8 | `wild-features/v5.py` | rc=0 latest 0.3514 / best 0.3514 / rank #96 / left 2/3 / LB #1 0.4757 / #15 0.4138 | Wild Features v5（#15）：v4 ＋ 項目ごとの正解・出された項目の Ridge 列。v4 比 +0.0109（seed 0〜2、p 0.0018）、使っていない seed 3〜5 で +0.0094（p 0.0001、13/15）、ktea3・wj4 とも勝ち  |
| 2026-12-22T04:50Z | feb0af5 | `wild-features/v7.py` | rc=0 latest 0.3681 / best 0.3681 / rank #216 / left 2/3 / LB #1 0.5220 / #15 0.4381 | Wild Features v7（#29）：v5 の列のまま、学習器を Ridge・TabPFN v2・TabICL v2・TabDPT の等しい平均に。v5 比 +0.0079（seed 0〜2、p 0.007）、seed 3〜5 で +0.0080（p 0.003）、ktea3・wj4 とも上  |
| 2026-12-22T05:55Z | 957d7d2 | `wild-features/v8.py` | rc=0 latest 0.3663 / best 0.3681 / rank #217 / left 1/3 / LB #1 0.5220 / #15 0.4381 | Wild Features v8（#27）：v7 ＋ 文の復唱で声に出した音の量（ktea3 の生徒だけ）。v7 比 +0.0074（seed 0〜2、p 0.002）、seed 3〜5 で +0.0042（p 0.042）、wj4 は変わらず、学校で分けた R² 0.169→0.182  |
| 2026-12-22T07:44Z | 52634c6 | `wild-features/v9.py` | rc=0 latest 0.3696 / best 0.3696 / rank #210 / left 0/3 / LB #1 0.5220 / #15 0.4381 | Wild Features v9：v5 の列で TabICL v2 だけ。CV は v7 とほぼ同じ（0.2392 対 0.2418、学校で分けると 0.1696 対 0.1693）で、間違え方の違う版  |
| 2026-12-23T00:38Z | 7425e69 | `wild-features/variant.py` | rc=0 latest 0.3120 / best 0.3696 / rank #216 / left 2/3 / LB #1 0.5220 / #15 0.4382 | Wild Features v10 = v8:gp：v8 の列でガウス過程だけ。CV 0.2517（v7 は 0.2417）、学校で分けると 0.213（v7 は 0.169）、v7 との相関 0.954  |
| 2026-12-23T00:45Z | 0772297 | `wild-features/variant.py` | rc=0 latest 0.3493 / best 0.3696 / rank #216 / left 1/3 / LB #1 0.5220 / #15 0.4382 | Wild Features v11 = v8:icl+gp：v8 の列で TabICL v2 とガウス過程の平均（手元の比較の基準）。CV 0.2569（v7 は 0.2417）、学校で分けると 0.206（v7 は 0.169）、v7 との相関 0.980  |
| 2026-12-23T00:58Z | f15b20e | `wild-features/variant.py` | rc=0 latest 0.3760 / best 0.3760 / rank #187 / left 0/3 / LB #1 0.5220 / #15 0.4382 | Wild Features v12 = v5:tabpfn+dpt：v5 の列で TabPFN v2 と TabDPT の平均。CV 0.2391（v7 は 0.2417）、v7 との相関 0.996  |
| 2026-12-24T00:13Z | 3b251df | `wild-features/variant.py` | rc=0 latest 0.3684 / best 0.3760 / rank #194 / left 2/3 / LB #1 0.5220 / #15 0.4382 | Wild Features v13 = v8:dpt：v8 の列で TabDPT だけ。CV 0.2438（v7 は 0.2417、said_ktea3 の列なので約 0.01 甘いと見る）、v7 との相関 0.984  |
