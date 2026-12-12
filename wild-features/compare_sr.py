"""Issue (private) after #16: add the original sample rate (11,025 Hz = 1) to v5.

data_report (#16): v5's OOF R2 is 0.135 for students recorded at 11,025 Hz and 0.247 at 16,000 Hz; all 11,025 Hz students
are ktea3 and the column is not in v5. original_sample_rate is in both train and test student metadata.
Arms (same run, same folds; v3 model = average of Ridge and TabPFN v2):
  base = v5 (v4 columns + item_all)
  sr   = v5 + sr11k (0/1)
Segments: per-fold R2 by instrument and by sample rate; with SEGMENTS=1 also school-grouped R2 and the share of the
squared error held by the top 10% of students (random 5-fold OOF, seed 0).
  [SEEDS=0,1,2 ARMS=base,sr SEGMENTS=1 PRINT_R2=1] python wild-features/compare_sr.py <data_dir> <forced_dir>
Prints aggregates only.
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, KFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline as B  # noqa: E402
import compare as C  # noqa: E402
import compare_add as A  # noqa: E402
import compare_item as I  # noqa: E402


def arm_tables(k, v4, X, sr, y, a, b):
    ca, cb = I.item_cols("item1", X, y, v4.index[a], v4.index[b])
    fa, fb = v4.iloc[a].join(ca), v4.iloc[b].join(cb)
    if k == "sr":
        fa, fb = fa.join(sr), fb.join(sr)
    assert fa.notna().any().all() and len(fa.columns) == len(fb.columns)
    return fa, fb


def main():
    d, fd = (x.rstrip("/") + "/" for x in sys.argv[1:3])
    f0, _ = B.table(d, "train")
    y = pd.read_csv(d + "train_labels.csv").set_index("subject_id").outcome_score.reindex(f0.index)
    g, _, _ = A.forced_table(d, fd, "train")
    v4 = f0.join(g[["f_post_deletion", "f_gap_deletion"]])
    X, items = I.item_rows(d, "train")
    X = X.reindex(f0.index).fillna(0)
    sm = pd.read_csv(d + "train_student_metadata.csv").set_index("subject_id").reindex(f0.index)
    sr = (sm.original_sample_rate == 11025).astype(float).rename("sr11k")
    assert sr.notna().all() and 0 < sr.mean() < 1
    print(f"items {len(items)}, students {len(X)}, sr11k share {sr.mean():.3f}", flush=True)
    arms = os.environ.get("ARMS", "base,sr").split(",")
    segs = {"ins": sm.instrument.to_numpy(), "sr": sm.original_sample_rate.astype(str).to_numpy()}
    r = {k: [] for k in arms}
    rs = {(k, s, v): [] for k in arms for s, a in segs.items() for v in sorted(set(a))}
    for seed in C.SEEDS:
        for a, b in KFold(5, shuffle=True, random_state=seed).split(np.zeros(len(y))):
            for k in arms:
                fa, fb = arm_tables(k, v4, X, sr, y, a, b)
                p = A.v3(fa, y.iloc[a], fb)
                r[k].append(r2_score(y.iloc[b], p))
                for s, arr in segs.items():
                    for v in sorted(set(arr)):
                        m = arr[b] == v
                        rs[(k, s, v)].append(r2_score(y.iloc[b][m], p[m]))
        print(f"seed {seed} done", flush=True)
    r = {k: np.array(v) for k, v in r.items()}
    for k in arms:
        print(f"{k}: mean R2 {r[k].mean():.4f}")
        if os.environ.get("PRINT_R2"):
            print(f"R2 {k} seeds {','.join(map(str, C.SEEDS))} " + " ".join(f"{x:.5f}" for x in r[k]))
            for (kk, s, v), xs in rs.items():
                if kk == k:
                    print(f"R2 {k}@{s}={v} seeds {','.join(map(str, C.SEEDS))} " + " ".join(f"{x:.5f}" for x in xs))
    for k in arms:
        if k != "base":
            C.summarize(k + " vs base |", r[k] - r["base"])
    if os.environ.get("SEGMENTS"):
        for k in arms:
            oof = np.zeros(len(y))
            for a, b in GroupKFold(5).split(f0, y, sm.school_id):
                fa, fb = arm_tables(k, v4, X, sr, y, a, b)
                oof[b] = A.v3(fa, y.iloc[a], fb)
            print(f"{k}: school-grouped R2 {r2_score(y, oof):.4f}", flush=True)
            oof = np.zeros(len(y))
            for a, b in KFold(5, shuffle=True, random_state=0).split(f0):
                fa, fb = arm_tables(k, v4, X, sr, y, a, b)
                oof[b] = A.v3(fa, y.iloc[a], fb)
            sq = np.sort((y.to_numpy() - oof) ** 2)[::-1]
            n10 = int(round(len(sq) * 0.1))
            print(f"{k}: OOF R2 {r2_score(y, oof):.4f}; top10% loss share {sq[:n10].sum() / sq.sum():.3f}; "
                  f"pred sd {oof.std():.2f}", flush=True)


if __name__ == "__main__":
    main()
