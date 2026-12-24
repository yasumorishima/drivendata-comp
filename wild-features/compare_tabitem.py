"""Give TabPFN the raw item answers, not only the one Ridge column (after #19: IRT and per-item audio added nothing).

v5 passes the item rows to the model only through item_all (a Ridge column). TabPFN v2 takes up to 500 columns and
can find interactions a Ridge cannot (which items, in which task, together).
Arms (same run, same folds):
  base    = v5: (Ridge + TabPFN) / 2 on v5 columns
  tabitem = (Ridge on v5 columns + TabPFN on v5 columns + the +1/-1/0 answer columns of the train items) / 2
  tonly   = TabPFN alone on v5 columns (is the Ridge half still worth it with the item column)
Segments as compare_sr.py (instrument, sample rate; SEGMENTS=1 adds school-grouped R2 and top-10% loss share).
  [SEEDS=0,1,2 ARMS=base,tabitem,tonly SEGMENTS=1 PRINT_R2=1] python wild-features/compare_tabitem.py <data_dir> <forced_dir>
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


def predict(k, v4, X, y, a, b):
    ca, cb = I.item_cols("item1", X, y, v4.index[a], v4.index[b])
    fa, fb = v4.iloc[a].join(ca), v4.iloc[b].join(cb)
    if k == "base":
        return A.v3(fa, y.iloc[a], fb)
    if k == "tonly":
        return C.tabpfn_fit_predict(fa, y.iloc[a], fb)
    ans = [c for c in X.columns if not c.endswith("#g")]
    ta, tb = fa.join(X.iloc[a][ans]), fb.join(X.iloc[b][ans])
    assert ta.shape[1] <= 500 and ta.shape[1] == tb.shape[1]
    return (B.fit_predict(fa, y.iloc[a], fb) + C.tabpfn_fit_predict(ta, y.iloc[a], tb)) / 2


def main():
    d, fd = (x.rstrip("/") + "/" for x in sys.argv[1:3])
    f0, _ = B.table(d, "train")
    y = pd.read_csv(d + "train_labels.csv").set_index("subject_id").outcome_score.reindex(f0.index)
    g, _, _ = A.forced_table(d, fd, "train")
    v4 = f0.join(g[["f_post_deletion", "f_gap_deletion"]])
    X, items = I.item_rows(d, "train")
    X = X.reindex(f0.index).fillna(0)
    sm = pd.read_csv(d + "train_student_metadata.csv").set_index("subject_id").reindex(f0.index)
    print(f"items {len(items)}, students {len(X)}", flush=True)
    arms = os.environ.get("ARMS", "base,tabitem,tonly").split(",")
    segs = {"ins": sm.instrument.to_numpy(), "sr": sm.original_sample_rate.astype(str).to_numpy()}
    r = {k: [] for k in arms}
    rs = {(k, s, v): [] for k in arms for s, a in segs.items() for v in sorted(set(a))}
    for seed in C.SEEDS:
        for a, b in KFold(5, shuffle=True, random_state=seed).split(np.zeros(len(y))):
            for k in arms:
                p = predict(k, v4, X, y, a, b)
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
                oof[b] = predict(k, v4, X, y, a, b)
            print(f"{k}: school-grouped R2 {r2_score(y, oof):.4f}", flush=True)
            oof = np.zeros(len(y))
            for a, b in KFold(5, shuffle=True, random_state=0).split(f0):
                oof[b] = predict(k, v4, X, y, a, b)
            sq = np.sort((y.to_numpy() - oof) ** 2)[::-1]
            n10 = int(round(len(sq) * 0.1))
            print(f"{k}: OOF R2 {r2_score(y, oof):.4f}; top10% loss share {sq[:n10].sum() / sq.sum():.3f}; "
                  f"pred sd {oof.std():.2f}", flush=True)


if __name__ == "__main__":
    main()
