"""Issue #15: use which items a student got right (and which items were given), not only the per-task mean.

Item = (task, expected_text). Per student, a row of +1 (right) / -1 (wrong) / 0 (not given) per item, plus a 0/1 row
of which items were given (the set given depends on start and stop rules, so it carries ability too).
Arms (same run, same folds as compare.py; v3 model = average of Ridge and TabPFN v2):
  base  = v4 columns
  item1 = v4 + one column: a Ridge from the item rows to the outcome, fit on the training students only. The training
          students' own column comes from an inner 5-fold split by student (no student's column was fit on itself).
  item3 = v4 + the same per task (3 columns, each Ridge sees one task's items).
Test students: each one's column is that Ridge applied to its own row (no fitting on test).
  [SEEDS=0,1,2 ARMS=base,item1,item3 SEGMENTS=1] python wild-features/compare_item.py <data_dir> <forced_dir>
Prints aggregates only.
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, KFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline as B  # noqa: E402
import compare as C  # noqa: E402
import compare_add as A  # noqa: E402

TASKS = ["blending", "deletion", "sentence_repetition"]
ALPHAS = np.logspace(-1, 4, 15)


def item_rows(d, part, items=None):
    """Student x item matrix: +1/-1/0 answers and 0/1 given. items fixes the columns (train's items)."""
    c = pd.read_csv(f"{d}{part}_clip_metadata.csv")
    c["key"] = c.task + "|" + c.expected_text.astype(str)
    m = c.pivot_table(index="subject_id", columns="key", values="item_score", aggfunc="mean")
    g = c.groupby(["subject_id", "key"]).size().unstack()
    if items is None:
        items = sorted(m.columns.union(g.columns))
    m, g = m.reindex(columns=items), g.reindex(columns=items).notna()
    x = pd.concat([(m * 2 - 1).fillna(0), g.astype(float).add_suffix("#g")], axis=1)
    return x, items


INNER = int(os.environ.get("INNER", "1"))  # inner 5-fold splits averaged for the training students (#71: 10)


def ridge_col(X, y, tr, te, cols, name, runs=None):
    def fit(ids):
        return RidgeCV(alphas=ALPHAS).fit(X.loc[ids, cols], y[ids])
    inner, runs = pd.Series(0.0, index=tr), runs or INNER
    for r in range(runs):
        for a, b in KFold(5, shuffle=True, random_state=r).split(tr):
            inner[tr[b]] += fit(tr[a]).predict(X.loc[tr[b], cols]) / runs
    return inner.rename(name), pd.Series(fit(tr).predict(X.loc[te, cols]), index=te, name=name)


def item_cols(k, X, y, tr, te):
    if k == "item1":
        a, b = ridge_col(X, y, tr, te, list(X.columns), "item_all")
        return a.to_frame(), b.to_frame()
    pa, pb = [], []
    for t in TASKS:
        cols = [c for c in X.columns if c.startswith(t + "|")]
        a, b = ridge_col(X, y, tr, te, cols, f"item_{t}")
        pa.append(a), pb.append(b)
    return pd.concat(pa, axis=1), pd.concat(pb, axis=1)


def arm_tables(k, v4, X, y, a, b):
    if k == "base":
        return v4.iloc[a], v4.iloc[b]
    ca, cb = item_cols(k, X, y, v4.index[a], v4.index[b])
    return v4.iloc[a].join(ca), v4.iloc[b].join(cb)


def main():
    d, fd = (x.rstrip("/") + "/" for x in sys.argv[1:3])
    f0, _ = B.table(d, "train")
    y = pd.read_csv(d + "train_labels.csv").set_index("subject_id").outcome_score.reindex(f0.index)
    g, _, _ = A.forced_table(d, fd, "train")
    v4 = f0.join(g[["f_post_deletion", "f_gap_deletion"]])
    X, items = item_rows(d, "train")
    X = X.reindex(f0.index).fillna(0)
    print(f"items {len(items)}, students {len(X)}", flush=True)
    arms = os.environ.get("ARMS", "base,item1,item3").split(",")
    ins = pd.read_csv(d + "train_student_metadata.csv").set_index("subject_id").instrument.reindex(f0.index).to_numpy()
    r = {k: [] for k in arms}
    ri = {(k, i): [] for k in arms for i in sorted(set(ins))}
    for seed in C.SEEDS:
        for a, b in KFold(5, shuffle=True, random_state=seed).split(np.zeros(len(y))):
            for k in arms:
                fa, fb = arm_tables(k, v4, X, y, a, b)
                p = A.v3(fa, y.iloc[a], fb)
                r[k].append(r2_score(y.iloc[b], p))
                for i in sorted(set(ins)):
                    m = ins[b] == i
                    ri[(k, i)].append(r2_score(y.iloc[b][m], p[m]))
        print(f"seed {seed} done", flush=True)
    r = {k: np.array(v) for k, v in r.items()}
    for k in arms:
        print(f"{k}: mean R2 {r[k].mean():.4f}")
        if os.environ.get("PRINT_R2"):
            print(f"R2 {k} seeds {','.join(map(str, C.SEEDS))} " + " ".join(f"{x:.5f}" for x in r[k]))
            for i in sorted(set(ins)):
                print(f"R2 {k}@{i} seeds {','.join(map(str, C.SEEDS))} " + " ".join(f"{x:.5f}" for x in ri[(k, i)]))
    for k in arms:
        if k != "base":
            C.summarize(k + " vs base |", r[k] - r["base"])
    if os.environ.get("SEGMENTS"):
        sm = pd.read_csv(d + "train_student_metadata.csv").set_index("subject_id").reindex(f0.index)
        for k in arms:
            oof = np.zeros(len(y))
            for a, b in GroupKFold(5).split(f0, y, sm.school_id):
                fa, fb = arm_tables(k, v4, X, y, a, b)
                oof[b] = A.v3(fa, y.iloc[a], fb)
            print(f"{k}: school-grouped R2 {r2_score(y, oof):.4f}", flush=True)


if __name__ == "__main__":
    main()
