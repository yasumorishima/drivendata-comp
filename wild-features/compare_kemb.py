"""Private #30: learn the outcome directly from the children's speech model's hidden states (kid_emb.py), on top of v7.

Student vector = mean over their clips, one per layer (6, 12, 18, 24). Per layer a Ridge maps it to the outcome, fit on the
training students of the fold only; the training students' own values come from an inner 5-fold split by student (as the
item column of v5). The four layers' predictions are averaged into ONE column.
Arms (same run, same folds; learners of v7 = Ridge, TabPFN v2, TabICL v2, TabDPT, equal average):
  base = v7
  adj  = v7 + column from clip vectors minus the train mean of clips with the same item and score, pulled to the task x
         score mean with the weight of 10 clips (main: what is left beyond which items were given and how they were scored)
  raw  = v7 + column from the clip vectors as they are
The item means use inputs of all training clips (no outcome). RANDOM=1 replaces the vectors by noise (sanity check).
  [SEEDS=0 ARMS=base,adj,raw SEGMENTS=1 FAST=1] python wild-features/compare_kemb.py <data_dir> <forced_dir> <emb_dir>
FAST=1 uses Ridge alone (a local look). Prints aggregates only.
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline as B  # noqa: E402
import compare as C  # noqa: E402
import compare_add as A  # noqa: E402
import compare_item as I  # noqa: E402
import compare_tfm as T  # noqa: E402

DIM, ALPHAS = 1024, np.logspace(1, 6, 11)


def load(d, ed, part):
    c = pd.read_csv(f"{d}{part}_clip_metadata.csv")[["filename", "subject_id", "task", "expected_text", "item_score"]]
    e = pd.read_parquet(f"{ed}{part}.parquet").set_index("filename")
    assert e.index.is_unique and set(e.index) == set(c.filename), "clips missing"
    v = e.reindex(c.filename).to_numpy(np.float32)
    ok = np.isfinite(v).all(1)
    print(f"{part}: clips {len(c)}, without a vector {int((~ok).sum())}", flush=True)
    return c[ok].reset_index(drop=True), v[ok]


def centre(ctr, vtr, cx, vx):
    """vx minus the train mean of the same item x score (shrunk to task x score). Unscored clips form their own score."""
    key = lambda c, item: (c.task + "|" + c.item_score.fillna(-1).astype(int).astype(str)  # noqa: E731
                           + ("|" + c.expected_text if item else ""))
    k0, u0 = pd.factorize(key(ctr, False))
    k1, u1 = pd.factorize(key(ctr, True))
    m0 = np.stack([vtr[k0 == i].mean(0) for i in range(len(u0))])
    s1, n1 = np.zeros((len(u1), vtr.shape[1]), np.float64), np.bincount(k1)
    np.add.at(s1, k1, vtr)
    parent = np.zeros(len(u1), int)
    parent[k1] = k0
    m1 = (s1 + 10 * m0[parent]) / (n1 + 10)[:, None]
    i1, i0 = pd.Index(u1).get_indexer(key(cx, True)), pd.Index(u0).get_indexer(key(cx, False))
    assert (i0 >= 0).all()
    return vx - np.where((i1 >= 0)[:, None], m1[i1], m0[i0]).astype(np.float32)


def students(c, v, index):
    k = index.get_indexer(c.subject_id)
    s = np.zeros((len(index), v.shape[1]))
    np.add.at(s, k, v)
    n = np.bincount(k, minlength=len(index))
    assert (n > 0).all()
    return s / n[:, None]


def fit(M, y):
    ms = [make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS)).fit(M[:, i:i + DIM], y)
          for i in range(0, M.shape[1], DIM)]
    return lambda Z: np.mean([m.predict(Z[:, j * DIM:(j + 1) * DIM]) for j, m in enumerate(ms)], axis=0)


def column(M, y, a, b):
    ca = np.zeros(len(a))
    for i, j in KFold(5, shuffle=True, random_state=0).split(a):
        ca[j] = fit(M[a[i]], y[a[i]])(M[a[j]])
    return ca, fit(M[a], y[a])(M[b])


def main():
    d, fd, ed = (x.rstrip("/") + "/" for x in sys.argv[1:4])
    f0, _ = B.table(d, "train")
    y = pd.read_csv(d + "train_labels.csv").set_index("subject_id").outcome_score.reindex(f0.index)
    v4 = f0.join(A.forced_table(d, fd, "train")[0][["f_post_deletion", "f_gap_deletion"]])
    X, _ = I.item_rows(d, "train")
    X = X.reindex(f0.index).fillna(0)
    sm = pd.read_csv(d + "train_student_metadata.csv").set_index("subject_id").reindex(f0.index)
    c, v = load(d, ed, "train")
    if os.environ.get("RANDOM"):
        v = np.random.default_rng(0).normal(size=v.shape).astype(np.float32)
    arms = os.environ.get("ARMS", "base,adj,raw").split(",")
    M = {"adj": lambda: students(c, centre(c, v, c, v), f0.index), "raw": lambda: students(c, v, f0.index)}
    M = {k: M[k]() for k in arms if k != "base"}
    yy = y.to_numpy(float)

    def predict(k, a, b):
        ca, cb = I.item_cols("item1", X, y, v4.index[a], v4.index[b])
        fa, fb = v4.iloc[a].join(ca), v4.iloc[b].join(cb)
        r = None
        if k != "base":
            pa, pb = column(M[k], yy, a, b)
            fa, fb, r = fa.assign(kid_emb=pa), fb.assign(kid_emb=pb), pb
        if os.environ.get("FAST"):
            return B.fit_predict(fa, y.iloc[a], fb), r
        return np.mean(list(T.predict(fa, y.iloc[a], fb).values()), axis=0), r

    ins = sm.instrument.to_numpy()
    vs = sorted(set(ins))
    r, rs, alone = {k: [] for k in arms}, {(k, z): [] for k in arms for z in vs}, {k: [] for k in M}
    for seed in C.SEEDS:
        for a, b in KFold(5, shuffle=True, random_state=seed).split(X):
            for k in arms:
                p, q = predict(k, a, b)
                r[k].append(r2_score(yy[b], p))
                if q is not None:
                    alone[k].append(r2_score(yy[b], q))
                for z in vs:
                    m = ins[b] == z
                    rs[(k, z)].append(r2_score(yy[b][m], p[m]))
        print(f"seed {seed} done", flush=True)
    sd = ",".join(map(str, C.SEEDS))
    for k in arms:
        print(f"{k}: mean R2 {np.mean(r[k]):.4f}" + (f"; the column alone {np.mean(alone[k]):.4f}" if k in alone else ""))
        print(f"R2 {k} seeds {sd} " + " ".join(f"{x:.5f}" for x in r[k]))
        for z in vs:
            print(f"R2 {k}@ins={z} seeds {sd} " + " ".join(f"{x:.5f}" for x in rs[(k, z)]))
        if k != "base" and "base" in r:
            C.summarize(k + " vs base |", np.array(r[k]) - np.array(r["base"]))
    if os.environ.get("SEGMENTS"):
        for k in arms:
            oof, col = np.zeros(len(yy)), np.zeros(len(yy))
            for a, b in GroupKFold(5).split(f0, y, sm.school_id):
                oof[b], q = predict(k, a, b)
                col[b] = q if q is not None else 0
            print(f"{k}: school-grouped R2 {r2_score(yy, oof):.4f}"
                  + (f"; the column alone {r2_score(yy, col):.4f}" if k != "base" else ""), flush=True)


if __name__ == "__main__":
    main()
