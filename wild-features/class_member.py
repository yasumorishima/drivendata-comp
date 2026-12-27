"""Private #49: the outcome cut into 10 bins, predicted by classifiers, turned back into an expected score (m6 columns).

TabPFN v2 and TabICL v2 classifiers (their own pretrained weights, default settings), equal average, as a 5th member of
v22. Bins are the deciles of the training outcomes; a bin's value is the mean of its training outcomes.

  python wild-features/class_member.py <data_dir> <forced_dir> <seed> <out_dir>
  python wild-features/class_member.py report <shrunk_dir> <ans_fold_dir> <separate_dir> <out_dir> [seeds]
Saved predictions are per student: they stay outside the repo. Prints aggregates only.
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_item as I  # noqa: E402
import misfit as M  # noqa: E402
import pool  # noqa: E402


def binned(fa, ya, fb):
    from tabicl import TabICLClassifier
    from tabpfn import TabPFNClassifier
    z = pd.qcut(ya, 10, labels=False, duplicates="drop").to_numpy()
    val = ya.groupby(z).mean()
    p = {}
    for n, m in (("tabpfn", TabPFNClassifier(device="cpu", random_state=0, ignore_pretraining_limits=True)),
                 ("icl", TabICLClassifier(device="cpu", random_state=0,
                                          checkpoint_version="tabicl-classifier-v2-20260212.ckpt"))):
        m.fit(fa.to_numpy(np.float32), z)
        q = np.asarray(m.predict_proba(fb.to_numpy(np.float32)))
        assert np.allclose(q.sum(axis=1), 1, atol=1e-3)
        p[n] = q @ val.reindex(m.classes_).to_numpy()
    return p


def main():
    d, fd, s, out = sys.argv[1].rstrip("/") + "/", sys.argv[2].rstrip("/") + "/", int(sys.argv[3]), sys.argv[4]
    f = pool.tables(d, fd, None, "v5")
    y = pd.read_csv(d + "train_labels.csv").set_index("subject_id").outcome_score.reindex(f.index).astype(float)
    X = I.item_rows(d, "train")[0].reindex(f.index).fillna(0)
    c = pd.read_csv(d + "train_clip_metadata.csv")
    c = c[c.item_score.notna() & (c.task == "blending")]
    P = c.pivot_table(index="subject_id", columns="expected_text", values="item_score").reindex(f.index)
    o = pd.DataFrame({"fold": 0, "y": y, "tabpfn": 0.0, "icl": 0.0}, index=f.index)
    for i, (a, b) in enumerate(KFold(5, shuffle=True, random_state=s).split(X)):
        ia, ib = f.index[a], f.index[b]
        ca, cb = I.item_cols("item1", X, y, ia, ib)
        z = M.shrunk(P, ia, f.ktea3)[0]
        fa, fb, ya = f.loc[ia].join(ca).join(z), f.loc[ib].join(cb).join(z), y[ia]
        o.loc[ib, "fold"] = i
        for n, v in binned(fa, ya, fb).items():
            o.loc[ib, n] = v
        print(f"seed {s} fold {i}", flush=True)
    o.to_parquet(f"{out}/{s}.parquet")


def report():
    r = {}
    for s in [int(x) for x in (sys.argv[6] if len(sys.argv) > 6 else "6,7,8").split(",")]:
        o, n, e, h = (pd.read_parquet(f"{sys.argv[k]}/{s}.parquet") for k in (2, 3, 4, 5))
        o.index = n.index
        e, h = e.reindex(n.index), h.reindex(n.index)
        assert (o.fold == h.fold).all() and (o.y == h.y).all()
        assert (o.fold == n.fold).all() and (o.fold == e.fold).all() and (o.y == n.y).all() and (o.y == e.y).all()
        v5, m6 = (o[[f"{c}:{m}" for m in M.L]].mean(axis=1) for c in ("v5", "shr"))
        v4a = n[["ridge", "tabpfn", "icl"]].mean(axis=1)
        v22 = (v5 + v4a + m6 + e[M.L].mean(axis=1)) / 4
        c6 = h[["tabpfn", "icl"]].mean(axis=1)
        print(f"seed {s} corr of c6 with v22 {np.corrcoef(c6, v22)[0, 1]:.4f}, m6 {np.corrcoef(c6, m6)[0, 1]:.4f}")
        for name, new in (("v22+c6", (4 * v22 + c6) / 5), ("c6", c6)):
            for i in range(5):
                for g, k in (("all", o.ktea3 >= 0), ("ktea3", o.ktea3 == 1), ("wj4", o.ktea3 == 0)):
                    k = k & (o.fold == i)
                    v = ((o.y[k] - o.y[k].mean()) ** 2).sum()
                    r.setdefault(name, {}).setdefault(g, []).append([1 - ((o.y - p)[k] ** 2).sum() / v for p in (v22, new)])
    for k in r:
        M.show(r[k], k)


if __name__ == "__main__":
    report() if sys.argv[1] == "report" else main()
