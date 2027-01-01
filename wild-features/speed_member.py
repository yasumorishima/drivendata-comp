"""Private #55: how quickly right answers come in the one-word tasks (m6 columns + one column, four learners).

Column: log clip length of right answers in blending and deletion, minus the mean of the same item over right answers of
the training students, averaged per student (0 when there is none). From the metadata only, no audio model needed.

  python wild-features/speed_member.py <data_dir> <forced_dir> <seed> <out_dir>
  python wild-features/speed_member.py report <shrunk_dir> <ans_fold_dir> <separate_dir> <out_dir> [seeds]
Saved predictions are per student: they stay outside the repo. Prints aggregates only.
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_item as I  # noqa: E402
import compare_tfm as T  # noqa: E402
import misfit as M  # noqa: E402
import pool  # noqa: E402


def speed(w, ia, index):
    """w: clip rows of right answers. Item means come from the students ia only."""
    w = w.assign(q=np.log(w.duration_sec))
    key = ["task", "expected_text"]
    ref = w[w.subject_id.isin(ia)].groupby(key).q.mean().rename("ref").reset_index()
    w = w.merge(ref, on=key, how="left")
    return (w.q - w.ref).groupby(w.subject_id).mean().reindex(index).fillna(0).rename("speed").to_frame()


def main():
    d, fd, s, out = sys.argv[1].rstrip("/") + "/", sys.argv[2].rstrip("/") + "/", int(sys.argv[3]), sys.argv[4]
    f = pool.tables(d, fd, None, "v5")
    y = pd.read_csv(d + "train_labels.csv").set_index("subject_id").outcome_score.reindex(f.index).astype(float)
    X = I.item_rows(d, "train")[0].reindex(f.index).fillna(0)
    c = pd.read_csv(d + "train_clip_metadata.csv")
    w = c[(c.item_score == 1) & c.task.isin(["blending", "deletion"])]
    c = c[c.item_score.notna() & (c.task == "blending")]
    P = c.pivot_table(index="subject_id", columns="expected_text", values="item_score").reindex(f.index)
    o = pd.DataFrame({"fold": 0, "y": y, "ridge": 0.0, "tabpfn": 0.0, "icl": 0.0, "dpt": 0.0}, index=f.index)
    for i, (a, b) in enumerate(KFold(5, shuffle=True, random_state=s).split(X)):
        ia, ib = f.index[a], f.index[b]
        ca, cb = I.item_cols("item1", X, y, ia, ib)
        z = M.shrunk(P, ia, f.ktea3)[0].to_frame().join(speed(w, ia, f.index))
        fa, fb, ya = f.loc[ia].join(ca).join(z), f.loc[ib].join(cb).join(z), y[ia]
        o.loc[ib, "fold"] = i
        for n, v in T.predict(fa, ya, fb).items():
            o.loc[ib, n] = v
        print(f"seed {s} fold {i}", flush=True)
    o.to_parquet(f"{out}/{s}.parquet")


def report():
    r = {}
    for s in [int(x) for x in (sys.argv[6] if len(sys.argv) > 6 else "6,7,8").split(",")]:
        o, n, e, h = (pd.read_parquet(f"{sys.argv[k]}/{s}.parquet") for k in (2, 3, 4, 5))
        o.index = n.index
        e, h = e.reindex(n.index), h.reindex(n.index)
        for w in (n, e, h):
            assert (o.fold == w.fold).all() and (o.y == w.y).all()
        v7, m6 = (o[[f"{c}:{m}" for m in M.L]].mean(axis=1) for c in ("v5", "shr"))
        v22 = (v7 + n[["ridge", "tabpfn", "icl"]].mean(axis=1) + m6 + e[M.L].mean(axis=1)) / 4
        q = h[M.L].mean(axis=1)
        print(f"seed {s} corr of d6 with v22 {np.corrcoef(q, v22)[0, 1]:.4f}, v7 {np.corrcoef(q, v7)[0, 1]:.4f}")
        for name, old, new in (("swap m6 for d6 - v22", v22, v22 + (q - m6) / 4), ("v22+d6 - v22", v22, (4 * v22 + q) / 5), ("d6 - m6", m6, q)):
            for i in range(5):
                for g, k in (("all", o.ktea3 >= 0), ("ktea3", o.ktea3 == 1), ("wj4", o.ktea3 == 0)):
                    k = k & (o.fold == i)
                    v = ((o.y[k] - o.y[k].mean()) ** 2).sum()
                    r.setdefault(name, {}).setdefault(g, []).append([1 - ((o.y - p)[k] ** 2).sum() / v for p in (old, new)])
    for k in r:
        M.show(r[k], k)


if __name__ == "__main__":
    {"report": report}.get(sys.argv[1], main)()
