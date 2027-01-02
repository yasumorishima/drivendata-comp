"""Private #64: train on outcomes clipped at the training 2% and 98% points, so that a few extreme students pull less.

The shift of the training mean caused by clipping is added back. Scored on the outcomes as they are. m6 columns, the four
learners of v7; the arm without clipping is the saved run of misfit.py shrunk (same seeds and folds).
  python wild-features/clip_target.py <data_dir> <forced_dir> <seed> <out_dir>
  python wild-features/clip_target.py report <work_dir> <out_dir> [seeds]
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
import twin_member as W  # noqa: E402


def clip(ya):
    c = ya.clip(*ya.quantile([.02, .98]))
    return c, float(ya.mean() - c.mean())


def main():
    import compare_tfm as T
    d, fd, s, out = sys.argv[1].rstrip("/") + "/", sys.argv[2].rstrip("/") + "/", int(sys.argv[3]), sys.argv[4]
    f = pool.tables(d, fd, None, "v5")
    y = pd.read_csv(d + "train_labels.csv").set_index("subject_id").outcome_score.reindex(f.index).astype(float)
    X = I.item_rows(d, "train")[0].reindex(f.index).fillna(0)
    c = pd.read_csv(d + "train_clip_metadata.csv")
    c = c[c.item_score.notna() & (c.task == "blending")]
    P = c.pivot_table(index="subject_id", columns="expected_text", values="item_score").reindex(f.index)
    o = pd.DataFrame({"fold": 0, "y": y, **{m: 0.0 for m in M.L}}, index=f.index)
    for i, (a, b) in enumerate(KFold(5, shuffle=True, random_state=s).split(X)):
        ia, ib = f.index[a], f.index[b]
        yc, shift = clip(y[ia])
        u = pd.Series(np.nan, index=f.index)
        u[ia] = yc  # held-out outcomes stay missing: nothing below can use them
        ca, cb = I.item_cols("item1", X, u, ia, ib)
        h = f.join(pd.concat([ca, cb])).join(M.shrunk(P, ia, f.ktea3)[0])
        o.loc[ib, "fold"] = i
        for m, v in T.predict(h.loc[ia], yc, h.loc[ib]).items():
            o.loc[ib, m] = v + shift
        print(f"seed {s} fold {i} columns {h.shape[1]} clipped {int((yc != y[ia]).sum())} shift/sd {shift / y[ia].std():+.3f}", flush=True)
    o.to_parquet(f"{out}/{s}.parquet")


def report():
    r, top = {}, []
    for s in [int(x) for x in (sys.argv[4] if len(sys.argv) > 4 else "12,13,14").split(",")]:
        o, _, ref = W.v26(sys.argv[2], s)
        t = pd.read_parquet(f"{sys.argv[3]}/{s}.parquet").reindex(o.index)
        assert (t.fold == o.fold).all() and (t.y == o.y).all()
        k3 = o.ktea3 == 1
        old, new = o[[f"shr:{m}" for m in M.L]].mean(axis=1), t[M.L].mean(axis=1)
        k = k3 & (ref >= ref[k3].quantile(.8))
        top.append(((o.y - new)[k] ** 2).sum() / ((o.y - old)[k] ** 2).sum() - 1)
        for name, p, q in (("m6 clipped - m6", old, new), *((m, o[f"shr:{m}"], t[m]) for m in M.L)):
            for i in range(5):
                for g, j in (("all", o.ktea3 >= 0), ("ktea3", k3), ("wj4", ~k3)):
                    j = j & (o.fold == i)
                    v = ((o.y[j] - o.y[j].mean()) ** 2).sum()
                    r.setdefault(name, {}).setdefault(g, []).append([1 - ((o.y - z)[j] ** 2).sum() / v for z in (p, q)])
    for k in r:
        M.show(r[k], k)
    print("loss of the top predicted fifth of ktea3, change per seed:", [f"{x:+.1%}" for x in top])


if __name__ == "__main__":
    {"report": report}.get(sys.argv[1], main)()
