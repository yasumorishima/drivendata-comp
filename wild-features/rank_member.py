"""Private #54: learn the outcome on a rank-based normal scale (m6 columns, four learners), so that the few students with
very large gains do not dominate the fit.

z = normal score of the rank among the training outcomes. A prediction zh is turned back into the expected outcome under
z = zh + normal noise, whose sd is the error of an inner 5-fold Ridge on the
training students, and the training quantiles as the way back. Nothing is tuned.

  python wild-features/rank_member.py <data_dir> <forced_dir> <seed> <out_dir>
  python wild-features/rank_member.py report <shrunk_dir> <ans_fold_dir> <separate_dir> <out_dir> [seeds]
Saved predictions are per student: they stay outside the repo. Prints aggregates only.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.model_selection import KFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline as B  # noqa: E402
import compare_item as I  # noqa: E402
import compare_tfm as T  # noqa: E402
import misfit as M  # noqa: E402
import pool  # noqa: E402

E = norm.ppf((np.arange(200) + 0.5) / 200)


def scaled(fa, ya, fb):
    z = pd.Series(norm.ppf((ya.rank() - 0.5) / len(ya)), index=ya.index)
    h = np.zeros(len(z))  # inner predictions: how much of z the columns explain (training students only)
    for a, b in KFold(5, shuffle=True, random_state=0).split(fa):
        h[b] = B.fit_predict(fa.iloc[a], z.iloc[a], fa.iloc[b])
    sd = np.sqrt(np.mean((z.to_numpy() - h) ** 2))
    zs, ys = np.sort(z.to_numpy()), np.sort(ya.to_numpy())
    return {m: np.interp(np.asarray(v)[:, None] + sd * E, zs, ys).mean(axis=1) for m, v in T.predict(fa, z, fb).items()}


def main():
    d, fd, s, out = sys.argv[1].rstrip("/") + "/", sys.argv[2].rstrip("/") + "/", int(sys.argv[3]), sys.argv[4]
    f = pool.tables(d, fd, None, "v5")
    y = pd.read_csv(d + "train_labels.csv").set_index("subject_id").outcome_score.reindex(f.index).astype(float)
    X = I.item_rows(d, "train")[0].reindex(f.index).fillna(0)
    c = pd.read_csv(d + "train_clip_metadata.csv")
    c = c[c.item_score.notna() & (c.task == "blending")]
    P = c.pivot_table(index="subject_id", columns="expected_text", values="item_score").reindex(f.index)
    o = pd.DataFrame({"fold": 0, "y": y, "ridge": 0.0, "tabpfn": 0.0, "icl": 0.0, "dpt": 0.0}, index=f.index)
    for i, (a, b) in enumerate(KFold(5, shuffle=True, random_state=s).split(X)):
        ia, ib = f.index[a], f.index[b]
        ca, cb = I.item_cols("item1", X, y, ia, ib)
        z = M.shrunk(P, ia, f.ktea3)[0]
        fa, fb, ya = f.loc[ia].join(ca).join(z), f.loc[ib].join(cb).join(z), y[ia]
        o.loc[ib, "fold"] = i
        for n, v in scaled(fa, ya, fb).items():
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
        print(f"seed {s} corr of t6 with v22 {np.corrcoef(q, v22)[0, 1]:.4f}, v7 {np.corrcoef(q, v7)[0, 1]:.4f}")
        for name, old, new in (("swap m6 for t6 - v22", v22, v22 + (q - m6) / 4), ("v22+t6 - v22", v22, (4 * v22 + q) / 5), ("t6 - m6", m6, q)):
            for i in range(5):
                for g, k in (("all", o.ktea3 >= 0), ("ktea3", o.ktea3 == 1), ("wj4", o.ktea3 == 0)):
                    k = k & (o.fold == i)
                    v = ((o.y[k] - o.y[k].mean()) ** 2).sum()
                    r.setdefault(name, {}).setdefault(g, []).append([1 - ((o.y - p)[k] ** 2).sum() / v for p in (old, new)])
    for k in r:
        M.show(r[k], k)


if __name__ == "__main__":
    {"report": report}.get(sys.argv[1], main)()
