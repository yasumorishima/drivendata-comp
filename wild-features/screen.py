"""Quick screen of a clip-level score before spending a CV run on it (about 5 seconds, local).

For the student mean of each score: split-half reliability (is it a stable trait?), correlation with the outcome,
with the out-of-fold prediction of v5 (Ridge half only) and with its residual (is anything left for it to explain?).
The rank correlation next to it shows whether a few students carry the value. Tasks are also split by instrument.
Use it to drop ideas only: a score whose residual correlation is inside the null band has little to add. A large value is
not evidence of a gain; that still needs the 15-pair CV.
  python wild-features/screen.py <data_dir> <forced_dir> <clip_scores.parquet> col [col ...]
<clip_scores.parquet> has filename + the columns. Prints aggregates only.
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline as B  # noqa: E402
import compare_add as A  # noqa: E402
import compare_item as I  # noqa: E402

DEL = ["f_post_deletion", "f_gap_deletion"]


def oof(d, fd, seeds=(0, 1, 2)):
    f0, _ = B.table(d, "train")
    y = pd.read_csv(d + "train_labels.csv").set_index("subject_id").outcome_score.reindex(f0.index).astype(float)
    v4 = f0.join(A.forced_table(d, fd, "train")[0][DEL])
    X = I.item_rows(d, "train")[0].reindex(f0.index).fillna(0)
    ps = []
    for s in seeds:
        for a, b in KFold(5, shuffle=True, random_state=s).split(y):
            ca, cb = I.ridge_col(X, y, y.index[a], y.index[b], list(X.columns), "item_all")
            ps.append(pd.Series(B.fit_predict(v4.iloc[a].join(ca), y.iloc[a], v4.iloc[b].join(cb)), index=y.index[b]))
    return y, pd.concat(ps).groupby(level=0).mean().reindex(y.index)


def report(name, z, y, p, rng):
    """z: subject_id, q (one row per clip)."""
    z = z[z.q.notna()]
    m = z.groupby("subject_id").q.mean().reindex(y.index)
    k = m.notna()
    r = []
    for _ in range(20):
        h = z.groupby(["subject_id", rng.integers(0, 2, len(z))]).q.mean().unstack().dropna().corr().iloc[0, 1]
        r.append(2 * h / (1 + h))
    c = [np.corrcoef(m[k], v[k])[0, 1] for v in (y, p, y - p)]
    rho = m[k].corr((y - p)[k], method="spearman")
    print(f"{name:34s} n {k.sum():3d} reliability {np.mean(r):.2f} r(y) {c[0]:+.3f} r(v5 pred) {c[1]:+.3f} "
          f"r(v5 resid) {c[2]:+.3f} rank {rho:+.3f} (null sd {k.sum() ** -.5:.3f})")


def main():
    d, fd = (x.rstrip("/") + "/" for x in sys.argv[1:3])
    c = pd.read_csv(d + "train_clip_metadata.csv")
    a = pd.read_parquet(sys.argv[3])
    assert a.filename.is_unique
    x = c.merge(a[["filename", *sys.argv[4:]]], on="filename").replace([np.inf, -np.inf], np.nan)
    assert len(x) == len(c), "clips missing"
    y, p = oof(d, fd)
    rng = np.random.default_rng(0)
    ins = B.table(d, "train")[0].ktea3
    for v in sys.argv[4:]:
        z = x.rename(columns={v: "q"})
        report(v, z, y, p, rng)
        for t in B.TASKS:
            report(f"{v} {t}", z[z.task == t], y, p, rng)
            for i, g in z[z.task == t].groupby(z.subject_id.map(ins)):
                report(f"  {'ktea3' if i else 'wj4'}", g, y, p, rng)


if __name__ == "__main__":
    main()
