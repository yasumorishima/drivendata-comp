"""Private #84, screen only: is the shape of Kumo's predicted distribution related to the errors of the #79 reference?
  KUMO=<dir> python wild-features/kumo_dist.py <data_dir> <forced_dir> <seed> <out_dir>
  python wild-features/kumo_dist.py report <work_dir>        (reads <work_dir>/kumodist, seeds 12-14; aggregates only)
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kumo_member as K  # noqa: E402
import nori_member as N  # noqa: E402

C = ["spread", "skew"]


def cv():
    K.DIST = []
    N.NAME, N.fit = "kumo", K.fit
    N.cv()
    p = f"{sys.argv[4]}/{sys.argv[3]}.parquet"
    o = pd.read_parquet(p)
    assert len(K.DIST) == 5
    for i, d in enumerate(K.DIST):  # cv() predicts the held-out students in the order of the table
        o.loc[o.fold == i, C] = d
    o.to_parquet(p)


def rest(v, by):
    return v - np.polyval(np.polyfit(by, v, 1), by)


def report():
    w, e, r, v = sys.argv[2], [], [], []
    for s in (12, 13, 14):
        y, k3, fold, ref, (k,) = K.arms(w, s, ["kumo"])
        t, old = pd.read_parquet(f"{w}/kumodist/{s}.parquet"), pd.read_parquet(f"{w}/kumo/{s}.parquet")
        assert (t.y.to_numpy() == y).all() and (t.fold.to_numpy() == fold).all()
        print(f"seed {s} max diff from the saved kumo predictions {(t.kumo - old.kumo).abs().max():.1e}")
        p = np.where(k3, k, ref)
        e.append(y - p), r.append(p), v.append(t[C].to_numpy())
    e, r, v = np.mean(e, 0), np.mean(r, 0), np.mean(v, 0)
    rng, top = np.random.default_rng(0), k3 & (r >= np.quantile(r[k3], .8))
    for g, j in (("ktea3 (main)", k3), ("wj4", ~k3), ("ktea3 top 20%", top)):
        a = rest(e[j], r[j])
        for i, c in enumerate(C):
            b = rest(v[j, i], r[j])
            q = np.corrcoef(a, b)[0, 1]
            null = np.array([np.corrcoef(a, rng.permutation(b))[0, 1] for _ in range(10000)])
            print(f"{g:14s} n {j.sum():3d} {c:6s} mean {v[j, i].mean():+.2f} corr with the error {q:+.3f} (null sd {null.std():.3f}) "
                  f"two-sided p {(np.abs(null) >= abs(q)).mean():.4f}, rank corr {pd.Series(a).corr(pd.Series(b), method='spearman'):+.3f}")


if __name__ == "__main__":
    report() if sys.argv[1] == "report" else cv()
