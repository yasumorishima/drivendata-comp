"""Private #85, screen only: does any product of two v5 columns follow the errors of the #79 reference?
  python wild-features/pair_screen.py <data_dir> <forced_dir> <work_dir>      (out-of-fold seeds 12-20; aggregates only)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kumo_member as K  # noqa: E402
import pool  # noqa: E402


def unit(v):
    v = v - v.mean(0)
    return v / np.sqrt((v ** 2).sum(0))


def main():
    d, fd, w = sys.argv[1].rstrip("/") + "/", sys.argv[2].rstrip("/") + "/", sys.argv[3]
    f = pool.tables(d, fd, None, "v5")
    E, P = [], []
    for s in range(12, 21):
        y, k3, _, ref, (k,) = K.arms(w, s, ["kumo"])
        assert (f.ktea3.to_numpy() == 1).tolist() == k3.tolist()
        p = np.where(k3, k, ref)
        E.append(y - p), P.append(p)
    e, p = np.mean(E, 0), np.mean(P, 0)
    rng = np.random.default_rng(0)
    for g, j in (("ktea3 (main)", k3), ("wj4", ~k3)):
        x = f[j].fillna(f[j].median())
        x = x[[c for c in x if x[c].nunique() > 5]].rank(pct=True) * 2 - 1
        n, v, one = list(x), x.to_numpy(), np.ones(j.sum())
        names, Z = [], []
        for a in range(len(n)):
            for b in range(a + 1, len(n)):
                A = np.c_[one, v[:, a], v[:, b], p[j]]
                z = v[:, a] * v[:, b]
                h = z - A @ np.linalg.lstsq(A, z, rcond=None)[0]
                if h.std() > 1e-3:
                    names.append((n[a], n[b])), Z.append(h)
        Z = unit(np.array(Z).T)
        r = unit((e[j] - np.polyval(np.polyfit(p[j], e[j], 1), p[j]))[:, None])[:, 0]
        q = Z.T @ r
        top = np.array([np.abs(Z.T @ rng.permutation(r)).max() for _ in range(2000)])
        o = np.argsort(-np.abs(q))[:5]
        print(f"{g}: n {j.sum()}, {len(n)} columns, {len(names)} pairs; largest |corr| {abs(q[o[0]]):.3f}, chance median {np.median(top):.3f}, "
              f"90% point {np.quantile(top, .9):.3f}, p {(top >= abs(q[o[0]])).mean():.3f}; mean square of corr {np.mean(q ** 2) * (j.sum() - 1):.2f} (chance 1)")
        for i in o:
            print(f"   {q[i]:+.3f} {names[i][0]} x {names[i][1]}")


main()
