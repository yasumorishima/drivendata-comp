"""Private #65: weights of v26's six members learned per instrument on the students outside the scored fold.

Non-negative, sum 1, pulled to equal weights; the pull is chosen by 5 folds inside those students (equal weights included).
  python wild-features/stack_weights.py <work_dir> [seeds]
Prints aggregates only.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from sklearn.model_selection import KFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import misfit as M  # noqa: E402
import twin_member as T  # noqa: E402

LAM = (.01, .1, 1.)
NAMES = ["v5", "v4a", "m6", "s6", "m6:mlp", "s6:mlp1"]


def members(w, s):
    o, _, ref = T.v26(w, s)
    n, e, g, h = (pd.read_parquet(f"{w}/{k}/{s}.parquet").reindex(o.index) for k in ("ansn", "sep", "mlp5", "mlpsep"))
    P = np.c_[o[[f"v5:{m}" for m in M.L]].mean(axis=1), n[["ridge", "tabpfn", "icl"]].mean(axis=1),
              o[[f"shr:{m}" for m in M.L]].mean(axis=1), e[M.L].mean(axis=1), g.mlp, h.mlp]
    assert np.allclose(P.mean(1), ref)
    return o, P


def solve(P, y, lam):
    k, v = P.shape[1], y.var()
    if lam is None:
        return np.full(k, 1 / k)
    A = np.vstack([P / np.sqrt(len(y) * v), np.sqrt(lam) * np.eye(k), 1e3 * np.ones(k)])
    w = nnls(A, np.r_[y / np.sqrt(len(y) * v), np.full(k, np.sqrt(lam) / k), 1e3])[0]
    return w / w.sum()


def weights(P, y):
    err = {lam: 0. for lam in (*LAM, None)}
    for a, b in KFold(5, shuffle=True, random_state=0).split(P):
        m = y[a].mean()
        for lam in err:
            err[lam] += ((y[b] - m - (P[b] - m) @ solve(P[a] - m, y[a] - m, lam)) ** 2).sum()
    lam = min(err, key=err.get)
    m = y.mean()
    return solve(P - m, y - m, lam), lam


def main():
    r, ws, ls = {}, {0: [], 1: []}, []
    for s in [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "12,13,14").split(",")]:
        o, P = members(sys.argv[1], s)
        y, g, fold = o.y.to_numpy(float), o.ktea3.to_numpy(int), o.fold.to_numpy(int)
        ref = P.mean(1)
        for i in range(5):
            te, tr = fold == i, fold != i
            per, one = ref.copy(), P @ weights(P[tr], y[tr])[0]
            for v in (0, 1):
                w, lam = weights(P[tr & (g == v)], y[tr & (g == v)])
                per[g == v] = P[g == v] @ w
                ws[v].append(w)
                ls.append(lam)
            for name, q in (("per instrument - v26", per), ("one set - v26", one)):
                for z, j in (("all", te), ("ktea3", te & (g == 1)), ("wj4", te & (g == 0))):
                    d = ((y[j] - y[j].mean()) ** 2).sum()
                    r.setdefault(name, {}).setdefault(z, []).append([1 - ((y[j] - p[j]) ** 2).sum() / d for p in (ref, q)])
    for k in r:
        M.show(r[k], k)
    for v, n in ((1, "ktea3"), (0, "wj4")):
        print(n, "mean weights", dict(zip(NAMES, np.mean(ws[v], axis=0).round(2).tolist())))
    print("pull chosen:", pd.Series([str(x) for x in ls]).value_counts().to_dict())


if __name__ == "__main__":
    main()
