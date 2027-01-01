"""Private #53: does v22 (equal average of 15 predictions) shrink too much? A line fitted on the other folds' out-of-fold
predictions stretches the predictions around their mean: one slope for all (main), or one per instrument (shown only).

  python wild-features/calibrate.py <shrunk_dir> <ans_fold_dir> <separate_dir> [seeds]
Prints aggregates only.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import misfit as M  # noqa: E402


def slope(v, o, t):
    """Slope of the outcome on the prediction, both centred within each fold (an intercept fitted on the other folds would
    add the fold-to-fold swing of the mean a second time and always lose in CV)."""
    c = lambda x: x[t] - x[t].groupby(o.fold[t]).transform("mean")  # noqa: E731
    return (c(v) * c(o.y)).sum() / (c(v) ** 2).sum(), v[t].mean()


def main():
    r, sl = {}, []
    for s in [int(x) for x in (sys.argv[4] if len(sys.argv) > 4 else "6,7,8").split(",")]:
        o, n, e = (pd.read_parquet(f"{sys.argv[k]}/{s}.parquet") for k in (1, 2, 3))
        o.index = n.index
        e = e.reindex(n.index)
        for w in (n, e):
            assert (o.fold == w.fold).all() and (o.y == w.y).all()
        v5, m6 = (o[[f"{c}:{m}" for m in M.L]].mean(axis=1) for c in ("v5", "shr"))
        v = (v5 + n[["ridge", "tabpfn", "icl"]].mean(axis=1) + m6 + e[M.L].mean(axis=1)) / 4
        one, per = v.copy(), v.copy()
        for i in range(5):
            t, q = o.fold != i, o.fold == i
            b, m = slope(v, o, t)
            one[q] = m + b * (v[q] - m)
            sl.append(b)
            for g in (0, 1):
                b, m = slope(v, o, t & (o.ktea3 == g))
                per[q & (o.ktea3 == g)] = m + b * (v[q & (o.ktea3 == g)] - m)
        for name, new in (("one line", one), ("per instrument", per)):
            for i in range(5):
                for g, k in (("all", o.ktea3 >= 0), ("ktea3", o.ktea3 == 1), ("wj4", o.ktea3 == 0)):
                    k = k & (o.fold == i)
                    u = ((o.y[k] - o.y[k].mean()) ** 2).sum()
                    r.setdefault(name, {}).setdefault(g, []).append([1 - ((o.y - p)[k] ** 2).sum() / u for p in (v, new)])
    print(f"slope mean {np.mean(sl):.3f}, range {min(sl):.3f} to {max(sl):.3f}")
    for k in r:
        M.show(r[k], k)


if __name__ == "__main__":
    main()
