"""Private #44: equal-weight averages of saved out-of-fold predictions: v7, the v4a three-learner mean, the m5 mean.

  python wild-features/blend.py <ans_dir> <misfit_dir>      # prints aggregates only
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import misfit as M  # noqa: E402

for seeds in ((0, 1, 2), (3, 4, 5)):
    r, cor = {}, []
    for s in seeds:
        o = pd.read_parquet(f"{sys.argv[1]}/{s}.parquet")
        m = pd.read_parquet(f"{sys.argv[2]}/{s}.parquet").reindex(o.index)
        assert (o.fold == m.fold).all() and m.notna().all().all()
        v7 = o[[f"v5:{x}" for x in M.L]].mean(axis=1)
        v4a = o[[f"v4a:{x}" for x in ("ridge", "tabpfn", "icl")]].mean(axis=1)
        m5 = m[M.L].mean(axis=1)
        for name, q in (("A", (v7 + v4a) / 2), ("B", (v7 + v4a + m5) / 3)):
            cor.append((name, np.corrcoef(q, v7)[0, 1], np.corrcoef(q, v4a)[0, 1]))
            for i in range(5):
                for g, k in (("all", o.ktea3 >= 0), ("ktea3", o.ktea3 == 1), ("wj4", o.ktea3 == 0)):
                    k = k & (o.fold == i)
                    v = ((o.y[k] - o.y[k].mean()) ** 2).sum()
                    r.setdefault(name, {}).setdefault(g, []).append([1 - ((o.y - p)[k] ** 2).sum() / v for p in (v7, q)])
    print("seeds", seeds)
    print(pd.DataFrame(cor, columns=["arm", "corr v7", "corr v4a"]).groupby("arm").mean().round(4).to_string())
    for n in r:
        M.show(r[n], n)
