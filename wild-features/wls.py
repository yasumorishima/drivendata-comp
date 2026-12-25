"""Private #37: Ridge with down-weighted students where v7 misses by more (weights = 1 / fitted variance).

First pass: inner 5-fold Ridge predictions on the training students; squared residuals regressed on the prediction
(a line, floored at 0.25 x the overall variance); second pass: Ridge with those weights. No sweep.
Other learners' out-of-fold predictions come from pool_ans.py (same folds). Prints aggregates only.
  python wild-features/wls.py <data_dir> <forced_dir> <ans_dir> [seeds, e.g. 0,1,2]
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import KFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline as B  # noqa: E402
import compare_item as I  # noqa: E402
import pool  # noqa: E402

L = ["ridge", "tabpfn", "icl", "dpt"]


def weights(fa, ya):
    p = np.zeros(len(ya))
    for a, b in KFold(5, shuffle=True, random_state=0).split(fa):
        p[b] = B.fit_predict(fa.iloc[a], ya.iloc[a], fa.iloc[b])
    e = (ya.to_numpy() - p) ** 2
    k, c = np.polyfit(p, e, 1)
    w = 1 / np.maximum(k * p + c, 0.25 * e.mean())
    return w / w.mean()


def wls(fa, ya, fb):
    med, m = fa.median(), B.model()
    m.fit(fa.fillna(med), ya, **{f"{m.steps[-1][0]}__sample_weight": weights(fa, ya)})
    return m.predict(fb.fillna(med))


def main():
    d, fd, ad = (x.rstrip("/") + "/" for x in sys.argv[1:4])
    seeds = [int(s) for s in (sys.argv[4] if len(sys.argv) > 4 else "0,1,2").split(",")]
    f = pool.tables(d, fd, None, "v5")
    X, _ = I.item_rows(d, "train")
    X = X.reindex(f.index).fillna(0)
    y = pd.read_csv(d + "train_labels.csv").set_index("subject_id").outcome_score.reindex(f.index)
    r = {}
    for s in seeds:
        o = pd.read_parquet(f"{ad}{s}.parquet").reindex(f.index)
        for a, b in KFold(5, shuffle=True, random_state=s).split(X):
            assert o.fold.iloc[b].nunique() == 1
            ca, cb = I.item_cols("item1", X, y, f.index[a], f.index[b])
            fa, fb = f.iloc[a].join(ca), f.iloc[b].join(cb)
            old = o[[f"v5:{m}" for m in L]].iloc[b].to_numpy()
            assert np.allclose(B.fit_predict(fa, y.iloc[a], fb), old[:, 0], atol=1e-3)  # same arm as in the pool
            new = old.copy()
            new[:, 0] = wls(fa, y.iloc[a], fb)
            t, kt = y.iloc[b].to_numpy(), f.ktea3.iloc[b].to_numpy()
            for n, g in (("all", kt == kt), ("ktea3", kt == 1), ("wj4", kt == 0)):
                v = ((t[g] - t[g].mean()) ** 2).sum()
                for k, i in (("avg", slice(None)), ("ridge", slice(0, 1))):
                    x = [1 - ((t[g] - q[g][:, i].mean(axis=1)) ** 2).sum() / v for q in (old, new)]
                    r.setdefault((k, n), []).append(x)
    for (k, n), x in r.items():
        x = np.array(x)
        e = x[:, 1] - x[:, 0]
        se = e.std(ddof=1) / len(e) ** 0.5
        h = stats.t.ppf(0.95, len(e) - 1) * se
        print(f"{k:5s} {n:5s} base {x[:, 0].mean():.4f} diff {e.mean():+.4f} [{e.mean() - h:+.4f}, {e.mean() + h:+.4f}] "
              f"p {stats.t.sf(e.mean() / se, len(e) - 1):.4f} wins {(e > 0).sum()}/{len(e)}")


if __name__ == "__main__":
    main()
