"""Private #35: learn from outcomes with the unexplained school differences taken out.

School is known for train students only, so it is never an input. On the training students of each fold: inner 5-fold Ridge
residuals -> random school effect (variance by the method of moments, shrunk by school size) -> subtracted from the
outcome before the four learners of v7 are fitted (v5 columns). Scores always use the original outcome.
  python wild-features/school_adj.py <data_dir> <forced_dir> <kid_dir> <seed> <out.parquet>
  python wild-features/school_adj.py report <out.parquet> ...
The outputs hold predictions per student: they stay outside the repo. Prints aggregates only.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import KFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
L = ["ridge", "tabpfn", "icl", "dpt"]


def school_effect(res, school):
    """Shrunken school means of the residuals (one-way random effects, unbalanced method of moments)."""
    g = res.groupby(school)
    n, m = g.size(), g.mean()
    N, k = n.sum(), len(n)
    within = ((res - school.map(m)) ** 2).sum() / (N - k)
    between = (n * (m - res.mean()) ** 2).sum() / (k - 1)
    var = max(0.0, (between - within) / ((N - (n ** 2).sum() / N) / (k - 1)))
    u = (m - res.mean()) * n * var / (n * var + within)
    return school.map(u), var, within


def main():
    import baseline as B
    import compare_item as I
    import compare_tfm as T
    import pool
    d, fd, kd = (x.rstrip("/") + "/" for x in sys.argv[1:4])
    seed = int(sys.argv[4])
    f = pool.tables(d, fd, kd, "v5")
    y = pd.read_csv(d + "train_labels.csv").set_index("subject_id").outcome_score.reindex(f.index).astype(float)
    g = pd.read_csv(d + "train_student_metadata.csv").set_index("subject_id").school_id.reindex(f.index)
    assert g.notna().all()
    X = I.item_rows(d, "train")[0].reindex(f.index).fillna(0)
    o = pd.DataFrame({"seed": seed, "fold": 0, "y": y, "ktea3": f.ktea3}, index=f.index)
    for i, (a, b) in enumerate(KFold(5, shuffle=True, random_state=seed).split(X)):
        ia, ib = f.index[a], f.index[b]
        res = pd.Series(0.0, index=ia)
        for p, q in KFold(5, shuffle=True, random_state=100 + seed).split(ia):
            ca, cb = I.item_cols("item1", X, y, ia[p], ia[q])
            res[ia[q]] = y[ia[q]] - B.fit_predict(f.loc[ia[p]].join(ca), y[ia[p]], f.loc[ia[q]].join(cb))
        u, var, within = school_effect(res, g[ia])
        o.loc[ib, "fold"] = i
        print(f"seed {seed} fold {i}: school sd {var ** .5:.2f}, within sd {within ** .5:.2f}, sd removed {u.std():.2f}", flush=True)
        for arm, t in (("base", y), ("school", y.where(~y.index.isin(ia), y - u.reindex(y.index)))):
            ca, cb = I.item_cols("item1", X, t, ia, ib)
            for k, v in T.predict(f.loc[ia].join(ca), t[ia], f.loc[ib].join(cb)).items():
                if k in L:
                    o.loc[ib, f"{arm}:{k}"] = np.asarray(v)
    assert o.notna().all().all()
    o.reset_index(drop=True).to_parquet(sys.argv[5])


def report():
    o = pd.concat([pd.read_parquet(p) for p in sys.argv[2:]])
    for name, ls in [("all four", L), *((k, [k]) for k in L)]:
        for seg, z in (("all", o), ("ktea3", o[o.ktea3 == 1]), ("wj4", o[o.ktea3 == 0])):
            r = {m: np.array([1 - ((q.y - q[[f"{m}:{k}" for k in ls]].mean(axis=1)) ** 2).sum() / ((q.y - q.y.mean()) ** 2).sum()
                              for _, q in z.groupby(["seed", "fold"])]) for m in ("base", "school")}
            e = r["school"] - r["base"]
            n = len(e)
            se = e.std(ddof=1) / n ** .5
            h = stats.t.ppf(.95, n - 1) * se
            print(f"{name:9s}{seg:6s} base {r['base'].mean():.4f} diff {e.mean():+.4f} [{e.mean() - h:+.4f}, {e.mean() + h:+.4f}] "
                  f"p {stats.t.sf(e.mean() / se, n - 1):.3f} {(e > 0).sum()}/{n}")


if __name__ == "__main__":
    report() if sys.argv[1] == "report" else main()
