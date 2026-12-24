"""Candidate pool for daily submissions: every set of learners x every set of columns, on the same folds.

Column sets: v5 (as v5/v7/v9), v8 (v5 + said_ktea3), v3 (v0 columns + item column, no audio).
Learners: ridge, tabpfn, icl, dpt (compare_tfm.py) and gp (Gaussian process, RBF + linear + noise, fit on the training
rows). For each seed all out-of-fold predictions are made once; pool_table() then scores any average of them.
  SEED=0 COLS=v5 python wild-features/pool.py <data_dir> <forced_dir> <kid_dir> <out.parquet>
The output holds predictions per student: it stays outside the repo and is never logged. Prints aggregates only.
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, DotProduct, WhiteKernel
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline as B  # noqa: E402
import compare_add as A  # noqa: E402
import compare_item as I  # noqa: E402
import compare_kid as K  # noqa: E402
import compare_said as D  # noqa: E402
import compare_tfm as T  # noqa: E402


def gp(ftr, y, fte):
    med, m, s = ftr.median(), y.mean(), y.std()
    k = ConstantKernel(0.3) * RBF(6.0, (1.0, 100.0)) + ConstantKernel(0.01, (1e-6, 10)) * DotProduct(1.0) + WhiteKernel(0.8)
    g = make_pipeline(StandardScaler(), GaussianProcessRegressor(k, random_state=0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g.fit(ftr.fillna(med), (y - m) / s)
    return g.predict(fte.fillna(med)) * s + m


def tables(d, fd, kd, cols):
    f0, _ = B.table(d, "train")
    if cols == "v3":
        return f0
    v4 = f0.join(A.forced_table(d, fd, "train")[0][K.DEL])
    if cols == "v5":
        return v4
    x, _ = K.clips(d, kd, "train")
    return v4.join(D.ktea_only(D.said(x, x, f0.index)[0], f0.ktea3))


def main():
    d, fd, kd = (x.rstrip("/") + "/" for x in sys.argv[1:4])
    seed, cols = int(os.environ.get("SEED", "0")), os.environ.get("COLS", "v5")
    f = tables(d, fd, kd, cols)
    y = pd.read_csv(d + "train_labels.csv").set_index("subject_id").outcome_score.reindex(f.index)
    X, _ = I.item_rows(d, "train")
    X = X.reindex(f.index).fillna(0)
    use = os.environ.get("LEARNERS", "ridge,tabpfn,icl,dpt,gp").split(",")
    o = pd.DataFrame(index=f.index, columns=use, dtype=float)
    fold = np.zeros(len(f), int)
    for i, (a, b) in enumerate(KFold(5, shuffle=True, random_state=seed).split(X)):
        ca, cb = I.item_cols("item1", X, y, f.index[a], f.index[b])
        fa, ya, fb = f.iloc[a].join(ca), y.iloc[a], f.iloc[b].join(cb)
        p = T.predict(fa, ya, fb) if set(use) - {"gp", "ridge"} else {"ridge": B.fit_predict(fa, ya, fb)}
        p["gp"] = gp(fa, ya, fb)
        for k in use:
            o.iloc[b, o.columns.get_loc(k)] = p[k]
        fold[b] = i
    r = {k: np.mean([r2_score(y[fold == i], o[k][fold == i]) for i in range(5)]) for k in use}
    print(f"seed {seed} {cols}: " + " ".join(f"{k} {v:.4f}" for k, v in r.items()), flush=True)
    o.assign(y=y, fold=fold, ktea3=f.ktea3).to_parquet(sys.argv[4])


if __name__ == "__main__":
    main()
