"""Private #32: Gaussian process whose table effects may differ by instrument (ktea3 / wj4).

kernel = shared RBF + shared linear + (same instrument only) RBF + (same instrument only) linear + noise, on the v8 columns
+ item column; weights and widths by marginal likelihood on the training students (mkgp.fit_predict).
Arms are averages with TabICL v2 on the folds of pool.py: base = icl + gp (pool); same = shared kernels only; inst.
  python wild-features/instgp.py <data_dir> <forced_dir> <kid_dir> <pool_dir> <seed,seed,..>
Prints aggregates only.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_item as I  # noqa: E402
import mkgp as M  # noqa: E402
import pool  # noqa: E402

FAR = 1e6  # squared distance between students of different instruments: the RBF is then exactly 0


def dist_same(a, b):
    """The first column holds the instrument (0/1), the rest the standardised table."""
    return M.dist(a[:, 1:], b[:, 1:]) + FAR * (a[:, :1] != b[:, 0][None])


def parts(fa, fb, inst):
    med = fa.median()
    ta, tb = M.std(fa.fillna(med).to_numpy(float), fb.fillna(med).to_numpy(float))
    out = [("rbf", ta, tb), ("lin", [ta], [tb])]
    if inst:
        za, zb = fa.ktea3.to_numpy(float)[:, None], fb.ktea3.to_numpy(float)[:, None]
        assert set(np.unique(za)) == {0.0, 1.0}
        out += [("same", np.hstack([za, ta]), np.hstack([zb, tb])),
                ("lin", [ta * za, ta * (1 - za)], [tb * zb, tb * (1 - zb)])]
    return out


def main():
    d, fd, kd, pd_ = (x.rstrip("/") + "/" for x in sys.argv[1:5])
    f = pool.tables(d, fd, kd, "v8")
    y = pd.read_csv(d + "train_labels.csv").set_index("subject_id").outcome_score.reindex(f.index)
    X, _ = I.item_rows(d, "train")
    X, yy = X.reindex(f.index).fillna(0), y.to_numpy(float)
    R, W = {}, []
    for seed in sys.argv[5].split(","):
        o = pd.read_parquet(f"{pd_}v8-{seed}.parquet")
        assert (o.index == f.index).all()
        for i in range(5):
            a, b = np.flatnonzero(o.fold != i), np.flatnonzero(o.fold == i)
            ca, cb = I.item_cols("item1", X, y, f.index[a], f.index[b])
            fa, fb = f.iloc[a].join(ca), f.iloc[b].join(cb)
            p = {"base": o.gp.to_numpy()[b], "same": M.fit_predict(parts(fa, fb, False), yy[a])[0]}
            p["inst"], w = M.fit_predict(parts(fa, fb, True), yy[a])
            W.append(w)
            icl, k3 = o.icl.to_numpy()[b], o.ktea3.to_numpy()[b]
            for k, q in p.items():
                R.setdefault(k + " alone", []).append(1 - ((yy[b] - q) ** 2).sum() / ((yy[b] - yy[b].mean()) ** 2).sum())
                for s, m in (("", k3 >= 0), ("@ktea3", k3 == 1), ("@wj4", k3 == 0)):
                    t, z = yy[b][m], ((q + icl) / 2)[m]
                    R.setdefault(k + s, []).append(1 - ((t - z) ** 2).sum() / ((t - t.mean()) ** 2).sum())
    R = {k: np.array(x) for k, x in R.items()}
    print("weights (rbf, lin, rbf same instrument, lin same instrument, noise):", np.mean(W, 0).round(3))
    print("alone:", {k: round(float(R[k + " alone"].mean()), 4) for k in ("base", "same", "inst")})
    for k in ("same", "inst"):
        for s in ("", "@ktea3", "@wj4"):
            e = R[k + s] - R["base" + s]
            se = e.std(ddof=1) / len(e) ** .5
            h = stats.t.ppf(.95, len(e) - 1) * se
            print(f"{k + s:12s} base {R['base' + s].mean():.4f} diff {e.mean():+.4f} [{e.mean() - h:+.4f}, {e.mean() + h:+.4f}] "
                  f"p {stats.t.sf(e.mean() / se, len(e) - 1):.3f} {(e > 0).sum()}/{len(e)}")


if __name__ == "__main__":
    main()
