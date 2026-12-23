"""Private #31: Gaussian process with a sum of kernels, so that item answers and audio enter without being cut to one column.

kernel = a1 RBF(table) + a2 lin(table) + a3 lin(items) + a4 RBF(items) [+ a5 lin(audio)] + noise
table = v8 columns + item column; items = answers and given flags (compare_item.item_rows); audio = student means of the
children's speech model's hidden states (kid_emb.py), one linear kernel averaged over 4 layers. Inputs are standardised with
the training students, kernels scaled to a mean training diagonal of 1; weights and widths maximise the marginal likelihood
of the training students.
Arms are averages with TabICL v2 (out-of-fold values of pool.py, same folds): base = icl + gp; item; both (+ audio).
  python wild-features/mkgp.py <data_dir> <forced_dir> <kid_dir> <emb_dir> <pool_dir> <seed,seed,..>
Prints aggregates only.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_item as I  # noqa: E402
import compare_kemb as E  # noqa: E402
import pool  # noqa: E402


def std(a, b):
    m, s = a.mean(0), a.std(0)
    ok = s > 1e-9
    return (a[:, ok] - m[ok]) / s[ok], (b[:, ok] - m[ok]) / s[ok]


def dist(a, b):
    return np.maximum((a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None] - 2 * a @ b.T, 0) / a.shape[1]


def fit_predict(parts, y):
    """parts: list of (kind, train, test); kind 'rbf' or 'lin' ('lin' may hold a list of blocks to average)."""
    m, s = y.mean(), y.std()
    t = (y - m) / s
    K = []
    for kind, a, b in parts:
        if kind == "rbf":
            K.append((kind, dist(a, a), dist(b, a)))
        elif kind == "same":  # RBF within one instrument only (instgp.py)
            from instgp import dist_same
            K.append(("rbf", dist_same(a, a), dist_same(b, a)))
        else:
            k = sum(u @ u.T / u.shape[1] for u in a) / len(a)
            q = sum(v @ u.T / u.shape[1] for u, v in zip(a, b)) / len(a)
            c = np.trace(k) / len(k)
            K.append((kind, k / c, q / c))
    nk = len(K)
    rb = [i for i, k in enumerate(K) if k[0] == "rbf"]

    def mats(th, j):
        w = np.exp(th[:nk])
        return [w[i] * (np.exp(-0.5 * k[j] / np.exp(2 * th[nk + 1 + rb.index(i)])) if k[0] == "rbf" else k[j])
                for i, k in enumerate(K)]

    def nll(th):
        Ks = mats(th, 1)
        C = sum(Ks) + (np.exp(th[nk]) + 1e-6) * np.eye(len(t))
        try:
            f = cho_factor(C, lower=True)
        except np.linalg.LinAlgError:
            return 1e6, np.zeros_like(th)
        al, inv = cho_solve(f, t), cho_solve(f, np.eye(len(t)))
        G = np.outer(al, al) - inv
        g = [-0.5 * (G * k).sum() for k in Ks] + [-0.5 * np.exp(th[nk]) * np.trace(G)]
        g += [-0.5 * (G * Ks[i] * K[i][1] / np.exp(2 * th[nk + 1 + j])).sum() for j, i in enumerate(rb)]
        return 0.5 * t @ al + np.log(np.diag(f[0])).sum(), np.array(g)

    best = None
    for w0, l0 in ((-2.5, 0.5), (-1.5, 1.0)):
        th = np.r_[np.full(nk, w0), -0.3, np.full(len(rb), l0)]
        r = minimize(nll, th, jac=True, method="L-BFGS-B", bounds=[(-12, 3)] * nk + [(-3, 1)] + [(-1.5, 3)] * len(rb))
        if best is None or r.fun < best.fun:
            best = r
    C = sum(mats(best.x, 1)) + (np.exp(best.x[nk]) + 1e-6) * np.eye(len(t))
    return sum(mats(best.x, 2)) @ cho_solve(cho_factor(C, lower=True), t) * s + m, np.exp(best.x[:nk + 1])


def parts(fa, fb, xa, xb, va=None, vb=None):
    med = fa.median()
    ta, tb = std(fa.fillna(med).to_numpy(float), fb.fillna(med).to_numpy(float))
    ia, ib = std(xa, xb)
    out = [("rbf", ta, tb), ("lin", [ta], [tb]), ("lin", [ia], [ib]), ("rbf", ia, ib)]
    if va is not None:
        z = [std(va[:, i:i + E.DIM], vb[:, i:i + E.DIM]) for i in range(0, va.shape[1], E.DIM)]
        out.append(("lin", [u for u, _ in z], [v for _, v in z]))
    return out


def main():
    d, fd, kd, ed, pd_ = (x.rstrip("/") + "/" for x in sys.argv[1:6])
    f = pool.tables(d, fd, kd, "v8")
    y = pd.read_csv(d + "train_labels.csv").set_index("subject_id").outcome_score.reindex(f.index)
    X, _ = I.item_rows(d, "train")
    X = X.reindex(f.index).fillna(0)
    c, v = E.load(d, ed, "train")
    V, yy = E.students(c, v, f.index), y.to_numpy(float)
    R, W = {}, []
    for seed in sys.argv[6].split(","):
        o = pd.read_parquet(f"{pd_}v8-{seed}.parquet")
        assert (o.index == f.index).all()
        for i in range(5):
            a, b = np.flatnonzero(o.fold != i), np.flatnonzero(o.fold == i)
            ca, cb = I.item_cols("item1", X, y, f.index[a], f.index[b])
            fa, fb, xa, xb = f.iloc[a].join(ca), f.iloc[b].join(cb), X.to_numpy(float)[a], X.to_numpy(float)[b]
            p = {"gp": o.gp.to_numpy()[b], "item": fit_predict(parts(fa, fb, xa, xb), yy[a])[0]}
            p["both"], w = fit_predict(parts(fa, fb, xa, xb, V[a], V[b]), yy[a])
            W.append(w)
            icl, k3 = o.icl.to_numpy()[b], o.ktea3.to_numpy()[b]
            for k, q in p.items():
                for nm, z in ((k + " alone", q), (k, (q + icl) / 2)):
                    for s, m in (("", k3 >= 0), ("@ktea3", k3 == 1), ("@wj4", k3 == 0)):
                        t = yy[b][m]
                        R.setdefault(nm + s, []).append(1 - ((t - z[m]) ** 2).sum() / ((t - t.mean()) ** 2).sum())
    R = {k: np.array(x) for k, x in R.items()}
    print("weights (rbf table, lin table, lin items, rbf items, lin audio, noise):", np.mean(W, 0).round(3))
    print("alone:", {k: round(R[k + " alone"].mean(), 4) for k in ("gp", "item", "both")})
    for k in ("item", "both"):
        for s in ("", "@ktea3", "@wj4"):
            e = R[k + s] - R["gp" + s]
            se = e.std(ddof=1) / len(e) ** .5
            h = stats.t.ppf(.95, len(e) - 1) * se
            print(f"{k + s:12s} base {R['gp' + s].mean():.4f} diff {e.mean():+.4f} [{e.mean() - h:+.4f}, {e.mean() + h:+.4f}] "
                  f"p {stats.t.sf(e.mean() / se, len(e) - 1):.3f} {(e > 0).sum()}/{len(e)}")


if __name__ == "__main__":
    main()
