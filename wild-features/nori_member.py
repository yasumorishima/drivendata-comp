"""Private #77: Nori 1.5 (Synthefy, Apache-2.0, synthefy-nori 0.27.0, weights 91af734) on the m6r columns as a 7th member.

In-context prediction only, default settings. Run it without a network (unshare -rn): the weights are a local file.
  NORI=<nori.pt> python wild-features/nori_member.py check                     (synthetic data: speed, one-by-one = batch)
  NORI=<nori.pt> python wild-features/nori_member.py <data_dir> <forced_dir> <seed> <out_dir>
  python wild-features/nori_member.py report <work_dir> <out_dir> [seeds]
Saved predictions are per student: they stay outside the repo. Prints aggregates only.
"""
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

NAME = "nori"


def fit(xa, ya):
    import torch
    from synthefy_nori import NoriRegressor
    torch.manual_seed(0)
    m = NoriRegressor(model_path=os.environ["NORI"], device="cpu")
    m.fit(np.asarray(xa, np.float64), np.asarray(ya, np.float64))

    def f(x):
        p = np.asarray(m.predict(np.asarray(x, np.float64))).ravel()
        assert np.isfinite(p).all() and len(p) == len(x)
        return p
    return f


def check():
    r = np.random.default_rng(0)
    x = r.normal(size=(540, 29))
    y = x @ np.r_[np.ones(3), np.zeros(25), 2.0] + r.normal(size=540) * 3 + 98
    x[r.random(x.shape) < 0.1] = np.nan
    a, b = x[:432], x[432:]
    t = time.time()
    f = fit(a, y[:432])
    p = f(b)
    t1 = time.time()
    q = np.array([f(b[[i]])[0] for i in range(8)])
    print(f"batch {t1 - t:.0f}s, 8 one by one {time.time() - t1:.0f}s, max abs diff {np.abs(p[:8] - q).max():.1e} (sd {p.std():.2f})")
    print("corr with the outcome", np.corrcoef(p, y[432:])[0, 1].round(3))
    c = b.copy()
    for j in range(29):  # every column must reach the model
        z = c.copy()
        z[:, j] = np.where(np.isnan(z[:, j]), np.nan, z[:, j] + 1)
        if j in (0, 14, 28):
            print("column", j, "moved by 1: mean change", (f(z) - p).mean().round(3), "max", np.abs(f(z) - p).max().round(3))


def cv():
    import compare_item as I
    import misfit as M
    import thin_member
    d, fd, s, out = sys.argv[1].rstrip("/") + "/", sys.argv[2].rstrip("/") + "/", int(sys.argv[3]), sys.argv[4]
    D = thin_member.Data(d, fd)
    f, X, y = D.f, D.X, D.y
    o = pd.DataFrame({"fold": 0, "y": y, NAME: 0.0}, index=f.index)
    for i, (a, b) in enumerate(KFold(5, shuffle=True, random_state=s).split(X)):
        ia, ib = f.index[a], f.index[b]
        ca, cb = I.ridge_col(X, y, ia, ib, list(X.columns), "item_all", runs=10)
        h = f.join(pd.concat([ca, cb])).join(M.shrunk(D.P, ia, f.ktea3)[0])
        if os.environ.get("ANSWERS"):  # ANSWERS=1 (#82): the v4a columns, +1/-1/0 item answers in place of item_all and misfit
            h = f.join(X[[c for c in X.columns if not c.endswith("#g")]])
        assert h.shape[1] == (205 if os.environ.get("ANSWERS") else 29)
        t = time.time()
        n = []
        for g in ((0, 1) if os.environ.get("SPLIT") else (None,)):  # SPLIT=1 (#80): one model per instrument
            ja, jb = (q if g is None else q[f.ktea3[q] == g] for q in (ia, ib))
            k = [c for c in h.columns if g is None or h.loc[ja, c].nunique() > 1]
            o.loc[jb, NAME] = fit(h.loc[ja, k], y[ja])(h.loc[jb, k])
            n.append(len(k))
        o.loc[ib, "fold"] = i
        print(f"seed {s} fold {i} columns {n} {time.time() - t:.0f}s", flush=True)
    o.to_parquet(f"{out}/{s}.parquet")


def report():
    import misfit as M
    import twin_member as W
    w, n = sys.argv[2:4]
    r, E, ss = {}, {}, None
    for s in [int(v) for v in (sys.argv[4] if len(sys.argv) > 4 else "12,13,14").split(",")]:
        o, v7, v26 = W.v26(w, s)
        m6, t = (pd.read_parquet(f"{q}/{s}.parquet").reindex(o.index) for q in (f"{w}/inner", n))
        assert (t.fold == o.fold).all() and (t.y == o.y).all()
        ref = v26 + (m6.thin - o[[f"shr:{m}" for m in M.L]].mean(axis=1)) / 6
        y, k3 = o.y, o.ktea3 == 1
        ss = (y - y.mean()).to_numpy()
        print(f"seed {s} corr of {NAME} with ref {t[NAME].corr(ref):.4f}, icl {t[NAME].corr(m6.icl):.4f}, dpt {t[NAME].corr(m6.dpt):.4f}")
        for c, (p, q) in {"7th - ref": (ref, (6 * ref + t[NAME]) / 7), f"{NAME} - v7": (v7, t[NAME]), f"{NAME} - m6r": (m6.thin, t[NAME]),
                          f"{NAME} - icl": (m6.icl, t[NAME])}.items():
            for g, k in (("all", k3 | ~k3), ("ktea3", k3), ("wj4", ~k3)):
                E.setdefault((c, g), []).append((((y - p) ** 2 - (y - q) ** 2) * k).to_numpy())
                for i in range(5):
                    j = k & (o.fold == i)
                    v = ((y[j] - y[j].mean()) ** 2).sum()
                    r.setdefault(c, {}).setdefault(g, []).append([1 - ((y - z)[j] ** 2).sum() / v for z in (p, q)])
    B = np.random.default_rng(0).integers(0, len(ss), (4000, len(ss)))
    V = np.array([((ss[b] - ss[b].mean()) ** 2).sum() for b in B])
    for c in r:
        M.show(r[c], c)
        z = np.mean(E[c, "all"], 0)[B].sum(1) / V
        print(f"{c} students resampled 90% [{np.quantile(z, .05):+.5f}, {np.quantile(z, .95):+.5f}]")


if __name__ == "__main__":
    {"report": report, "check": check}.get(sys.argv[1], cv)()
