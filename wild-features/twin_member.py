"""Private #62: learn the difference between two students (twin regression, Wetzel et al. 2022) as a 7th member of v26.

Rows are pairs of training students of the same instrument (m6 columns of both, 16 random partners per student), the target
is the difference of their outcomes, the learner is RealMLP with its defaults. Four splits by student decide when to stop.
A student is predicted as the mean over all training partners of the same instrument of (partner's outcome + predicted
difference), using both orders of the pair. Partners are training students only.
  python wild-features/twin_member.py <data_dir> <forced_dir> <seed> <out_dir>
  python wild-features/twin_member.py report <work_dir> <out_dir> [seeds]
  python wild-features/twin_member.py check          (synthetic data: speed, one-by-one = all at once)
Saved predictions are per student: they stay outside the repo. Prints aggregates only.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
PARTNERS, SPLITS = 16, 4


def fit(xa, ya, ga, rs=0):
    """xa: array without gaps, ga: instrument (0/1). Returns a function of (x, g)."""
    import torch
    if not hasattr(torch.jit, "script"):
        torch.jit.script = lambda f: f
    from pytabkit import RealMLP_TD_Regressor
    from sklearn.model_selection import KFold
    rng, ms, n = np.random.default_rng(rs), [], len(xa)
    for tr, va in KFold(SPLITS, shuffle=True, random_state=rs).split(xa):
        i, j = [], []
        for part in (tr, va):  # partners always come from the inner training students
            for s in part:
                c = tr[(ga[tr] == ga[s]) & (tr != s)]
                i += [s] * PARTNERS
                j += list(rng.choice(c, PARTNERS, replace=False))
        i, j = np.array(i), np.array(j)
        m = RealMLP_TD_Regressor(device="cpu", random_state=rs, n_cv=1, n_threads=1, verbosity=0)
        m.fit(np.hstack([xa[i], xa[j]]), (ya[i] - ya[j]).astype(np.float32),
              val_idxs=np.arange(len(tr) * PARTNERS, len(i)))
        ms.append((m, tr))

    def predict(x, g):
        out = np.zeros(len(x))
        for m, tr in ms:
            for v in (0, 1):  # all pairs of one instrument in one call; rows do not see each other
                k, c = np.where(g == v)[0], tr[ga[tr] == v]
                if not len(k):
                    continue
                a, b = np.repeat(x[k], len(c), axis=0), np.tile(xa[c], (len(k), 1))
                q = m.predict(np.vstack([np.hstack([a, b]), np.hstack([b, a])]).astype(np.float32)).ravel()
                e = (q[:len(a)] - q[len(a):]) / 2
                out[k] += (ya[c] + e.reshape(len(k), len(c))).mean(1) / len(ms)
        return out
    return predict


def table(xa, xb):
    med = xa.median()
    return xa.fillna(med).to_numpy(np.float32), xb.fillna(med).to_numpy(np.float32)


def main():
    import pandas as pd
    from sklearn.model_selection import KFold
    import compare_item as I
    import misfit as M
    import pool
    d, fd, s, out = sys.argv[1].rstrip("/") + "/", sys.argv[2].rstrip("/") + "/", int(sys.argv[3]), sys.argv[4]
    f = pool.tables(d, fd, None, "v5")
    y = pd.read_csv(d + "train_labels.csv").set_index("subject_id").outcome_score.reindex(f.index).astype(float)
    X = I.item_rows(d, "train")[0].reindex(f.index).fillna(0)
    c = pd.read_csv(d + "train_clip_metadata.csv")
    c = c[c.item_score.notna() & (c.task == "blending")]
    P = c.pivot_table(index="subject_id", columns="expected_text", values="item_score").reindex(f.index)
    o = pd.DataFrame({"fold": 0, "y": y, "twin": 0.0}, index=f.index)
    for i, (a, b) in enumerate(KFold(5, shuffle=True, random_state=s).split(X)):
        t, ia, ib = time.time(), f.index[a], f.index[b]
        ca, cb = I.item_cols("item1", X, y, ia, ib)
        h = f.join(pd.concat([ca, cb])).join(M.shrunk(P, ia, f.ktea3)[0])
        xa, xb = table(h.loc[ia], h.loc[ib])
        g = f.ktea3.to_numpy()
        o.loc[ib, "fold"], o.loc[ib, "twin"] = i, fit(xa, y[ia].to_numpy(), g[a])(xb, g[b])
        print(f"seed {s} fold {i} columns {xa.shape[1]} x 2, {time.time() - t:.0f} s", flush=True)
    o.to_parquet(f"{out}/{s}.parquet")


def v26(w, s):
    import pandas as pd
    import misfit as M
    o, n, e, g, h = (pd.read_parquet(f"{w}/{k}/{s}.parquet") for k in ("shrunk", "ansn", "sep", "mlp5", "mlpsep"))
    o.index = n.index
    e, g, h = (x.reindex(n.index) for x in (e, g, h))
    assert all((o.fold == x.fold).all() and (o.y == x.y).all() for x in (n, e, g, h))
    v7, m6 = (o[[f"{c}:{m}" for m in M.L]].mean(axis=1) for c in ("v5", "shr"))
    v22 = (v7 + n[["ridge", "tabpfn", "icl"]].mean(axis=1) + m6 + e[M.L].mean(axis=1)) / 4
    return o, v7, (4 * v22 + g.mlp + h.mlp) / 6


def report():
    import pandas as pd
    import misfit as M
    r, top = {}, []
    for s in [int(x) for x in (sys.argv[4] if len(sys.argv) > 4 else "12,13,14").split(",")]:
        o, v7, ref = v26(sys.argv[2], s)
        t = pd.read_parquet(f"{sys.argv[3]}/{s}.parquet").reindex(o.index)
        assert (t.fold == o.fold).all() and (t.y == o.y).all()
        q = t[os.environ.get("COL", "twin")]
        new = (6 * ref + q) / 7
        k3 = o.ktea3 == 1
        k = k3 & (ref >= ref[k3].quantile(.8))
        top.append(((o.y - new)[k] ** 2).sum() / ((o.y - ref)[k] ** 2).sum() - 1)
        print(f"seed {s} corr with v26 {np.corrcoef(q, ref)[0, 1]:.4f}, v7 {np.corrcoef(q, v7)[0, 1]:.4f}")
        for name, old, p in (("v26+new - v26", ref, new), ("new - v26", ref, q), ("new - v7", v7, q)):
            for i in range(5):
                for g, k in (("all", o.ktea3 >= 0), ("ktea3", k3), ("wj4", ~k3)):
                    k = k & (o.fold == i)
                    v = ((o.y[k] - o.y[k].mean()) ** 2).sum()
                    r.setdefault(name, {}).setdefault(g, []).append([1 - ((o.y - z)[k] ** 2).sum() / v for z in (old, p)])
    for k in r:
        M.show(r[k], k)
    print("loss of the top predicted fifth of ktea3, change per seed:", [f"{x:+.1%}" for x in top])


def check():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(541, 29)).astype(np.float32)
    g = rng.integers(0, 2, 541)
    y = (x[:, 0] + x[:, 1] * .5 + rng.normal(size=541) * 1.5) * 10 + 90
    t = time.time()
    f = fit(x[:432], y[:432], g[:432])
    t1 = time.time()
    p = f(x[432:], g[432:])
    print(f"fit {t1 - t:.0f} s, predict {time.time() - t1:.0f} s, r {np.corrcoef(p, y[432:])[0, 1]:.3f}")
    print("one by one diff", max(abs(f(x[[i]], g[[i]])[0] - p[i - 432]) for i in (432, 500)))


if __name__ == "__main__":
    {"report": report, "check": check}.get(sys.argv[1], main)()
