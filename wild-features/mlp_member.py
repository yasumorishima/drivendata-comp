"""Private #57: RealMLP (pytabkit 1.8.0, Apache-2.0, trained from scratch on the training students) on the m6 columns as a
5th member of v22. Gaps get the training median. Package defaults, 8 inner folds averaged, nothing tuned.

  python wild-features/mlp_member.py <data_dir> <forced_dir> <seed> <out_dir>
  python wild-features/mlp_member.py report <shrunk_dir> <ans_fold_dir> <separate_dir> <out_dir> [seeds]
Same predictions on torch 2.8 and 2.16 (to 3e-5).  COL=first in the report: random state 0 only.
COLS=ans: the raw item answers (#60). LEARNER=tabm, xrfm: in place of RealMLP (#59, #61); SPLIT=1: one model per instrument (#61); MLP5=<dir> in the report: against v25. Saved predictions are per student:
they stay outside the repo. Prints aggregates only.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


RUNS = int(os.environ.get("RUNS", "1"))  # 5 in #58: random states 0..4 averaged


def fit(xa, ya, rs=0):
    import torch
    if not hasattr(torch.jit, "script"):  # gone in recent torch; pytabkit only compiles small functions with it
        torch.jit.script = lambda f: f
    from pytabkit import RealMLP_TD_Regressor
    m = RealMLP_TD_Regressor(device="cpu", random_state=rs, n_cv=8, n_threads=1, verbosity=0)
    med = xa.median()  # RealMLP takes no gaps: training median
    m.fit(xa.fillna(med).to_numpy(np.float32), ya.to_numpy(np.float32))
    return lambda x: m.predict(x.fillna(med).to_numpy(np.float32)).ravel()


def fit_other(xa, ya, rs=0, name="TabM_D_Regressor"):
    """#59: TabM, #61: xRFM (pytabkit defaults), 8 inner folds averaged."""
    import torch
    if not hasattr(torch.jit, "script"):
        torch.jit.script = lambda f: f
    import pytabkit
    m = getattr(pytabkit, name)(device="cpu", random_state=rs, n_cv=8, n_threads=1, verbosity=0)
    med = xa.median()
    m.fit(xa.fillna(med).to_numpy(np.float32), ya.to_numpy(np.float32))
    return lambda x: m.predict(x.fillna(med).to_numpy(np.float32)).ravel()


def predict(xa, ya, xb, rs=0):
    if os.environ.get("LEARNER"):
        return fit_other(xa, ya, rs, {"tabm": "TabM_D_Regressor", "xrfm": "XRFM_D_Regressor"}[os.environ["LEARNER"]])(xb)
    return fit(xa, ya, rs)(xb)


def fit5(xa, ya):
    """The form that is submitted (#58): random states 0..4 averaged."""
    g = [fit(xa, ya, r) for r in range(5)]
    return lambda x: np.mean([h(x) for h in g], axis=0)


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
    o = pd.DataFrame({"fold": 0, "y": y, "mlp": 0.0}, index=f.index)
    for i, (a, b) in enumerate(KFold(5, shuffle=True, random_state=s).split(X)):
        ia, ib = f.index[a], f.index[b]
        if os.environ.get("COLS") == "ans":  # #60: the v4a columns (raw item answers), no item Ridge, no misfit
            h = f.join(X[[c for c in X.columns if not c.endswith("#g")]])
        else:
            ca, cb = I.item_cols("item1", X, y, ia, ib)
            h = f.join(pd.concat([ca, cb])).join(M.shrunk(P, ia, f.ktea3)[0])
        o.loc[ib, "fold"] = i
        if os.environ.get("SPLIT"):  # #61: one model per instrument, as s6
            q = [np.zeros(len(ib)) for _ in range(RUNS)]
            for g in (0, 1):
                ja, jb = ia[f.ktea3[ia] == g], ib[f.ktea3[ib] == g]
                k = [c for c in h.columns if h.loc[ja, c].nunique() > 1]
                for r in range(RUNS):
                    q[r][ib.get_indexer(jb)] = predict(h.loc[ja, k], y[ja], h.loc[jb, k], r)
                print(f"  ktea3={g}: {len(ja)} students, {len(k)} of {h.shape[1]} columns", flush=True)
        else:
            q = [predict(h.loc[ia], y[ia], h.loc[ib], r) for r in range(RUNS)]
        o.loc[ib, "mlp"], o.loc[ib, "first"] = np.mean(q, axis=0), q[0]
        print(f"seed {s} fold {i} columns {h.shape[1]}", flush=True)
    o.to_parquet(f"{out}/{s}.parquet")


def report():
    import pandas as pd
    import misfit as M
    r = {}
    for s in [int(x) for x in (sys.argv[6] if len(sys.argv) > 6 else "6,7,8").split(",")]:
        o, n, e, h = (pd.read_parquet(f"{sys.argv[k]}/{s}.parquet") for k in (2, 3, 4, 5))
        o.index = n.index
        e, h = e.reindex(n.index), h.reindex(n.index)
        for w in (n, e, h):
            assert (o.fold == w.fold).all() and (o.y == w.y).all()
        v7, m6 = (o[[f"{c}:{m}" for m in M.L]].mean(axis=1) for c in ("v5", "shr"))
        v22 = (v7 + n[["ridge", "tabpfn", "icl"]].mean(axis=1) + m6 + e[M.L].mean(axis=1)) / 4
        q = h[os.environ.get("COL", "mlp")]
        if "MLP5" in os.environ:  # #59: the reference is v25 = v22 and RealMLP; q is the 6th member
            g5 = pd.read_parquet(f"{os.environ['MLP5']}/{s}.parquet").reindex(n.index)
            assert (g5.y == o.y).all() and (g5.fold == o.fold).all()
            v25 = (4 * v22 + g5.mlp) / 5
            print(f"seed {s} corr with v25 {np.corrcoef(q, v25)[0, 1]:.4f}, RealMLP {np.corrcoef(q, g5.mlp)[0, 1]:.4f}")
            if "MLPSEP" in os.environ:  # all reference arms side by side; q = the per-instrument RealMLP
                v26 = (5 * v25 + q) / 6
                pairs = (("v22 - v7", v7, v22), ("v25 - v22", v22, v25), ("v26 - v25", v25, v26), ("v26 - v7", v7, v26))
            else:
                pairs = (("v25+new - v25", v25, (5 * v25 + q) / 6), ("new - v25", v25, q), ("new - v7", v7, q))
        else:
            pairs = (("v22+mlp - v22", v22, (4 * v22 + q) / 5), ("mlp - v22", v22, q), ("mlp - v7", v7, q))
        print(f"seed {s} corr of mlp with v22 {np.corrcoef(q, v22)[0, 1]:.4f}, v7 {np.corrcoef(q, v7)[0, 1]:.4f}")
        for name, old, new in pairs:
            for i in range(5):
                for g, k in (("all", o.ktea3 >= 0), ("ktea3", o.ktea3 == 1), ("wj4", o.ktea3 == 0)):
                    k = k & (o.fold == i)
                    v = ((o.y[k] - o.y[k].mean()) ** 2).sum()
                    r.setdefault(name, {}).setdefault(g, []).append([1 - ((o.y - p)[k] ** 2).sum() / v for p in (old, new)])
    for k in r:
        M.show(r[k], k)


if __name__ == "__main__":
    {"report": report}.get(sys.argv[1], main)()
