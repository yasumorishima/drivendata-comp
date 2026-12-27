"""Private #48: the raw-answer version (v4a columns, ridge, tabpfn, icl) trained per instrument, as a 5th member of v22.

  python wild-features/answers_sep.py <data_dir> <forced_dir> <seed> <out_dir>
  python wild-features/answers_sep.py report <shrunk_dir> <ans_fold_dir> <separate_dir> <out_dir> [seeds]
Saved predictions are per student: they stay outside the repo. Prints aggregates only.
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline as B  # noqa: E402
import compare as C  # noqa: E402
import compare_item as I  # noqa: E402
import compare_tfm as T  # noqa: E402
import misfit as M  # noqa: E402
import pool  # noqa: E402

USE = ["ridge", "tabpfn", "icl"]


def main():
    d, fd, s, out = sys.argv[1].rstrip("/") + "/", sys.argv[2].rstrip("/") + "/", int(sys.argv[3]), sys.argv[4]
    f = pool.tables(d, fd, None, "v5")
    y = pd.read_csv(d + "train_labels.csv").set_index("subject_id").outcome_score.reindex(f.index).astype(float)
    X = I.item_rows(d, "train")[0].reindex(f.index).fillna(0)
    h = f.join(X[[c for c in X.columns if not c.endswith("#g")]])
    o = pd.DataFrame({"fold": 0, "y": y, **{m: 0.0 for m in USE}}, index=f.index)
    for i, (a, b) in enumerate(KFold(5, shuffle=True, random_state=s).split(X)):
        ia, ib = f.index[a], f.index[b]
        o.loc[ib, "fold"] = i
        for g in (0, 1):
            ja, jb = ia[f.ktea3[ia] == g], ib[f.ktea3[ib] == g]
            k = [c for c in h.columns if h.loc[ja, c].nunique() > 1]
            fa, fb, ya = h.loc[ja, k], h.loc[jb, k], y[ja]
            o.loc[jb, "ridge"], o.loc[jb, "tabpfn"] = B.fit_predict(fa, ya, fb), C.tabpfn_fit_predict(fa, ya, fb)
            o.loc[jb, "icl"] = T.icl(fa, ya)(fb)
            print(f"seed {s} fold {i} instrument {g} n {len(ja)} columns {len(k)}", flush=True)
    o.to_parquet(f"{out}/{s}.parquet")


def report():
    r = {}
    for s in [int(x) for x in (sys.argv[6] if len(sys.argv) > 6 else "6,7,8").split(",")]:
        o, n, e, h = (pd.read_parquet(f"{sys.argv[k]}/{s}.parquet") for k in (2, 3, 4, 5))
        o.index = n.index
        e, h = e.reindex(n.index), h.reindex(n.index)
        assert (o.fold == h.fold).all() and (o.y == h.y).all()
        assert (o.fold == n.fold).all() and (o.fold == e.fold).all() and (o.y == n.y).all() and (o.y == e.y).all()
        h = h[USE].mean(axis=1)
        v5, m6 = (o[[f"{c}:{m}" for m in M.L]].mean(axis=1) for c in ("v5", "shr"))
        v4a = n[["ridge", "tabpfn", "icl"]].mean(axis=1)
        v22 = (v5 + v4a + m6 + e[M.L].mean(axis=1)) / 4
        print(f"seed {s} corr of s4a with v22 {np.corrcoef(h, v22)[0, 1]:.4f}, m6 {np.corrcoef(h, m6)[0, 1]:.4f}")
        for name, new in (("v22+s4a", (4 * v22 + h) / 5), ("s4a", h)):
            for i in range(5):
                for g, k in (("all", o.ktea3 >= 0), ("ktea3", o.ktea3 == 1), ("wj4", o.ktea3 == 0)):
                    k = k & (o.fold == i)
                    v = ((o.y[k] - o.y[k].mean()) ** 2).sum()
                    r.setdefault(name, {}).setdefault(g, []).append([1 - ((o.y - p)[k] ** 2).sum() / v for p in (v22, new)])
    for k in r:
        M.show(r[k], k)


if __name__ == "__main__":
    report() if sys.argv[1] == "report" else main()
