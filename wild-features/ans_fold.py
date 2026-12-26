"""Private #44: out-of-fold predictions of v4a (raw item answers) with ridge, tabpfn and icl, for one new seed.

  python wild-features/ans_fold.py <data_dir> <forced_dir> <seed> <out_dir>
  python wild-features/ans_fold.py report <shrunk_dir> <out_dir> [seeds]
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
    y = pd.read_csv(d + "train_labels.csv").set_index("subject_id").outcome_score.reindex(f.index)
    X = I.item_rows(d, "train")[0].reindex(f.index).fillna(0)
    h = f.join(X[[c for c in X.columns if not c.endswith("#g")]])
    o = pd.DataFrame({"fold": 0, "y": y, **{m: 0.0 for m in USE}}, index=f.index)
    for i, (a, b) in enumerate(KFold(5, shuffle=True, random_state=s).split(X)):
        ia, ib = f.index[a], f.index[b]
        fa, fb, ya = h.loc[ia], h.loc[ib], y[ia]
        o.loc[ib, "fold"] = i
        o.loc[ib, "ridge"], o.loc[ib, "tabpfn"] = B.fit_predict(fa, ya, fb), C.tabpfn_fit_predict(fa, ya, fb)
        o.loc[ib, "icl"] = T.icl(fa, ya)(fb)
        print(f"seed {s} fold {i}", flush=True)
    o.to_parquet(f"{out}/{s}.parquet")


def report():
    r = {}
    for s in [int(x) for x in (sys.argv[4] if len(sys.argv) > 4 else "6,7,8").split(",")]:
        o = pd.read_parquet(f"{sys.argv[2]}/{s}.parquet")
        n = pd.read_parquet(f"{sys.argv[3]}/{s}.parquet")
        o.index = n.index  # misfit.py saved its rows without ids, in the order of the same table
        assert (o.fold == n.fold).all() and (o.y == n.y).all()
        v7, m6 = (o[[f"{c}:{m}" for m in M.L]].mean(axis=1) for c in ("v5", "shr"))
        v4a = n[USE].mean(axis=1)
        q = (v7 + v4a + m6) / 3
        print(f"seed {s} corr with v7 {np.corrcoef(q, v7)[0, 1]:.4f}, m6 {np.corrcoef(q, m6)[0, 1]:.4f}, v4a {np.corrcoef(q, v4a)[0, 1]:.4f}")
        for name, old, new in (("B-v7", v7, q), ("B-m6", m6, q), ("v4a-v7", v7, v4a)):
            for i in range(5):
                for g, k in (("all", o.ktea3 >= 0), ("ktea3", o.ktea3 == 1), ("wj4", o.ktea3 == 0)):
                    k = k & (o.fold == i)
                    v = ((o.y[k] - o.y[k].mean()) ** 2).sum()
                    r.setdefault(name, {}).setdefault(g, []).append([1 - ((o.y - p)[k] ** 2).sum() / v for p in (old, new)])
    for k in r:
        M.show(r[k], k)


if __name__ == "__main__":
    report() if sys.argv[1] == "report" else main()
