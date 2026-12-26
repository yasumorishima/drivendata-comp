"""Private #40: the item Ridge column with weights that may differ by instrument (shared weights + a deviation per instrument).

Rows: X, X * s and s, with s = +1 (ktea3) / -1 (wj4); same Ridge and inner 5-fold as item_all, which it replaces.
  python wild-features/item_inst.py ridge <data_dir> <forced_dir> [seeds]                 # Ridge stage
  python wild-features/item_inst.py full <data_dir> <forced_dir> <seed> <out_dir>         # four learners, saves (misfit.py report reads it)
Saved predictions are per student: they stay outside the repo. Prints aggregates only.
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline as B  # noqa: E402
import compare_item as I  # noqa: E402
import misfit as M  # noqa: E402
import pool  # noqa: E402


def expand(X, ktea3):
    s = ktea3.reindex(X.index) * 2 - 1
    assert s.isin([-1, 1]).all()
    return pd.concat([X, X.mul(s, axis=0).add_suffix("*s"), s.rename("s").astype(float)], axis=1)


def main():
    mode, d, fd = sys.argv[1], *(x.rstrip("/") + "/" for x in sys.argv[2:4])
    f = pool.tables(d, fd, None, "v5")
    y = pd.read_csv(d + "train_labels.csv").set_index("subject_id").outcome_score.reindex(f.index).astype(float)
    X = I.item_rows(d, "train")[0].reindex(f.index).fillna(0)
    Z = expand(X, f.ktea3)
    if mode == "full":
        import compare_tfm as T
        s, o = int(sys.argv[4]), pd.DataFrame({"fold": 0, **{m: 0.0 for m in M.L}}, index=f.index)
        for i, (a, b) in enumerate(KFold(5, shuffle=True, random_state=s).split(X)):
            ia, ib = f.index[a], f.index[b]
            ca, cb = I.ridge_col(Z, y, ia, ib, list(Z.columns), "item_all")
            o.loc[ib, "fold"] = i
            for m, v in T.predict(f.loc[ia].join(ca), y[ia], f.loc[ib].join(cb)).items():
                o.loc[ib, m] = v
            print(f"seed {s} fold {i}", flush=True)
        o.to_parquet(f"{sys.argv[5]}/{s}.parquet")
        return
    r = {}
    for s in [int(x) for x in (sys.argv[4] if len(sys.argv) > 4 else "0,1,2").split(",")]:
        for a, b in KFold(5, shuffle=True, random_state=s).split(X):
            ia, ib = f.index[a], f.index[b]
            p, c = [], []
            for q in (X, Z):
                ca, cb = I.ridge_col(q, y, ia, ib, list(q.columns), "item_all")
                p.append(B.fit_predict(f.loc[ia].join(ca), y[ia], f.loc[ib].join(cb)))
                c.append(cb.to_numpy())
            t, kt = y[ib].to_numpy(), f.ktea3[ib].to_numpy()
            for n, g in (("all", kt == kt), ("ktea3", kt == 1), ("wj4", kt == 0)):
                v = ((t[g] - t[g].mean()) ** 2).sum()
                for k, z in (("ridge", p), ("column", c)):
                    r.setdefault(k, {}).setdefault(n, []).append([1 - ((t[g] - q[g]) ** 2).sum() / v for q in z])
    for k in r:
        M.show(r[k], k)


if __name__ == "__main__":
    main()
