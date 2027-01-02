"""Private #66: one more member of v26 = m6 columns + one value of the children's speech model, chosen inside each fold.

The choice is nested_said.choose (20 student means, for all / ktea3 / wj4) on the training students only.
  python wild-features/said_member.py <data_dir> <forced_dir> <kid_dir> <seed> <out_dir>
Report: COL=said python wild-features/twin_member.py report <work_dir> <out_dir> [seeds]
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
import compare_kid as K  # noqa: E402
import misfit as M  # noqa: E402
import nested_said as N  # noqa: E402
import pool  # noqa: E402


def main():
    import compare_tfm as T
    d, fd, kd = (x.rstrip("/") + "/" for x in sys.argv[1:4])
    s, out = int(sys.argv[4]), sys.argv[5]
    f = pool.tables(d, fd, None, "v5")
    y = pd.read_csv(d + "train_labels.csv").set_index("subject_id").outcome_score.reindex(f.index).astype(float)
    X = I.item_rows(d, "train")[0].reindex(f.index).fillna(0)
    c = pd.read_csv(d + "train_clip_metadata.csv")
    c = c[c.item_score.notna() & (c.task == "blending")]
    P = c.pivot_table(index="subject_id", columns="expected_text", values="item_score").reindex(f.index)
    a = K.clips(d, kd, "train")[0].replace([np.inf, -np.inf], np.nan)
    raw, adj = {}, {}
    for v in N.VALS:
        for t in ["all", *B.TASKS]:
            x = a if t == "all" else a[a.task == t]
            raw[v, t] = x.groupby("subject_id")[v].mean().reindex(f.index)
            adj[v, t] = N.adjusted(x, v, f.index)
    assert len(raw) == 20
    o = pd.DataFrame({"fold": 0, "y": y, **{m: 0.0 for m in M.L}}, index=f.index)
    for i, (p, q) in enumerate(KFold(5, shuffle=True, random_state=s).split(X)):
        ia, ib = f.index[p], f.index[q]
        u = pd.Series(np.nan, index=f.index)
        u[ia] = y[ia]  # held-out outcomes stay missing: nothing below can use them
        res = pd.Series(0.0, index=ia)
        for j, k in KFold(5, shuffle=True, random_state=100 + s).split(ia):
            ca, cb = I.item_cols("item1", X, u, ia[j], ia[k])
            res[ia[k]] = u[ia[k]] - B.fit_predict(f.loc[ia[j]].join(ca), u[ia[j]], f.loc[ia[k]].join(cb))
        key, who, col = N.choose(raw, adj, res, f.ktea3)
        ca, cb = I.item_cols("item1", X, u, ia, ib)
        h = f.join(pd.concat([ca, cb])).join(M.shrunk(P, ia, f.ktea3)[0]).join(col)
        o.loc[ib, "fold"] = i
        for m, v in T.predict(h.loc[ia], u[ia], h.loc[ib]).items():
            o.loc[ib, m] = v
        print(f"seed {s} fold {i} columns {h.shape[1]} picked {key[0]} {key[1]} {who}", flush=True)
    o["said"] = o[M.L].mean(axis=1)
    o.to_parquet(f"{out}/{s}.parquet")


if __name__ == "__main__":
    main()
