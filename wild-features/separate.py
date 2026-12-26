"""Private #46: one model per instrument (m6 columns, four learners, trained on students of that instrument only).

  python wild-features/separate.py <data_dir> <forced_dir> <seed> <out_dir>
  python wild-features/separate.py report <shrunk_dir> <ans_fold_dir> <out_dir> [seeds]   # added to v21 as a 4th member
The item Ridge column and the misfit column are made from the whole training side, as in m6.
Saved predictions are per student: they stay outside the repo. Prints aggregates only.
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_item as I  # noqa: E402
import compare_tfm as T  # noqa: E402
import misfit as M  # noqa: E402
import pool  # noqa: E402


def main():
    d, fd, s, out = sys.argv[1].rstrip("/") + "/", sys.argv[2].rstrip("/") + "/", int(sys.argv[3]), sys.argv[4]
    f = pool.tables(d, fd, None, "v5")
    y = pd.read_csv(d + "train_labels.csv").set_index("subject_id").outcome_score.reindex(f.index).astype(float)
    X = I.item_rows(d, "train")[0].reindex(f.index).fillna(0)
    c = pd.read_csv(d + "train_clip_metadata.csv")
    c = c[c.item_score.notna() & (c.task == "blending")]
    P = c.pivot_table(index="subject_id", columns="expected_text", values="item_score").reindex(f.index)
    o = pd.DataFrame({"fold": 0, "y": y, "ridge": 0.0, "tabpfn": 0.0, "icl": 0.0, "dpt": 0.0}, index=f.index)
    for i, (a, b) in enumerate(KFold(5, shuffle=True, random_state=s).split(X)):
        ia, ib = f.index[a], f.index[b]
        ca, cb = I.item_cols("item1", X, y, ia, ib)
        z = M.shrunk(P, ia, f.ktea3)[0]
        fa, fb, ya = f.loc[ia].join(ca).join(z), f.loc[ib].join(cb).join(z), y[ia]
        o.loc[ib, "fold"] = i
        for g in (0, 1):
            ja, jb = ia[f.ktea3[ia] == g], ib[f.ktea3[ib] == g]
            k = [c for c in fa.columns if fa.loc[ja, c].nunique() > 1]  # columns empty or constant for this instrument go
            for m, v in T.predict(fa.loc[ja, k], ya[ja], fb.loc[jb, k]).items():
                o.loc[jb, m] = v
        print(f"seed {s} fold {i} n {[int((f.ktea3[ia] == g).sum()) for g in (0, 1)]}", flush=True)
    o.to_parquet(f"{out}/{s}.parquet")


def report():
    r = {}
    for s in [int(x) for x in (sys.argv[5] if len(sys.argv) > 5 else "6,7,8").split(",")]:
        o, n, e = (pd.read_parquet(f"{sys.argv[k]}/{s}.parquet") for k in (2, 3, 4))
        o.index = n.index
        e = e.reindex(n.index)
        assert (o.fold == n.fold).all() and (o.fold == e.fold).all() and (o.y == n.y).all() and (o.y == e.y).all()
        v5, m6 = (o[[f"{c}:{m}" for m in M.L]].mean(axis=1) for c in ("v5", "shr"))
        v4a = n[["ridge", "tabpfn", "icl"]].mean(axis=1)
        v21 = (v5 + v4a + m6) / 3
        sep = e[M.L].mean(axis=1)
        print(f"seed {s} corr of sep with v21 {np.corrcoef(sep, v21)[0, 1]:.4f}, m6 {np.corrcoef(sep, m6)[0, 1]:.4f}")
        for name, new in (("v21+sep", (v5 + v4a + m6 + sep) / 4), ("sep", sep)):
            for i in range(5):
                for g, k in (("all", o.ktea3 >= 0), ("ktea3", o.ktea3 == 1), ("wj4", o.ktea3 == 0)):
                    k = k & (o.fold == i)
                    v = ((o.y[k] - o.y[k].mean()) ** 2).sum()
                    r.setdefault(name, {}).setdefault(g, []).append([1 - ((o.y - p)[k] ** 2).sum() / v for p in (v21, new)])
    for k in r:
        M.show(r[k], k)


if __name__ == "__main__":
    report() if sys.argv[1] == "report" else main()
