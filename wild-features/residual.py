"""Private #45: TabPFN and TabICL learn what Ridge leaves over (m6 columns); prediction = Ridge + mean of the two.

  python wild-features/residual.py <data_dir> <forced_dir> <seed> <out_dir>
  python wild-features/residual.py report <shrunk_dir> <ans_fold_dir> <out_dir> [seeds]   # added to v21 as a 4th member
Residuals of the training students come from an inner 5-fold split of the training side.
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


def main():
    d, fd, s, out = sys.argv[1].rstrip("/") + "/", sys.argv[2].rstrip("/") + "/", int(sys.argv[3]), sys.argv[4]
    f = pool.tables(d, fd, None, "v5")
    y = pd.read_csv(d + "train_labels.csv").set_index("subject_id").outcome_score.reindex(f.index).astype(float)
    X = I.item_rows(d, "train")[0].reindex(f.index).fillna(0)
    c = pd.read_csv(d + "train_clip_metadata.csv")
    c = c[c.item_score.notna() & (c.task == "blending")]
    P = c.pivot_table(index="subject_id", columns="expected_text", values="item_score").reindex(f.index)
    o = pd.DataFrame({"fold": 0, "y": y, "ridge": 0.0, "tabpfn": 0.0, "icl": 0.0}, index=f.index)
    for i, (a, b) in enumerate(KFold(5, shuffle=True, random_state=s).split(X)):
        ia, ib = f.index[a], f.index[b]
        ca, cb = I.item_cols("item1", X, y, ia, ib)
        z = M.shrunk(P, ia, f.ktea3)[0]
        fa, fb, ya = f.loc[ia].join(ca).join(z), f.loc[ib].join(cb).join(z), y[ia]
        inner = pd.Series(index=ia, dtype=float)
        for p, q in KFold(5, shuffle=True, random_state=1).split(ia):
            inner[ia[q]] = B.fit_predict(fa.iloc[p], ya.iloc[p], fa.iloc[q])
        e = ya - inner
        assert e.notna().all()
        o.loc[ib, "fold"], o.loc[ib, "ridge"] = i, B.fit_predict(fa, ya, fb)
        o.loc[ib, "tabpfn"], o.loc[ib, "icl"] = C.tabpfn_fit_predict(fa, e, fb), T.icl(fa, e)(fb)
        print(f"seed {s} fold {i} sd of residual predictions {o.loc[ib, 'tabpfn'].std():.2f} {o.loc[ib, 'icl'].std():.2f}", flush=True)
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
        res = e.ridge + (e.tabpfn + e.icl) / 2
        print(f"seed {s} corr of res with v21 {np.corrcoef(res, v21)[0, 1]:.4f}, m6 {np.corrcoef(res, m6)[0, 1]:.4f}")
        for name, new in (("v21+res", (v5 + v4a + m6 + res) / 4), ("res", res)):
            for i in range(5):
                for g, k in (("all", o.ktea3 >= 0), ("ktea3", o.ktea3 == 1), ("wj4", o.ktea3 == 0)):
                    k = k & (o.fold == i)
                    v = ((o.y[k] - o.y[k].mean()) ** 2).sum()
                    r.setdefault(name, {}).setdefault(g, []).append([1 - ((o.y - p)[k] ** 2).sum() / v for p in (v21, new)])
    for k in r:
        M.show(r[k], k)


if __name__ == "__main__":
    report() if sys.argv[1] == "report" else main()
