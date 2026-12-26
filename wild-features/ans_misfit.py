"""Private #43: raw item answers (v4a) + the shrunk misfit column (m6), learners ridge, tabpfn and icl.

  python wild-features/ans_misfit.py <data_dir> <forced_dir> <seed> <out_dir>
  python wild-features/ans_misfit.py report <ans_dir> <out_dir> [seeds]        # against v7 and v4a of pool_ans.py (same folds)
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
    X = X[[c for c in X.columns if not c.endswith("#g")]]
    c = pd.read_csv(d + "train_clip_metadata.csv")
    c = c[c.item_score.notna() & (c.task == "blending")]
    P = c.pivot_table(index="subject_id", columns="expected_text", values="item_score").reindex(f.index)
    o = pd.DataFrame({"fold": 0, **{m: 0.0 for m in USE}}, index=f.index)
    for i, (a, b) in enumerate(KFold(5, shuffle=True, random_state=s).split(X)):
        ia, ib = f.index[a], f.index[b]
        h = f.join(X).join(M.shrunk(P, ia, f.ktea3)[0])
        fa, fb, ya = h.loc[ia], h.loc[ib], y[ia]
        o.loc[ib, "fold"] = i
        o.loc[ib, "ridge"], o.loc[ib, "tabpfn"] = B.fit_predict(fa, ya, fb), C.tabpfn_fit_predict(fa, ya, fb)
        o.loc[ib, "icl"] = T.icl(fa, ya)(fb)
        print(f"seed {s} fold {i}", flush=True)
    o.to_parquet(f"{out}/{s}.parquet")


def report():
    r = {}
    for s in [int(x) for x in (sys.argv[4] if len(sys.argv) > 4 else "0,1,2").split(",")]:
        o = pd.read_parquet(f"{sys.argv[2]}/{s}.parquet")
        n = pd.read_parquet(f"{sys.argv[3]}/{s}.parquet").reindex(o.index)
        assert (o.fold == n.fold).all()
        new = n[USE].mean(axis=1)
        for name, old in (("a6-v7", o[[f"v5:{m}" for m in M.L]].mean(axis=1)), ("a6-v4a", o[[f"v4a:{m}" for m in USE]].mean(axis=1))):
            print(f"seed {s} {name} corr {np.corrcoef(old, new)[0, 1]:.4f}")
            for i in range(5):
                for g, k in (("all", o.ktea3 >= 0), ("ktea3", o.ktea3 == 1), ("wj4", o.ktea3 == 0)):
                    k = k & (o.fold == i)
                    v = ((o.y[k] - o.y[k].mean()) ** 2).sum()
                    r.setdefault(name, {}).setdefault(g, []).append([1 - ((o.y - q)[k] ** 2).sum() / v for q in (old, new)])
    for k in r:
        M.show(r[k], k)


if __name__ == "__main__":
    report() if sys.argv[1] == "report" else main()
