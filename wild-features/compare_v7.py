"""Add a column to v7 and compare (learners of v7, same folds). Private #27: said_ktea3 (compare_said.py), re-tested on v7.

  base = v7;  ktea = v7 + said_ktea3
  [SEEDS=0 SEGMENTS=1] python wild-features/compare_v7.py <data_dir> <forced_dir> <kid_dir>
Prints aggregates only.
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, KFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline as B  # noqa: E402
import compare as C  # noqa: E402
import compare_add as A  # noqa: E402
import compare_item as I  # noqa: E402
import compare_kid as K  # noqa: E402
import compare_said as D  # noqa: E402
import compare_tfm as T  # noqa: E402


def main():
    d, fd, kd = (x.rstrip("/") + "/" for x in sys.argv[1:4])
    f0, _ = B.table(d, "train")
    y = pd.read_csv(d + "train_labels.csv").set_index("subject_id").outcome_score.reindex(f0.index)
    v4 = f0.join(A.forced_table(d, fd, "train")[0][K.DEL])
    x, _ = K.clips(d, kd, "train")
    arms = {"base": v4, "ktea": v4.join(D.ktea_only(D.said(x, x, f0.index)[0], f0.ktea3))}
    X, _ = I.item_rows(d, "train")
    X = X.reindex(f0.index).fillna(0)
    sm = pd.read_csv(d + "train_student_metadata.csv").set_index("subject_id").reindex(f0.index)
    ins, yy = sm.instrument.to_numpy(), y.to_numpy(float)

    def predict(k, a, b):
        t = arms[k]
        ca, cb = I.item_cols("item1", X, y, t.index[a], t.index[b])
        return np.mean(list(T.predict(t.iloc[a].join(ca), y.iloc[a], t.iloc[b].join(cb)).values()), axis=0)

    sd = ",".join(map(str, C.SEEDS))
    r = {}
    for seed in C.SEEDS:
        for a, b in KFold(5, shuffle=True, random_state=seed).split(X):
            for k in arms:
                p = predict(k, a, b)
                r.setdefault(k, []).append(r2_score(yy[b], p))
                for z in sorted(set(ins)):
                    m = ins[b] == z
                    r.setdefault(f"{k}@ins={z}", []).append(r2_score(yy[b][m], p[m]))
        print(f"seed {seed} done", flush=True)
    for k, v in r.items():
        print(f"R2 {k} seeds {sd} " + " ".join(f"{q:.5f}" for q in v))
    if os.environ.get("SEGMENTS"):
        for k in arms:
            oof = np.zeros(len(yy))
            for a, b in GroupKFold(5).split(f0, y, sm.school_id):
                oof[b] = predict(k, a, b)
            print(f"{k}: school-grouped R2 {r2_score(yy, oof):.4f}", flush=True)


if __name__ == "__main__":
    main()
