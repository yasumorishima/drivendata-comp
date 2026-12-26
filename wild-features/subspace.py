"""Private #42: each learner is the average of 6 fits on random 70% subsets of the v5 columns (same subsets in every fold).

  python wild-features/subspace.py <data_dir> <forced_dir> <seed> <out_dir>    # saves; misfit.py report compares it with v7
Saved predictions are per student: they stay outside the repo. Prints progress only.
"""
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_item as I  # noqa: E402
import compare_tfm as T  # noqa: E402
import pool  # noqa: E402

K, SHARE = 6, 0.7


def subsets(cols):
    rng = np.random.default_rng(0)
    return [sorted(rng.choice(len(cols), round(SHARE * len(cols)), replace=False)) for _ in range(K)]


def main():
    d, fd, s, out = sys.argv[1].rstrip("/") + "/", sys.argv[2].rstrip("/") + "/", int(sys.argv[3]), sys.argv[4]
    f = pool.tables(d, fd, None, "v5")
    y = pd.read_csv(d + "train_labels.csv").set_index("subject_id").outcome_score.reindex(f.index).astype(float)
    X = I.item_rows(d, "train")[0].reindex(f.index).fillna(0)
    o, t0 = pd.DataFrame({"fold": 0, "ridge": 0.0, "tabpfn": 0.0, "icl": 0.0, "dpt": 0.0}, index=f.index), time.time()
    for i, (a, b) in enumerate(KFold(5, shuffle=True, random_state=s).split(X)):
        ia, ib = f.index[a], f.index[b]
        ca, cb = I.item_cols("item1", X, y, ia, ib)
        fa, fb = f.loc[ia].join(ca), f.loc[ib].join(cb)
        o.loc[ib, "fold"] = i
        for c in subsets(fa.columns):
            for m, v in T.predict(fa.iloc[:, c], y[ia], fb.iloc[:, c]).items():
                o.loc[ib, m] += v / K
        print(f"seed {s} fold {i} {time.time() - t0:.0f}s", flush=True)
    o.to_parquet(f"{out}/{s}.parquet")


if __name__ == "__main__":
    main()
