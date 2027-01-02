"""Private #69: TabICL v2 fine-tuned on the training students (tabicl 2.2.1's own single-dataset fine-tuning), m6 columns.

Package defaults (30 epochs, learning rate 1e-5, early stopping). Five inner splits by student: each tunes on 4/5 and stops
on 1/5, then sees all training students as context; the five predictions are averaged. Nothing tuned by hand.
  python wild-features/tune_member.py <data_dir> <forced_dir> <seed> <out_dir>
Report: COL=tune python wild-features/twin_member.py report <work_dir> <out_dir> [seeds]
Saved predictions are per student: they stay outside the repo. Prints aggregates only.
"""
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
SPLITS, EPOCHS = 5, int(os.environ.get("EPOCHS", "30"))


def fit(xa, ya):
    import torch
    from sklearn.model_selection import KFold
    from tabicl import FinetunedTabICLRegressor
    x, y, ms, gain = xa.to_numpy(np.float32), ya.to_numpy(np.float32), [], []
    for a, b in KFold(SPLITS, shuffle=True, random_state=0).split(x):
        m = FinetunedTabICLRegressor(device="cpu", random_state=0, epochs=EPOCHS)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m.fit(x[a], y[a], X_val=x[b], y_val=y[b])
        # all training students as context; calling fit on m._final_estimator_ would silently reload the untuned weights
        w = [p.detach().clone() for p in m.model_.parameters()]
        e = m._build_inner_estimator(m.model_, m.n_estimators_inference, torch.device("cpu"))
        e.fit(np.asarray(m._X_encoder_.transform(x), dtype=np.float64), y)
        assert all((p == q).all() for p, q in zip(e.model_.parameters(), w))
        m._final_estimator_ = e
        ms.append(m)
        gain.append(m._best_metric_)
    print("  inner validation MSE", np.round(-np.array(gain), 1), flush=True)
    return lambda q: np.mean([np.asarray(m.predict(q.to_numpy(np.float32))).ravel() for m in ms], axis=0)


def main():
    import pandas as pd
    from sklearn.model_selection import KFold
    import thin_member
    D = thin_member.Data(*(x.rstrip("/") + "/" for x in sys.argv[1:3]))
    s, out = int(sys.argv[3]), sys.argv[4]
    o = pd.DataFrame({"fold": 0, "y": D.y, "tune": 0.0}, index=D.f.index)
    for i, (a, b) in enumerate(KFold(5, shuffle=True, random_state=s).split(D.X)):
        ia, ib = D.f.index[a], D.f.index[b]
        fa, ya, fb = D.rows(ia, ib, np.random.default_rng(0), 1.0)
        fa, ya = fa.iloc[:len(ia)], ya.iloc[:len(ia)]  # the m6 rows; no copies
        o.loc[ib, "tune"] = fit(fa, ya)(fb)
        o.loc[ib, "fold"] = i
        print(f"seed {s} fold {i} rows {len(fa)} columns {fa.shape[1]}", flush=True)
    o.to_parquet(f"{out}/{s}.parquet")


if __name__ == "__main__":
    main()
