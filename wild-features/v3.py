"""Wild Features v3: v0 columns, average of Ridge (v0) and TabPFN v2 regressor (issue #12).

Built with PriorLabs-TabPFN: TabPFN v2 weights (TabPFN-v2-reg) under the Prior Labs License 1.1 (Apache-2.0 + an
attribution clause), loaded by tabpfn==2.0.9 on CPU.
CV (compare.py, 15 folds, same run): Ridge 0.1861, TabPFN 0.2210, average 0.2139 (+0.0279 vs Ridge, 90% [+0.0199,
+0.0358], p<0.0001, 15/15 wins); school-grouped 0.1360 -> 0.1491.
Each test student is predicted on its own (one row per predict call; training rows are the only context).
  python wild-features/v3.py submit <data_dir> <out.csv>
  python wild-features/v3.py check <data_dir>     # cached one-by-one predictions equal a plain batch predict
Prints aggregates only (the repo and the Actions logs are public).
"""
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline as B  # noqa: E402


def tabpfn(fit_mode):
    from tabpfn import TabPFNRegressor
    return TabPFNRegressor(device="cpu", random_state=0, ignore_pretraining_limits=True, fit_mode=fit_mode)


def one_by_one(ftr, y, fte):
    m = tabpfn("fit_with_cache").fit(ftr.to_numpy(np.float32), y.to_numpy(np.float32))
    x = fte.to_numpy(np.float32)
    return np.array([m.predict(x[i:i + 1])[0] for i in range(len(x))])


def main():
    mode, d = sys.argv[1], sys.argv[2].rstrip("/") + "/"
    ftr, _ = B.table(d, "train")
    y = pd.read_csv(d + "train_labels.csv").set_index("subject_id").outcome_score.reindex(ftr.index)
    assert y.notna().all()
    if mode == "check":
        a, b = ftr.iloc[:430], ftr.iloc[430:]
        t0 = time.time()
        p1 = one_by_one(a, y.iloc[:430], b)
        t1 = time.time()
        p2 = tabpfn("fit_preprocessors").fit(a.to_numpy(np.float32), y.iloc[:430].to_numpy(np.float32)).predict(
            b.to_numpy(np.float32))
        print(f"rows {len(b)}  one-by-one {t1 - t0:.0f}s  max abs diff vs batch {np.abs(p1 - p2).max():.2e}")
        return
    fte, _ = B.table(d, "test")
    fte = fte.reindex(columns=ftr.columns)
    p_ridge = B.fit_predict(ftr, y, fte)
    p_tab = one_by_one(ftr, y, fte)  # TabPFN handles missing values itself (no fill, as in the CV)
    p = (p_ridge + p_tab) / 2
    assert np.isfinite(p).all() and len(p) == len(fte)
    sub = pd.read_csv(d + "submission_format.csv")
    sub["outcome_score"] = pd.Series(p, index=fte.index).reindex(sub.subject_id).to_numpy()
    assert sub.outcome_score.notna().all()
    sub.to_csv(sys.argv[3], index=False)
    print(f"wrote {len(sub)} rows; corr ridge/tabpfn {np.corrcoef(p_ridge, p_tab)[0, 1]:.3f}")


if __name__ == "__main__":
    main()
