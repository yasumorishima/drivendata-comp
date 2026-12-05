"""Wild Features v5: v4 + one item column (issue #15).

The item column: per student, a row of +1 (right) / -1 (wrong) / 0 (not given) for each training item
(item = task + expected word or sentence) and a 0/1 row of which items were given; a Ridge from that row to the outcome,
fit on the training students only. The training students' own column comes from an inner 5-fold split by student
(no student's column was fit on itself); each test student's column is the Ridge applied to its own row.
Built with PriorLabs-TabPFN (TabPFN v2 weights).
Each test student is predicted on its own (one row per predict call; training rows are the only context).
  python wild-features/v5.py submit <data_dir> <out.csv>
Prints aggregates only (the repo and the Actions logs are public).
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline as B  # noqa: E402
import compare_item as I  # noqa: E402
import v3  # noqa: E402
import v4  # noqa: E402


def main():
    mode, d = sys.argv[1], sys.argv[2].rstrip("/") + "/"
    assert mode == "submit"
    ftr = v4.table(d, "train")
    y = pd.read_csv(d + "train_labels.csv").set_index("subject_id").outcome_score.reindex(ftr.index)
    assert y.notna().all()
    fte = v4.table(d, "test").reindex(columns=ftr.columns)
    xtr, items = I.item_rows(d, "train")
    xte, _ = I.item_rows(d, "test", items)
    X = pd.concat([xtr.reindex(ftr.index), xte.reindex(fte.index)]).fillna(0)
    assert X.index.is_unique
    ca, cb = I.ridge_col(X, y, ftr.index, fte.index, list(X.columns), "item_all")
    ftr, fte = ftr.join(ca), fte.join(cb)
    assert ftr.item_all.notna().all() and fte.item_all.notna().all()
    p_ridge = B.fit_predict(ftr, y, fte)
    p_tab = v3.one_by_one(ftr, y, fte)
    p = (p_ridge + p_tab) / 2
    assert np.isfinite(p).all() and len(p) == len(fte)
    sub = pd.read_csv(d + "submission_format.csv")
    sub["outcome_score"] = pd.Series(p, index=fte.index).reindex(sub.subject_id).to_numpy()
    assert sub.outcome_score.notna().all()
    sub.to_csv(sys.argv[3], index=False)
    print(f"wrote {len(sub)} rows; cols {fte.shape[1]}; items {len(items)}; "
          f"corr item col / ridge {np.corrcoef(fte.item_all, p_ridge)[0, 1]:.3f}; corr ridge/tabpfn {np.corrcoef(p_ridge, p_tab)[0, 1]:.3f}")


if __name__ == "__main__":
    main()
