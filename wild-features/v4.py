"""Wild Features v4: v3 (average of Ridge and TabPFN v2) on the v0 columns + 2 deletion columns (issue #11).

The 2 columns: per student, the mean over deletion clips of f_post (posterior of the expected word among the task's
word list) and f_gap (forced log-prob of the expected word minus that of Whisper's own greedy reading), from
forced_feats.py (Whisper base.en, MIT; every clip scored on its own). Built with PriorLabs-TabPFN (TabPFN v2 weights).
CV vs v3 (same run): seeds 0-2 +0.0089 (p 0.036); re-run on unused seeds 3-5 +0.0128, 90% [+0.0073, +0.0183],
p 0.0005, 13/15; school-grouped 0.149 -> 0.162; both instruments >= v3.
Each test student is predicted on its own (one row per predict call; training rows are the only context).
  python wild-features/v4.py submit <data_dir> <out.csv>
The forced scores sit next to <data_dir> in forced-fresh/ (fresh.py) or kout-forced-v1-s*/ (train.parquet, test.parquet).
Prints aggregates only (the repo and the Actions logs are public).
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline as B  # noqa: E402
import v3  # noqa: E402

COLS = ["f_post", "f_gap"]


def forced(d, part):
    top = os.path.dirname(d.rstrip("/"))
    fs = [os.path.join(top, "forced-fresh", f"{part}.parquet")]  # made on this machine by fresh.py
    if not os.path.exists(fs[0]):
        fs = sorted(glob.glob(os.path.join(top, "kout-forced-v1-s*", f"{part}.parquet")))
        assert len(fs) == 20, f"expected 20 shards, found {len(fs)}"
    a = pd.concat([pd.read_parquet(f) for f in fs])
    c = pd.read_csv(f"{d}{part}_clip_metadata.csv")[["filename", "subject_id", "task"]]
    c = c[c.task == "deletion"]
    assert a.filename.isin(c.filename).sum() == len(c), "a deletion clip has no forced score"
    g = c.merge(a, on="filename").groupby("subject_id")[COLS].mean()
    g.columns = [f"{k}_deletion" for k in COLS]
    return g


def table(d, part):
    f, _ = B.table(d, part)
    return f.join(forced(d, part))


def main():
    mode, d = sys.argv[1], sys.argv[2].rstrip("/") + "/"
    assert mode == "submit"
    ftr = table(d, "train")
    y = pd.read_csv(d + "train_labels.csv").set_index("subject_id").outcome_score.reindex(ftr.index)
    assert y.notna().all()
    fte = table(d, "test").reindex(columns=ftr.columns)
    p_ridge = B.fit_predict(ftr, y, fte)
    p_tab = v3.one_by_one(ftr, y, fte)
    p = (p_ridge + p_tab) / 2
    assert np.isfinite(p).all() and len(p) == len(fte)
    sub = pd.read_csv(d + "submission_format.csv")
    sub["outcome_score"] = pd.Series(p, index=fte.index).reindex(sub.subject_id).to_numpy()
    assert sub.outcome_score.notna().all()
    sub.to_csv(sys.argv[3], index=False)
    print(f"wrote {len(sub)} rows; cols {fte.shape[1]}; test students without deletion clips "
          f"{int(fte.f_post_deletion.isna().sum())}; corr ridge/tabpfn {np.corrcoef(p_ridge, p_tab)[0, 1]:.3f}")


if __name__ == "__main__":
    main()
