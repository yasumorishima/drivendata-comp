"""Add per-student columns on top of v4 (v3 + 2 deletion columns) and compare on 15 folds (issue #14).

Arms (same run, same folds as compare.py): base = v4; sent2 = v4 + mean s_post, s_gap over sentence-repetition clips;
sent5 = v4 + the five forced_sent.py columns. Each arm vs base: paired one-sided t-test, 90% interval, wins.
  [SEEDS=0,1,2 ARMS=base,sent2] python wild-features/compare_v4.py <data_dir> <forced_dir> <forced_sent_dir>
forced_dir / forced_sent_dir hold train.parquet (merged shards). Prints aggregates only.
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

S5 = ["s_lp", "s_gap", "s_min", "s_low", "s_post"]


def sent_table(d, sd, part):
    c = pd.read_csv(f"{d}{part}_clip_metadata.csv")[["filename", "subject_id", "task"]]
    c = c[c.task == "sentence_repetition"]
    a = pd.read_parquet(f"{sd}{part}.parquet")
    assert a.filename.isin(c.filename).sum() == len(c), "a sentence clip has no score"
    g = c.merge(a, on="filename").groupby("subject_id")[S5].mean()
    g.columns = [f"{k}_sent" for k in S5]
    return g, int(a[S5].isna().any(axis=1).sum())


def main():
    d, fd, sd = (x.rstrip("/") + "/" for x in sys.argv[1:4])
    f0, _ = B.table(d, "train")
    y = pd.read_csv(d + "train_labels.csv").set_index("subject_id").outcome_score.reindex(f0.index)
    g, _, _ = A.forced_table(d, fd, "train")
    v4 = f0.join(g[["f_post_deletion", "f_gap_deletion"]])
    s, bad = sent_table(d, sd, "train")
    print(f"sentence clips failed {bad}; students with sentence scores {s.reindex(f0.index).notna().any(axis=1).sum()}/{len(f0)}")
    print("corr with outcome:", {k: round(s[k].reindex(f0.index).corr(y), 3) for k in s.columns})
    arms = {"base": v4, "sent2": v4.join(s[["s_post_sent", "s_gap_sent"]]), "sent5": v4.join(s)}
    if os.environ.get("ARMS"):
        arms = {k: v for k, v in arms.items() if k in os.environ["ARMS"].split(",")}
    r = {k: [] for k in arms}
    for seed in C.SEEDS:
        for a, b in KFold(5, shuffle=True, random_state=seed).split(np.zeros(len(y))):
            for k, f in arms.items():
                r[k].append(r2_score(y.iloc[b], A.v3(f.iloc[a], y.iloc[a], f.iloc[b])))
        print(f"seed {seed} done", flush=True)
    r = {k: np.array(v) for k, v in r.items()}
    for k in arms:
        print(f"{k}: mean R2 {r[k].mean():.4f}")
    for k in arms:
        if k != "base":
            C.summarize(k + " vs base |", r[k] - r["base"])
            print("  pairs", " ".join(f"{x:+.3f}" for x in r[k] - r["base"]))
    if os.environ.get("SEGMENTS"):
        meta = pd.read_csv(d + "train_student_metadata.csv").set_index("subject_id").reindex(f0.index)
        for k in arms:
            oof = np.zeros(len(y))
            for a, b in GroupKFold(5).split(f0, y, meta.school_id):
                oof[b] = A.v3(arms[k].iloc[a], y.iloc[a], arms[k].iloc[b])
            oo = np.zeros(len(y))
            for a, b in KFold(5, shuffle=True, random_state=C.SEEDS[0]).split(np.zeros(len(y))):
                oo[b] = A.v3(arms[k].iloc[a], y.iloc[a], arms[k].iloc[b])
            ins = {i: round(r2_score(y[meta.instrument == i], oo[(meta.instrument == i).to_numpy()]), 4)
                   for i in meta.instrument.unique()}
            print(f"{k}: school-grouped R2 {r2_score(y, oof):.4f}; by instrument (seed {C.SEEDS[0]}) {ins}")


if __name__ == "__main__":
    main()
