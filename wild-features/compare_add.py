"""Add per-student columns on top of v3 (average of Ridge and TabPFN v2 on the v0 columns) and compare on 15 folds.

Issue #11: per clip forced-decoding scores (forced_feats.py) -> per student and task, mean f_post and mean f_gap.
Arms (same run, same 15 folds as compare.py): base = v3 on v0 columns; cand = v3 on v0 + 4 columns;
also blending-only (+2) and deletion-only (+2). Each arm vs base: paired one-sided t-test, 90% interval, wins.
  python wild-features/compare_add.py <data_dir> <forced_dir>    # forced_dir holds train.parquet (merged shards)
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

COLS = ["f_post", "f_gap"]


def forced_table(d, fd, part):
    c = pd.read_csv(f"{d}{part}_clip_metadata.csv")[["filename", "subject_id", "task"]]
    a = pd.read_parquet(f"{fd}{part}.parquet")
    x = c.merge(a, on="filename", how="inner")
    g = x.groupby(["subject_id", "task"])[COLS].mean().unstack("task")
    g.columns = [f"{a}_{b}" for a, b in g.columns]
    return g, int(a[COLS].isna().any(axis=1).sum()), len(a)


def v3(ftr, y, fte):
    return (B.fit_predict(ftr, y, fte) + C.tabpfn_fit_predict(ftr, y, fte)) / 2


def main():
    d, fd = sys.argv[1].rstrip("/") + "/", sys.argv[2].rstrip("/") + "/"
    f0, _ = B.table(d, "train")
    y = pd.read_csv(d + "train_labels.csv").set_index("subject_id").outcome_score.reindex(f0.index)
    g, bad, n = forced_table(d, fd, "train")
    print(f"clips scored {n}, failed {bad}; students with any score {g.notna().any(axis=1).sum()}/{len(f0)}")
    fa = f0.join(g)
    print("corr with outcome:", {k: round(fa[k].corr(y), 3) for k in g.columns})
    arms = {"base": f0, "all4": fa,
            "blend2": f0.join(g[[c for c in g.columns if c.endswith("blending")]]),
            "del2": f0.join(g[[c for c in g.columns if c.endswith("deletion")]])}
    keep = os.environ.get("ARMS")  # e.g. "base,del2"
    if keep:
        arms = {k: v for k, v in arms.items() if k in keep.split(",")}
    r = {k: [] for k in arms}
    for seed in C.SEEDS:
        for a, b in KFold(5, shuffle=True, random_state=seed).split(np.zeros(len(y))):
            for k, f in arms.items():
                r[k].append(r2_score(y.iloc[b], v3(f.iloc[a], y.iloc[a], f.iloc[b])))
        print(f"seed {seed} done", flush=True)
    r = {k: np.array(v) for k, v in r.items()}
    for k in arms:
        print(f"{k}: mean R2 {r[k].mean():.4f}")
    for k in arms:
        if k != "base":
            C.summarize(k + " vs base |", r[k] - r["base"])
            print("  pairs", " ".join(f"{x:+.3f}" for x in r[k] - r["base"]))
    sch = pd.read_csv(d + "train_student_metadata.csv").set_index("subject_id").school_id.reindex(f0.index)
    two = [k for k in arms if k != "base"][:1]
    for k in ["base"] + two:
        oof = np.zeros(len(y))
        for a, b in GroupKFold(5).split(f0, y, sch):
            oof[b] = v3(arms[k].iloc[a], y.iloc[a], arms[k].iloc[b])
        print(f"school-grouped {k} R2 {r2_score(y, oof):.4f}")
    ins = pd.read_csv(d + "train_student_metadata.csv").set_index("subject_id").instrument.reindex(f0.index)
    print(f"by instrument (one seed-{C.SEEDS[0]} OOF):")
    for k in ["base"] + two:
        oof = np.zeros(len(y))
        for a, b in KFold(5, shuffle=True, random_state=C.SEEDS[0]).split(np.zeros(len(y))):
            oof[b] = v3(arms[k].iloc[a], y.iloc[a], arms[k].iloc[b])
        print(" ", k, {i: round(r2_score(y[ins == i], oof[(ins == i).to_numpy()]), 4) for i in ins.unique()})


if __name__ == "__main__":
    main()
