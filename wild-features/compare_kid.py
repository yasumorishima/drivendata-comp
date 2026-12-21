"""Private #24: how well an answer was said compared with other children who got the same item equally right or wrong.

Clip scores come from kid_phone.py (children's speech model). q = mean of z(-k_dist) and z(k_fit), where z removes the
train mean of clips with the same item and item_score (pulled towards the task x score mean with the weight of 10 clips)
and divides by the train sd within task x score. Unscored clips are left out. All means and sds come from train clips.
Arms (same run, same folds; v3 model = average of Ridge and TabPFN v2):
  base  = v5
  pool1 = v5 + q averaged over all of the student's clips (main comparison)
  task3 = v5 + q averaged per task (3 columns)
Segments as in compare_sr.py.
  [SEEDS=0,1,2 ARMS=base,pool1,task3 SEGMENTS=1 PRINT_R2=1] python wild-features/compare_kid.py <data_dir> <forced_dir> <kid_dir>
Prints aggregates only.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline as B  # noqa: E402
import compare_add as A  # noqa: E402
import compare_sr as S  # noqa: E402

DEL = ["f_post_deletion", "f_gap_deletion"]
CELL, ITEM = ["task", "item_score"], ["task", "expected_text", "item_score"]


def clips(d, kd, part):
    c = pd.read_csv(f"{d}{part}_clip_metadata.csv")
    a = pd.read_parquet(f"{kd}{part}.parquet")
    assert a.filename.is_unique and len(a) == len(c), "clips missing"
    a["near"], a["fit"] = -a.k_dist, a.k_fit.clip(lower=-20)
    return c.merge(a, on="filename"), int(a.k_dist.isna().sum())


def q_scores(tr, x):
    """q of each scored clip in x, with means and sds from the train clips tr."""
    tr = tr[tr.item_score.notna() & tr.near.notna()]
    x = x[x.item_score.notna() & x.near.notna()].copy()
    z = []
    for v in ("near", "fit"):
        cell = tr.groupby(CELL)[v].agg(m="mean", sd="std").reset_index()
        item = tr.groupby(ITEM)[v].agg(s="sum", n="size").reset_index()
        t = x[ITEM].merge(cell, on=CELL, how="left").merge(item, on=ITEM, how="left").fillna({"s": 0, "n": 0})
        z.append((x[v].to_numpy() - (t.s + 10 * t.m) / (t.n + 10)) / t.sd)
    x["q"] = np.mean(z, axis=0)
    return x


def student_cols(x, index):
    p = x.groupby("subject_id").q.mean().rename("q_all").to_frame()
    t = x.groupby(["subject_id", "task"]).q.mean().unstack("task").add_prefix("q_")
    return p.reindex(index), t.reindex(index)


def main():
    d, fd, kd = (x.rstrip("/") + "/" for x in sys.argv[1:4])
    f0, _ = B.table(d, "train")
    y = pd.read_csv(d + "train_labels.csv").set_index("subject_id").outcome_score.reindex(f0.index)
    v4 = f0.join(A.forced_table(d, fd, "train")[0][DEL])
    x, bad = clips(d, kd, "train")
    p, t = student_cols(q_scores(x, x), f0.index)
    print(f"clips {len(x)}, failed {bad}, students {p.q_all.notna().sum()}/{len(p)}")
    print("corr with outcome:", p.join(t).corrwith(y).round(3).to_dict(), flush=True)
    variants = {"base": v4, "pool1": v4.join(p), "task3": v4.join(t)}
    orig = S.arm_tables
    S.arm_tables = lambda k, _, X, sr, y, a, b: orig("base", variants[k], X, sr, y, a, b)
    os.environ.setdefault("ARMS", "base,pool1,task3")
    sys.argv = sys.argv[:3]
    S.main()


if __name__ == "__main__":
    main()
