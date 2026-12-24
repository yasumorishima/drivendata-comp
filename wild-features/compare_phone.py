"""Private #23: phoneme-level scores of deletion answers (phone_ctc.py) on top of v5.

Arms (same run, same folds; v3 model = average of Ridge and TabPFN v2), per-student means over deletion clips:
  base  = v5 (v4 columns + item_all)
  shape = v5 + c_first, c_last, c_per   (which part of the word broke; main comparison)
  word  = v5 + c_post, c_gap            (how well the whole word fits)
c_gap and c_per grow without bound with extra speech, so each clip is capped first (c_gap >= -20, c_per <= 3).
Segments as in compare_sr.py.
  [SEEDS=0,1,2 ARMS=base,shape,word SEGMENTS=1 PRINT_R2=1] python wild-features/compare_phone.py <data_dir> <forced_dir> <phone_dir>
Prints aggregates only.
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline as B  # noqa: E402
import compare_add as A  # noqa: E402
import compare_sr as S  # noqa: E402

DEL = ["f_post_deletion", "f_gap_deletion"]
SHAPE, WORD = ["c_first", "c_last", "c_per"], ["c_post", "c_gap"]


def phone_table(d, pd_dir, part):
    c = pd.read_csv(f"{d}{part}_clip_metadata.csv")
    a = pd.read_parquet(f"{pd_dir}{part}.parquet")
    assert a.filename.is_unique and len(a) == (c.task == "deletion").sum(), "clips missing"
    a["c_gap"], a["c_per"] = a.c_gap.clip(lower=-20), a.c_per.clip(upper=3)
    cols = SHAPE + WORD + ["c_min"]
    g = c[["filename", "subject_id"]].merge(a, on="filename").groupby("subject_id")[cols].mean()
    return g, int(a.c_post.isna().sum()), len(a)


def main():
    d, fd, pdir = (x.rstrip("/") + "/" for x in sys.argv[1:4])
    f0, _ = B.table(d, "train")
    y = pd.read_csv(d + "train_labels.csv").set_index("subject_id").outcome_score.reindex(f0.index)
    f = A.forced_table(d, fd, "train")[0][DEL].reindex(f0.index)
    g, bad, n = phone_table(d, pdir, "train")
    g = g.reindex(f0.index)
    print(f"clips {n}, failed {bad}, students {g.c_post.notna().sum()}/{len(g)}")
    print(pd.DataFrame({"outcome": g.corrwith(y), "f_post": g.corrwith(f[DEL[0]])}).round(3).to_string(), flush=True)
    v4 = f0.join(f)
    variants = {"base": v4, "shape": v4.join(g[SHAPE]), "word": v4.join(g[WORD])}
    orig = S.arm_tables
    S.arm_tables = lambda k, _, X, sr, y, a, b: orig("base", variants[k], X, sr, y, a, b)
    os.environ.setdefault("ARMS", "base,shape,word")
    sys.argv = sys.argv[:3]
    S.main()


if __name__ == "__main__":
    main()
