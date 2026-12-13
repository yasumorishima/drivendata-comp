"""Private #21: forced scores from Whisper small.en (MIT) instead of / next to base.en, on top of v5.

forced_feats_small.py rescored every clip on its own with small.en (kout-forced-small-v1). v4/v5 use the per-student
mean over deletion clips of f_post and f_gap from base.en.
Arms (same run, same folds; v3 model = average of Ridge and TabPFN v2):
  base = v5 (v4 columns + item_all)
  rep  = v5 with the 2 deletion columns taken from small.en
  add  = v5 + the 2 deletion columns from small.en
Segments as in compare_sr.py (instrument, sample rate; SEGMENTS=1 adds school-grouped R2 and top-10% loss share).
  [SEEDS=0,1,2 ARMS=base,rep,add SEGMENTS=1 PRINT_R2=1] python wild-features/compare_small.py <data_dir> <forced_dir> <small_dir>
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


def main():
    d, fd, sd = (x.rstrip("/") + "/" for x in sys.argv[1:4])
    f0, _ = B.table(d, "train")
    g, _, _ = A.forced_table(d, fd, "train")
    h, bad, n = A.forced_table(d, sd, "train")
    assert bad == 0, f"{bad} small.en clips failed"
    hs = h[DEL].reindex(f0.index)
    assert hs.notna().sum().min() == g[DEL].reindex(f0.index).notna().sum().min(), "coverage differs from base.en"
    print(f"small.en clips {n}; corr with base.en: "
          + ", ".join(f"{c} {hs[c].corr(g[c].reindex(f0.index)):.3f}" for c in DEL), flush=True)
    variants = {"base": f0.join(g[DEL]),
                "rep": f0.join(hs),
                "add": f0.join(g[DEL]).join(hs.add_suffix("_small"))}
    orig = S.arm_tables

    def arm_tables(k, v4, X, sr, y, a, b):
        return orig("base", variants[k], X, sr, y, a, b)

    S.arm_tables = arm_tables
    os.environ.setdefault("ARMS", "base,rep,add")
    sys.argv = sys.argv[:3]
    S.main()


if __name__ == "__main__":
    main()
