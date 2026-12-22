"""Wild Features v9: the v5 columns, TabICL v2 alone (tabicl==2.2.1, BSD-3).

A different model of about the same CV as v7 (compare_tfm.py, 30 folds: v7 0.2418, TabICL alone 0.2392; school-grouped
0.1693 and 0.1696). Phase 1 uses the best private score over all submissions, so models that err differently are worth
entering. No TabPFN in this version. Each test student is predicted from their own row and the training rows only.
  python wild-features/v9.py submit <data_dir> <out.csv>
Prints aggregates only.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v7  # noqa: E402

if __name__ == "__main__":
    v7.main(use=("icl",))
