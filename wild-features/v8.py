"""Wild Features v8: v7 + how much the child said in sentence repetition, ktea3 students only (issue #27).

Column: see v6.py (said_ktea3). CV vs v7 (compare_v7.py, same run): seeds 0-2 +0.0074, 90% [+0.0037, +0.0111], p 0.002,
13/15; seeds 3-5 +0.0042, p 0.042, 10/15; ktea3 +0.0100, wj4 -0.0002; school-grouped 0.169 -> 0.182.
Learners as in v7. Built with PriorLabs-TabPFN (TabPFN v2 weights). Each test student is predicted on their own.
  python wild-features/v8.py submit <data_dir> <out.csv>
kout-forced-v1-s*/ and kout-kid-phone-v1-s*/ sit next to <data_dir>. Prints aggregates only.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v4  # noqa: E402
import v6  # noqa: E402
import v7  # noqa: E402

if __name__ == "__main__":
    v4.table = v6.table
    v7.main()
