"""Private #28: the one error type that survived the screen (screen_errors.py): sounds added in sentence repetition.

Arms (same run, same folds; average of Ridge and TabPFN v2):
  base = v5
  ins  = v5 + student mean of e_ins (added sounds / expected sounds) minus the train mean of the same sentence and score
Picked from 17 values on these same students, so this CV is optimistic (new seeds do not fix that).
  [SEEDS=0,1,2 SEGMENTS=1 PRINT_R2=1] python wild-features/compare_err.py <data_dir> <forced_dir> <read_dir>
Prints aggregates only.
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline as B  # noqa: E402
import compare_add as A  # noqa: E402
import compare_kid as K  # noqa: E402
import compare_sr as S  # noqa: E402
import error_types as X  # noqa: E402


def added(tr, x, index):
    tr, x = (v[v.task == "sentence_repetition"] for v in (tr, x))
    return X.adjusted(tr, x, "e_ins").groupby("subject_id").q.mean().rename("err_ins").to_frame().reindex(index)


def main():
    d, fd, rd = (x.rstrip("/") + "/" for x in sys.argv[1:4])
    f0, _ = B.table(d, "train")
    v4 = f0.join(A.forced_table(d, fd, "train")[0][K.DEL])
    c, a = pd.read_csv(d + "train_clip_metadata.csv"), pd.read_parquet(rd + "train.parquet")
    assert a.filename.is_unique and set(a.filename) == set(c.filename), "clips missing"
    t = X.table(c, a)
    ins = added(t, t, f0.index)
    print(f"students {ins.err_ins.notna().sum()}/{len(ins)}", flush=True)
    variants = {"base": v4, "ins": v4.join(ins)}
    orig = S.arm_tables
    S.arm_tables = lambda k, _, X_, sr, y, a_, b: orig("base", variants[k], X_, sr, y, a_, b)
    os.environ.setdefault("ARMS", "base,ins")
    sys.argv = sys.argv[:3]
    S.main()


if __name__ == "__main__":
    main()
