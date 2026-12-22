"""Wild Features v6: v5 + how much the child said in sentence repetition, ktea3 students only (issue #27).

The column: number of phonemes the children's speech model (drivendata/pasketti-phonetic, kid_phone.py) heard in each
sentence repetition clip, minus the train mean for the same sentence, averaged per student (compare_said.py). wj4 students
and students without a value get the mean of the train ktea3 students. All means come from train clips only.
Built with PriorLabs-TabPFN (TabPFN v2 weights). Each test student is predicted on its own.
  python wild-features/v6.py submit <data_dir> <out.csv>
The scores sit next to <data_dir> in kout-forced-v1-s*/ and kout-kid-phone-v1-s*/ (train.parquet, test.parquet).
Prints aggregates only (the repo and the Actions logs are public).
"""
import glob
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_said as C  # noqa: E402
import v4  # noqa: E402
import v5  # noqa: E402

v4_table = v4.table


def clips(d, part):
    fs = glob.glob(os.path.join(os.path.dirname(d.rstrip("/")), "kout-kid-phone-v1-s*", f"{part}.parquet"))
    assert len(fs) == 20, f"expected 20 shards, found {len(fs)}"
    a = pd.concat([pd.read_parquet(f) for f in fs])
    c = pd.read_csv(f"{d}{part}_clip_metadata.csv")
    x = c.merge(a, on="filename")
    assert a.filename.is_unique and len(x) == len(c), "clips missing"
    return x


def table(d, part):
    f, tr = v4_table(d, part), clips(d, "train")
    ref = v4_table(d, "train")
    fill = C.said(tr, tr, ref.index)[0].said_adj[ref.ktea3.astype(bool)].mean()
    adj = C.said(tr, clips(d, part), f.index)[0].said_adj
    v = adj.where(f.ktea3.astype(bool))
    print(f"{part}: said_ktea3 set for {v.notna().sum()}/{len(v)}, mean {v.mean():.3f} sd {v.std():.3f}, fill {fill:.3f}")
    return f.join(v.fillna(fill).rename("said_ktea3"))


if __name__ == "__main__":
    v4.table = table
    v5.main()
