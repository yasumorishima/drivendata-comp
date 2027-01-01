"""Private #52: a version with all 15 audio values, trained on its own, as a 5th member of v22.

Columns: v5 + the five values of the children's speech model (kid_phone.py) x three tasks. Each clip value has the mean of
the same item on the training side of the fold taken off, then the student mean; gaps get the training median.
All 15 are used, none picked (#34). Four learners, equal average.

  python wild-features/audio_member.py <data_dir> <forced_dir> <seed> <out_dir> <kid_dir>
  python wild-features/audio_member.py report <shrunk_dir> <ans_fold_dir> <separate_dir> <out_dir> [seeds]
Saved predictions are per student: they stay outside the repo. Prints aggregates only.
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_item as I  # noqa: E402
import compare_tfm as T  # noqa: E402
import misfit as M  # noqa: E402
import pool  # noqa: E402

K = ["k_dist", "k_fit", "k_conf", "k_n", "k_span"]


def audio(x, ia, index):
    """x: clip rows with the K values. Item means and fill values come from the students ia only."""
    x = x.replace([np.inf, -np.inf], np.nan)
    tr = x[x.subject_id.isin(ia)]
    key = ["task", "expected_text"]
    ref = x[key].merge(tr.groupby(key)[K].mean().reset_index(), on=key, how="left")[K].to_numpy()
    z = x[["subject_id", "task"]].join(x[K] - ref)
    z = z.groupby(["subject_id", "task"])[K].mean().unstack()
    z.columns = [f"{a}_{b}" for a, b in z.columns]
    z = z.reindex(index)
    assert z.shape[1] == 15
    return z.fillna(z.loc[ia].median())


def main():
    d, fd, s, out = sys.argv[1].rstrip("/") + "/", sys.argv[2].rstrip("/") + "/", int(sys.argv[3]), sys.argv[4]
    f = pool.tables(d, fd, None, "v5")
    y = pd.read_csv(d + "train_labels.csv").set_index("subject_id").outcome_score.reindex(f.index).astype(float)
    X = I.item_rows(d, "train")[0].reindex(f.index).fillna(0)
    a = pd.read_parquet(sys.argv[5].rstrip("/") + "/train.parquet")
    x = pd.read_csv(d + "train_clip_metadata.csv").merge(a, on="filename", validate="one_to_one")
    assert len(x) == len(a)
    o = pd.DataFrame({"fold": 0, "y": y, "ridge": 0.0, "tabpfn": 0.0, "icl": 0.0, "dpt": 0.0}, index=f.index)
    for i, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=s).split(X)):
        ia, ib = f.index[tr], f.index[te]
        ca, cb = I.item_cols("item1", X, y, ia, ib)
        z = audio(x, ia, f.index)
        o.loc[ib, "fold"] = i
        for m, v in T.predict(f.loc[ia].join(ca).join(z), y[ia], f.loc[ib].join(cb).join(z)).items():
            o.loc[ib, m] = v
        print(f"seed {s} fold {i}", flush=True)
    o.to_parquet(f"{out}/{s}.parquet")


def report():
    r = {}
    for s in [int(x) for x in (sys.argv[6] if len(sys.argv) > 6 else "6,7,8").split(",")]:
        o, n, e, h = (pd.read_parquet(f"{sys.argv[k]}/{s}.parquet") for k in (2, 3, 4, 5))
        o.index = n.index
        e, h = e.reindex(n.index), h.reindex(n.index)
        for w in (n, e, h):
            assert (o.fold == w.fold).all() and (o.y == w.y).all()
        v7, m6 = (o[[f"{c}:{m}" for m in M.L]].mean(axis=1) for c in ("v5", "shr"))
        v22 = (v7 + n[["ridge", "tabpfn", "icl"]].mean(axis=1) + m6 + e[M.L].mean(axis=1)) / 4
        q = h[M.L].mean(axis=1)
        print(f"seed {s} corr of a5 with v22 {np.corrcoef(q, v22)[0, 1]:.4f}, v7 {np.corrcoef(q, v7)[0, 1]:.4f}")
        for name, old, new in (("v22+a5 - v22", v22, (4 * v22 + q) / 5), ("a5 - v22", v22, q), ("a5 - v7", v7, q)):
            for i in range(5):
                for g, k in (("all", o.ktea3 >= 0), ("ktea3", o.ktea3 == 1), ("wj4", o.ktea3 == 0)):
                    k = k & (o.fold == i)
                    v = ((o.y[k] - o.y[k].mean()) ** 2).sum()
                    r.setdefault(name, {}).setdefault(g, []).append([1 - ((o.y - p)[k] ** 2).sum() / v for p in (old, new)])
    for k in r:
        M.show(r[k], k)


if __name__ == "__main__":
    {"report": report}.get(sys.argv[1], main)()
