"""Private #86, screen only: speech segments per one-word clip (vad_onset.py), same item and score removed, against the errors of #79.
  python wild-features/nseg_screen.py <data_dir> <vad.parquet> <work_dir>      (aggregates only)
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kumo_member as K  # noqa: E402

E, P = [], []
for s in range(12, 21):
    y, k3, _, ref, (k,) = K.arms(sys.argv[3], s, ["kumo"])
    ids = pd.read_parquet(f"{sys.argv[3]}/kumo/{s}.parquet").index
    p = np.where(k3, k, ref)
    E.append(y - p), P.append(p)
e, p = np.mean(E, 0), np.mean(P, 0)
c = pd.read_csv(sys.argv[1] + "/train_clip_metadata.csv").merge(pd.read_parquet(sys.argv[2]), on="filename", validate="1:1")
c = c[c.item_score.notna()]
c["v"] = np.log1p(c.v_nseg)
g = ["task", "expected_text", "item_score"]
c["v"] -= c.groupby(g).v.transform("mean")
half = c.groupby("subject_id").cumcount() % 2
u = c.groupby("subject_id").v.mean().reindex(ids)
h = [c[half == i].groupby("subject_id").v.mean().reindex(ids) for i in (0, 1)]
r = h[0].corr(h[1])
print(f"clips {len(c)}, mean segments {c.v_nseg.mean():.2f}, students without a value {u.isna().sum()}, reliability {2 * r / (1 + r):.2f}")
rng, rest = np.random.default_rng(0), lambda a, b: a - np.polyval(np.polyfit(b, a, 1), b)
for n, j in (("ktea3", k3), ("wj4", ~k3)):
    j = j & u.notna().to_numpy()
    a, b = rest(e[j], p[j]), rest(u.to_numpy()[j], p[j])
    q = np.corrcoef(a, b)[0, 1]
    null = np.array([np.corrcoef(a, rng.permutation(b))[0, 1] for _ in range(10000)])
    print(f"{n} n {j.sum()} corr with the error {q:+.3f} (null sd {null.std():.3f}) two-sided p {(np.abs(null) >= abs(q)).mean():.4f}, "
          f"rank corr {pd.Series(a).corr(pd.Series(b), method='spearman'):+.3f}")
