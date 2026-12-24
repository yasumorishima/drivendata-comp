"""Order the candidate pool (pool.py) for daily submissions.

Candidates: average of any set of learners on one column set, kept if the mean CV R2 is within 0.005 of v7. Order: greedy,
each step adds the candidate that raises the expected best R2 over bootstrap samples of the training students most, given
what was already submitted. Uses train out-of-fold predictions only, never the leaderboard.
  python wild-features/pool_pick.py <pool_dir> [how_many]
Prints aggregates only.
"""
import glob
import os
import sys
from itertools import combinations

import numpy as np
import pandas as pd

DONE = ["v5:ridge+tabpfn", "v5:ridge+tabpfn+icl+dpt", "v8:ridge+tabpfn+icl+dpt", "v5:icl"]  # v5, v7, v8, v9
L = ["ridge", "tabpfn", "icl", "dpt", "gp"]


def main():
    pd_, m = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 15
    P, cv = {}, {}
    seeds = sorted({os.path.basename(f)[3:-8] for f in glob.glob(f"{pd_}/*.parquet")})
    for c in ("v5", "v8", "v3"):
        o = [pd.read_parquet(f"{pd_}/{c}-{s}.parquet") for s in seeds]
        y = o[0].y.to_numpy()
        for n in range(1, 6):
            for u in combinations(L, n):
                q = [x[list(u)].mean(axis=1).to_numpy() for x in o]
                k = f"{c}:{'+'.join(u)}"
                P[k] = np.stack(q)
                cv[k] = np.mean([1 - ((y - v)[f == i] ** 2).sum() / ((y[f == i] - y[f == i].mean()) ** 2).sum()
                                 for v, f in zip(q, [x.fold.to_numpy() for x in o]) for i in range(5)])
    ref = "v5:ridge+tabpfn+icl+dpt"
    keep = [k for k in P if cv[k] >= cv[ref] - 0.005 or k in DONE]
    rng = np.random.default_rng(0)
    W = np.stack([np.bincount(rng.choice(len(y), 180), minlength=len(y)) for _ in range(3000)]).astype(float)
    mu = W @ y / 180
    ss = W @ y ** 2 - 180 * mu ** 2
    S = {k: np.concatenate([1 - W @ (y - v) ** 2 / ss for v in P[k]]) for k in keep}  # samples x seeds
    best = np.max([S[k] for k in DONE], axis=0)
    r = lambda k, j: np.mean([np.corrcoef(a, b)[0, 1] for a, b in zip(P[k], P[j])])  # noqa: E731
    print(f"{len(P)} candidates, {len(keep)} kept; v7 CV {cv[ref]:.4f}, expected R2 {S[ref].mean():.4f}; best of submitted {best.mean():.4f}")
    left = [k for k in keep if k not in DONE]
    for i in range(min(m, len(left))):
        k = max(left, key=lambda j: np.maximum(best, S[j]).mean())
        best = np.maximum(best, S[k])
        left.remove(k)
        print(f"{i + 1:2d} {k:32s} CV {cv[k]:.4f}  corr v7 {r(k, ref):.3f}  expected best {best.mean():.4f}")
    print("top CV:", ", ".join(f"{k} {cv[k]:.4f}" for k in sorted(cv, key=cv.get)[::-1][:8]))


if __name__ == "__main__":
    main()
