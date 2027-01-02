"""How optimistic is the CV of v26? Repeat the adoption of members on half of the students, measure the gain on the others.

Start from v7; the members tried so far (saved held-out predictions, seeds 12-14) come in the order they were tried and are
added to the equal average when the 15 fold x seed pairs of half A give mean > 0 and p < 0.10. The gain over v7 is then
measured on half A (optimistic) and on half B (not used by the choice). Not removed: the members themselves (columns, learners) were designed after looking at all 541 students.
  python wild-features/half_check.py <work_dir> [n_splits]
Prints aggregates only.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import misfit as M  # noqa: E402

SEEDS = (12, 13, 14)
ORDER = ["ans", "m6", "s6", "mlp5", "tabm", "mlpans", "xrfm", "mlpsep", "twin", "ebm", "clip", "said", "thin"]
V26 = ["ans", "m6", "s6", "mlp5", "mlpsep"]


def load(w, s):
    r = {k: pd.read_parquet(f"{w}/{k}/{s}.parquet") for k in
         ("shrunk", "ansn", "sep", "mlp5", "tabm", "mlpans", "xrfm", "mlpsep", "twin", "ebm", "clip", "said", "thin")}
    o = r["shrunk"]
    o.index = r["ansn"].index
    for k, x in r.items():
        r[k] = x = x.reindex(o.index)
        assert (x.fold == o.fold).all() and (x.y == o.y).all(), k
    q = {"v7": o[[f"v5:{m}" for m in M.L]].mean(axis=1), "ans": r["ansn"][["ridge", "tabpfn", "icl"]].mean(axis=1),
         "m6": o[[f"shr:{m}" for m in M.L]].mean(axis=1), "s6": r["sep"][M.L].mean(axis=1), "twin": r["twin"].twin,
         "ebm": r["ebm"].mono, "clip": r["clip"][M.L].mean(axis=1), "said": r["said"].said, "thin": r["thin"].thin}
    q |= {k: r[k].mlp for k in ("mlp5", "tabm", "mlpans", "xrfm", "mlpsep")}
    return o.y.to_numpy(), o.fold.to_numpy(), o.ktea3.to_numpy() == 1, pd.DataFrame(q)


def main():
    w, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    D = [load(w, s) for s in SEEDS]
    y, k3 = D[0][0], D[0][2]
    names = ["v7", *ORDER]
    Q = np.stack([d[3][names].to_numpy() for d in D])  # seed x student x member
    F = np.stack([d[1] for d in D])
    N = len(y)

    def pred(ms):
        return Q[:, :, [names.index(m) for m in ms]].mean(axis=2)

    def r2(p, k):  # mean over seeds of R2 on the students k
        return np.mean([1 - ((y - p[s])[k] ** 2).sum() / ((y[k] - y[k].mean()) ** 2).sum() for s in range(len(D))])

    def pairs(p, k):
        out = []
        for s in range(len(D)):
            for i in range(5):
                j = k & (F[s] == i)
                out.append(1 - ((y - p[s])[j] ** 2).sum() / ((y[j] - y[j].mean()) ** 2).sum())
        return np.array(out)

    def choose(k):
        ms = ["v7"]
        old = pairs(pred(ms), k)
        for m in ORDER:
            new = pairs(pred(ms + [m]), k)
            e = new - old
            if e.mean() > 0 and stats.t.sf(e.mean() / (e.std(ddof=1) / len(e) ** .5), len(e) - 1) < 0.10:
                ms, old = ms + [m], new
        return ms

    base, v26 = pred(["v7"]), pred(["v7", *V26])
    a = np.ones(N, bool)
    print("all students: chosen", choose(a), f"v7 {r2(base, a):.4f} v26 {r2(v26, a):.4f}")
    rng, rows, cnt = np.random.default_rng(0), [], {m: 0 for m in ORDER}
    for _ in range(n):
        A = np.zeros(N, bool)
        A[rng.permutation(N)[: N // 2]] = True
        for A in (A, ~A):
            ms = choose(A)
            p = pred(ms)
            for m in ms[1:]:
                cnt[m] += 1
            rows.append([r2(p, A) - r2(base, A), r2(p, ~A) - r2(base, ~A), r2(v26, ~A) - r2(base, ~A), len(ms) - 1])
    t = np.array(rows)
    print(f"{n} splits, both ways. gain over v7: on the half that chose {t[:, 0].mean():+.4f}, on the other half "
          f"{t[:, 1].mean():+.4f} (sd of one half {t[:, 1].std():.4f}, above 0 in {(t[:, 1] > 0).mean():.0%}); "
          f"v26 as it is {t[:, 2].mean():+.4f}; members added {t[:, 3].mean():.1f}")
    print("how often each member was added:", {m: f"{c / (2 * n):.0%}" for m, c in cnt.items()})
    print("students resampled (the unit that the public score varies by), 90%:")
    B = rng.integers(0, N, (4000, N))
    steps = [("v22 - v7", ["v7"], ["v7", *V26[:3]]), ("v25 - v22", ["v7", *V26[:3]], ["v7", *V26[:4]]),
             ("v26 - v25", ["v7", *V26[:4]], ["v7", *V26]), ("v26 - v7", ["v7"], ["v7", *V26]),
             ("v26 - v22", ["v7", *V26[:3]], ["v7", *V26]), ("m6:mlp - v7", ["v7"], ["mlp5"]), ("s6:mlp - v7", ["v7"], ["mlpsep"])]
    for name, u, v in steps:
        d = (((y - pred(u)) ** 2) - ((y - pred(v)) ** 2)).mean(axis=0)
        for g, k in (("all", a), ("ktea3", k3), ("wj4", ~k3)):
            z = (d * k)[B].sum(1) / np.array([((y[b][k[b]] - y[b][k[b]].mean()) ** 2).sum() for b in B])
            print(f"  {name:12s} {g:5s} {(d * k).sum() / ((y[k] - y[k].mean()) ** 2).sum():+.4f} "
                  f"[{np.quantile(z, .05):+.4f}, {np.quantile(z, .95):+.4f}] P(<=0) {(z <= 0).mean():.3f}")


if __name__ == "__main__":
    main()
