"""Which versions to submit next, given that the final score is the best of everything submitted? Training students only.

Candidates: equal averages of one to three single models (held-out predictions saved for seeds 12-14). Allowed: R2 at most
0.005 below v7. Starting from what is already submitted, add the candidate that raises the expected best R2 the most when
groups of 180 students are drawn. To see how much of that is the choice itself, the list is also made on half of the
students and valued on the other half, against the same number of random allowed candidates.
  python wild-features/portfolio.py <work_dir> [n_add]
Prints aggregates only. Public scores are not used.
"""
import itertools
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import misfit as M  # noqa: E402

SEEDS, GROUP = (12, 13, 14), 180


def atoms(w, s):
    r = {k: pd.read_parquet(f"{w}/{k}/{s}.parquet") for k in ("shrunk", "ansn", "sep", "mlp5", "mlpsep", "tabm", "xrfm", "mlpans", "ebm", "tune", "nori", "kumo", "inner", "kumosep", "kumoans")}
    o = r["shrunk"]
    o.index = r["ansn"].index
    r = {k: x.reindex(o.index) for k, x in r.items()}
    assert all((x.y == o.y).all() and (x.fold == o.fold).all() for x in r.values())
    q = {f"v5:{m}": o[f"v5:{m}"] for m in M.L} | {f"m6:{m}": o[f"shr:{m}"] for m in M.L}
    q |= {f"v4a:{m}": r["ansn"][m] for m in ("ridge", "tabpfn", "icl")} | {f"s6:{m}": r["sep"][m] for m in M.L}
    q |= {"m6:mlp": r["mlp5"].mlp, "s6:mlp1": r["mlpsep"].mlp, "m6:tabm": r["tabm"].mlp, "s6:xrfm": r["xrfm"].mlp,
          "v4a:mlp": r["mlpans"].mlp, "m6:ebm": r["ebm"].mono, "m6:tune": r["tune"].tune, "m6r:nori": r["nori"].nori, "m6r:kumo": r["kumo"].kumo,
          "s6r:kumo": r["kumosep"].kumo, "v4a:kumo": r["kumoans"].kumo}
    q["_m6r"], q["_k3"] = r["inner"].thin, (o.ktea3 == 1).astype(float)  # not candidates: for the reference (#71, #79)
    return o.y.to_numpy(), pd.DataFrame(q)


def main():
    w, n_add = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 8
    D = [atoms(w, s) for s in SEEDS]
    y, A = D[0][0], [c for c in D[0][1].columns if c[0] != "_"]
    Q, N = np.stack([d[1].to_numpy() for d in D]), len(y)
    ix = {a: i for i, a in enumerate(D[0][1].columns)}

    def avg(groups):  # equal average of members, each the average of its models
        return np.mean([Q[:, :, [ix[a] for a in g]].mean(2) for g in groups], axis=0)

    def g(c, ls):
        return [f"{c}:{m}" for m in ls.split("+")]
    L4, v5, v4a = "ridge+tabpfn+icl+dpt", g("v5", "ridge+tabpfn+icl+dpt"), g("v4a", "ridge+tabpfn+icl")
    m6, s6 = g("m6", L4), g("s6", L4)
    done = {"v7": [v5], "v9": [["v5:icl"]], "v12": [g("v5", "tabpfn+dpt")], "v15": [g("v5", "tabpfn+icl")],
            "v16": [g("v5", "icl+dpt")], "v17": [g("v5", "tabpfn+icl+dpt")], "v18": [v4a], "v19": [g("v5", "ridge+icl")],
            "v20": [m6], "v21": [v5, v4a, m6], "v22": [v5, v4a, m6, s6], "v23": [["m6:icl"]], "v24": [["m6:dpt"]],
            "v26": [v5, v4a, m6, s6, ["m6:mlp"], ["s6:mlp1"]], "v27": [["m6:mlp"]], "v28": [["s6:mlp1"]]}
    cand = [c for k in (1, 2, 3) for c in itertools.combinations(A, k)]
    k3, kumo = Q[:, :, ix["_k3"]], Q[:, :, ix["m6r:kumo"]]

    def plus(p, n):  # Kumo as one more member for the ktea3 students only; n = members already averaged
        return np.where(k3 == 1, (n * p + kumo) / (n + 1), p)
    r6 = avg([v5, v4a, ["_m6r"], s6, ["m6:mlp"], ["s6:mlp1"]])
    special = {"reference (#79)": plus(r6, 6), "s6:icl / m6:mlp / s6:mlp1 / ktea3@m6r:kumo": plus(avg([["s6:icl"], ["m6:mlp"], ["s6:mlp1"]]), 3)}
    P = np.stack([avg(v) for v in done.values()] + [avg([list(c)]) for c in cand] + list(special.values()), axis=2)
    E = ((y[None, :, None] - P) ** 2).mean(0)  # student x version, averaged over seeds
    nd, names = len(done), list(done) + [" + ".join(c) for c in cand] + list(special)
    ref = P[:, :, names.index("v26")]
    corr = np.array([np.mean([np.corrcoef(P[s, :, j], ref[s])[0, 1] for s in range(len(D))]) for j in range(P.shape[2])])

    def scores(k, rng, b):  # R2 of every version on b groups of GROUP students drawn from k
        i = rng.choice(k, (b, GROUP), replace=True)
        W = np.zeros((b, N))
        np.add.at(W, (np.repeat(np.arange(b), GROUP), i.ravel()), 1)
        return 1 - (W @ E) / ((y[i] - y[i].mean(1, keepdims=True)) ** 2).sum(1)[:, None]

    def pick(k, R):
        r2 = 1 - E[k].sum(0) / ((y[k] - y[k].mean()) ** 2).sum()
        ok = np.flatnonzero((r2 >= r2[0] - 0.005) & (np.arange(len(r2)) >= nd))
        best, out = R[:, :nd].max(1), []
        for _ in range(n_add):
            v = np.maximum(best[:, None], R[:, ok]).mean(0)
            j = ok[v.argmax()]
            out.append((j, v.max() - best.mean()))
            best = np.maximum(best, R[:, j])
        return out, ok, r2
    rng, a = np.random.default_rng(0), np.arange(N)
    R = scores(a, rng, 2000)
    out, ok, r2 = pick(a, R)
    print(f"{len(cand)} candidates, {len(ok)} allowed; expected best of the {nd} submitted {R[:, :nd].max(1).mean():.4f}, v26 alone {R[:, names.index('v26')].mean():.4f}")
    for j, v in out:
        print(f"  +{v:.4f}  {names[j]:34s} R2 {r2[j]:.4f} (v7 {r2[0]:.4f}) corr with v26 {corr[j]:.3f}")
    t = []
    for _ in range(40):
        h = rng.permutation(N)
        for p, q in ((h[:N // 2], h[N // 2:]), (h[N // 2:], h[:N // 2])):
            o, ok, _ = pick(p, scores(p, rng, 400))
            S = scores(q, rng, 400)
            b = S[:, :nd].max(1)
            t.append([np.maximum(b, S[:, z].max(1)).mean() - b.mean() for z in
                      ([j for j, _ in o], rng.choice(ok, n_add, replace=False))] + [sum(v for _, v in o)])
    t = np.array(t)
    print(f"{n_add} more versions, chosen on one half: gain of the expected best there {t[:, 2].mean():+.4f}, on the other half "
          f"{t[:, 0].mean():+.4f} (sd {t[:, 0].std():.4f}); random allowed versions {t[:, 1].mean():+.4f}")


if __name__ == "__main__":
    main()
