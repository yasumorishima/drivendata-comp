"""Private #38: misfit of a student's answers to a one-parameter model (misses easy items, gets hard ones).

Three values x three tasks x three groups (all, ktea3, wj4) = 27 columns. Item difficulties and the choice of the one column
(largest |rank correlation| x sqrt(n) with the inner 5-fold Ridge residual) use the outer fold's training students only.
A student's ability is fitted from their own answers with those difficulties. Prints aggregates only.
  python wild-features/misfit.py <data_dir> <forced_dir> [seeds, e.g. 0,1,2]                    # Ridge stage
  python wild-features/misfit.py <data_dir> <forced_dir> <seed> <out_dir>                       # all four learners, saves
  python wild-features/misfit.py report <ans_dir> <out_dir> [seeds]                             # v7 + column - v7 (pool_ans.py folds)
The saved predictions are per student: they stay outside the repo.
"""
import os
import sys
from collections import Counter

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import KFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline as B  # noqa: E402
import compare_item as I  # noqa: E402
import pool  # noqa: E402

L = ["ridge", "tabpfn", "icl", "dpt"]


def difficulty(x):
    """Item difficulties (items x 0/1/nan matrix, rows = training students), weak normal priors."""
    k, v = x.notna().to_numpy(), x.fillna(0).to_numpy()
    t, b = np.zeros(len(x)), np.zeros(x.shape[1])
    for _ in range(60):
        t = ability(k, v, b, t, 1)
        p = 1 / (1 + np.exp(-(t[:, None] - b)))
        b = b - (((v - p) * k).sum(0) + 0.1 * b) / ((p * (1 - p) * k).sum(0) + 0.1)
    return b


def ability(k, v, b, t, n):
    for _ in range(n):
        p = 1 / (1 + np.exp(-(t[:, None] - b)))
        t = t + (((v - p) * k).sum(1) - t) / ((p * (1 - p) * k).sum(1) + 1)
    return t


def values(x, tr):
    b = difficulty(x.loc[tr])
    k, v = x.notna().to_numpy(), x.fillna(0).to_numpy()
    t = ability(k, v, b, np.zeros(len(x)), 60)
    p = 1 / (1 + np.exp(-(t[:, None] - b)))
    w, e, n = p * (1 - p) * k, (v - p) * k, k.sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        bm = (b * k).sum(1) / n
        d = (b - bm[:, None]) * k
        o = {"outfit": (e ** 2 / np.where(k, p * (1 - p), 1)).sum(1) / n, "infit": (e ** 2).sum(1) / w.sum(1),
             "slope": np.where((n > 4) & ((d ** 2).sum(1) > 0.01 * n), (d * e).sum(1) / (d ** 2).sum(1), np.nan)}
    return {q: pd.Series(z, index=x.index).replace([np.inf, -np.inf], np.nan) for q, z in o.items()}


def main():
    d, fd = (x.rstrip("/") + "/" for x in sys.argv[1:3])
    seeds = [int(s) for s in (sys.argv[3] if len(sys.argv) > 3 else "0,1,2").split(",")]
    f = pool.tables(d, fd, None, "v5")
    y = pd.read_csv(d + "train_labels.csv").set_index("subject_id").outcome_score.reindex(f.index).astype(float)
    X = I.item_rows(d, "train")[0].reindex(f.index).fillna(0)
    c = pd.read_csv(d + "train_clip_metadata.csv")
    c = c[c.item_score.notna()]
    M = {t: g.pivot_table(index="subject_id", columns="expected_text", values="item_score").reindex(f.index) for t, g in c.groupby("task")}
    r, pick, out = {}, [], sys.argv[4] if len(sys.argv) > 4 else None
    if out:
        import compare_tfm as T
        oof = pd.DataFrame({"fold": 0, **{m: 0.0 for m in L}}, index=f.index)
    for s in seeds:
        for i, (a, b) in enumerate(KFold(5, shuffle=True, random_state=s).split(X)):
            ia, ib = f.index[a], f.index[b]
            res = pd.Series(0.0, index=ia)
            for p, q in KFold(5, shuffle=True, random_state=100 + s).split(ia):
                ca, cb = I.item_cols("item1", X, y, ia[p], ia[q])
                res[ia[q]] = y[ia[q]] - B.fit_predict(f.loc[ia[p]].join(ca), y[ia[p]], f.loc[ia[q]].join(cb))
            best = (0, None, None)
            for t, x in M.items():
                x = x.loc[:, x.loc[ia].notna().sum() > 0]
                for v, z in values(x, ia).items():
                    for g, m in (("all", f.ktea3 >= 0), ("ktea3", f.ktea3 == 1), ("wj4", f.ktea3 == 0)):
                        u = z.where(m)
                        k = u.loc[ia].notna()
                        n = k.sum()
                        if n > 40:
                            h = abs(stats.spearmanr(u.loc[ia][k], res[k])[0]) * n ** 0.5
                            if h > best[0]:
                                best = (h, f"{t} {v} {g}", ((u - u.loc[ia].mean()) / u.loc[ia].std()).fillna(0))
            pick.append(best[1])
            ca, cb = I.item_cols("item1", X, y, ia, ib)
            fa, fb = f.loc[ia].join(ca), f.loc[ib].join(cb)
            po = B.fit_predict(fa, y[ia], fb)
            pn = B.fit_predict(fa.join(best[2].rename("misfit")), y[ia], fb.join(best[2].rename("misfit")))
            if out:
                q = T.predict(fa.join(best[2].rename("misfit")), y[ia], fb.join(best[2].rename("misfit")))
                assert np.allclose(q["ridge"], pn)
                oof.loc[ib, "fold"] = i
                for m in L:
                    oof.loc[ib, m] = q[m]
                print(f"seed {s} fold {i}: picked {best[1]}", flush=True)
            t_, kt = y[ib].to_numpy(), f.ktea3[ib].to_numpy()
            for n, g in (("all", kt == kt), ("ktea3", kt == 1), ("wj4", kt == 0)):
                v = ((t_[g] - t_[g].mean()) ** 2).sum()
                r.setdefault(n, []).append([1 - ((t_[g] - q[g]) ** 2).sum() / v for q in (po, pn)])
    if out:
        assert len(seeds) == 1
        oof.to_parquet(f"{out}/{seeds[0]}.parquet")
    print("picked:", dict(Counter(pick)))
    show(r, "ridge")


def show(r, name):
    for n, x in r.items():
        x = np.array(x)
        e = x[:, 1] - x[:, 0]
        se = e.std(ddof=1) / len(e) ** 0.5
        h = stats.t.ppf(0.95, len(e) - 1) * se
        print(f"{name:6s} {n:5s} base {x[:, 0].mean():.4f} diff {e.mean():+.4f} [{e.mean() - h:+.4f}, {e.mean() + h:+.4f}] "
              f"p {stats.t.sf(e.mean() / se, len(e) - 1):.4f} wins {(e > 0).sum()}/{len(e)}")


def report():
    ad, od = sys.argv[2:4]
    seeds = [int(s) for s in (sys.argv[4] if len(sys.argv) > 4 else "0,1,2").split(",")]
    r = {}
    for s in seeds:
        o, n = pd.read_parquet(f"{ad}/{s}.parquet"), pd.read_parquet(f"{od}/{s}.parquet")
        n = n.reindex(o.index)
        assert (o.fold == n.fold).all()
        for i in range(5):
            for g, k in (("all", o.ktea3 >= 0), ("ktea3", o.ktea3 == 1), ("wj4", o.ktea3 == 0)):
                k = (k & (o.fold == i)).to_numpy()
                t = o.y.to_numpy()[k]
                for m, ls in (("v7", L), *((x, [x]) for x in L)):
                    q = (o[[f"v5:{x}" for x in ls]].mean(axis=1).to_numpy()[k], n[ls].mean(axis=1).to_numpy()[k])
                    r.setdefault(m, {}).setdefault(g, []).append([1 - ((t - z) ** 2).sum() / ((t - t.mean()) ** 2).sum() for z in q])
    for m in r:
        show(r[m], m)


if __name__ == "__main__":
    report() if sys.argv[1] == "report" else main()
