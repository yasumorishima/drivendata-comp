"""How optimistic is the CV of said_ktea3? The whole choice of the column is repeated inside each training fold.

For each outer fold (same folds as pool.py), on its training students only: inner 5-fold residuals of v5 (Ridge); pick the
largest |correlation| among 20 student means (5 scores of kid_phone.py x all clips and 3 tasks); take out the sentence /
word means; keep it for everybody, ktea3 only or wj4 only, whichever has the largest |r| sqrt(n); fill the rest with the
training mean. Then Ridge, TabICL v2 and the Gaussian process are fitted with that column added to v5.
Arms: v5 (no column), fixed (said_ktea3 = the v8 columns), nested. Item means use train clips without labels.
  python wild-features/nested_said.py <data_dir> <forced_dir> <kid_dir> <seed> <out.parquet>
  python wild-features/nested_said.py report <out.parquet> ...
The outputs hold predictions per student: they stay outside the repo. Prints aggregates only.
"""
import os
import sys
from collections import Counter

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import KFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

VALS = ["k_dist", "k_fit", "k_conf", "k_n", "k_span"]


def adjusted(x, v, index):
    """Student mean of v minus the mean of the same item (pulled towards the task mean with the weight of 10 clips)."""
    x = x[x[v].notna()]
    m = x.groupby("task")[v].transform("mean")
    g = x.groupby(["task", "expected_text"])[v]
    item = (g.transform("sum") + 10 * m) / (g.transform("size") + 10)
    return ((x[v] - item) / x[v].std()).groupby(x.subject_id).mean().reindex(index)


def corr(a, b):
    k = a.notna()
    return (float(np.corrcoef(a[k], b[k])[0, 1]), int(k.sum())) if k.sum() > 20 and a[k].std() > 0 else (0.0, 1)


def choose(raw, adj, res, ktea3):
    key = max(raw, key=lambda k: abs(corr(raw[k].reindex(res.index), res)[0]))
    s = {"all": ktea3 >= 0, "ktea3": ktea3 == 1, "wj4": ktea3 == 0}

    def power(n):
        r, k = corr(adj[key].where(s[n]).reindex(res.index), res)
        return abs(r) * k ** .5
    who = max(s, key=power)
    col = adj[key].where(s[who])
    return key, who, col.fillna(col.reindex(res.index).mean()).rename("picked")


def main():
    import baseline as B
    import compare_item as I
    import compare_kid as K
    import compare_tfm as T
    import pool
    d, fd, kd = (x.rstrip("/") + "/" for x in sys.argv[1:4])
    seed = int(sys.argv[4])
    f5, f8 = pool.tables(d, fd, kd, "v5"), pool.tables(d, fd, kd, "v8")
    y = pd.read_csv(d + "train_labels.csv").set_index("subject_id").outcome_score.reindex(f5.index).astype(float)
    X = I.item_rows(d, "train")[0].reindex(f5.index).fillna(0)
    c = K.clips(d, kd, "train")[0].replace([np.inf, -np.inf], np.nan)
    raw, adj = {}, {}
    for v in VALS:
        for t in ["all", *B.TASKS]:
            x = c if t == "all" else c[c.task == t]
            raw[v, t] = x.groupby("subject_id")[v].mean().reindex(f5.index)
            adj[v, t] = adjusted(x, v, f5.index)
    assert len(raw) == 20
    ref = f8.said_ktea3[f8.ktea3 == 1]
    print(f"check: adj k_n sentence_repetition vs said_ktea3 {adj['k_n', 'sentence_repetition'][ref.index].corr(ref):.4f}", flush=True)
    o = pd.DataFrame({"seed": seed, "fold": 0, "y": y, "ktea3": f5.ktea3, "picked": ""}, index=f5.index)
    for i, (a, b) in enumerate(KFold(5, shuffle=True, random_state=seed).split(X)):
        ia, ib = f5.index[a], f5.index[b]
        res = pd.Series(0.0, index=ia)
        for p, q in KFold(5, shuffle=True, random_state=100 + seed).split(ia):
            ca, cb = I.item_cols("item1", X, y, ia[p], ia[q])
            res[ia[q]] = y[ia[q]] - B.fit_predict(f5.loc[ia[p]].join(ca), y[ia[p]], f5.loc[ia[q]].join(cb))
        key, who, col = choose(raw, adj, res, f5.ktea3)
        ca, cb = I.item_cols("item1", X, y, ia, ib)
        o.loc[ib, "fold"], o.loc[ib, "picked"] = i, f"{key[0]} {key[1]} {who}"
        for arm, f in (("v5", f5), ("fixed", f8), ("nested", f5.join(col))):
            fa, fb = f.loc[ia].join(ca), f.loc[ib].join(cb)
            o.loc[ib, arm + ":ridge"] = B.fit_predict(fa, y[ia], fb)
            o.loc[ib, arm + ":icl"] = T.icl(fa, y[ia])(fb)
            o.loc[ib, arm + ":gp"] = pool.gp(fa, y[ia], fb)
        print(f"seed {seed} fold {i}: picked {key[0]} {key[1]} {who}", flush=True)
    o.reset_index(drop=True).to_parquet(sys.argv[5])


def report():
    o = pd.concat([pd.read_parquet(p) for p in sys.argv[2:]])
    pick = o.groupby(["seed", "fold"]).picked.first()
    print("picked:", dict(Counter(pick)))
    use = {"icl+gp": ["icl", "gp"], "ridge": ["ridge"], "icl": ["icl"], "gp": ["gp"]}
    for name, ls in use.items():
        for seg, z in (("all", o), ("ktea3", o[o.ktea3 == 1]), ("wj4", o[o.ktea3 == 0])):
            R = {arm: np.array([1 - ((g.y - g[[f"{arm}:{x}" for x in ls]].mean(axis=1)) ** 2).sum() / ((g.y - g.y.mean()) ** 2).sum()
                                for _, g in z.groupby(["seed", "fold"])]) for arm in ("v5", "fixed", "nested")}
            t = f"{name:7s}{seg:6s} " + " ".join(f"{k} {v.mean():.4f}" for k, v in R.items())
            for p, q in (("fixed", "v5"), ("nested", "v5"), ("fixed", "nested")):
                e = R[p] - R[q]
                n = len(e)
                se = (e.var(ddof=1) * (1 / n + 1 / 4)) ** .5  # Nadeau-Bengio: test/train size = 1/4
                h = stats.t.ppf(.95, n - 1) * se
                t += f" | {p}-{q} {e.mean():+.4f} [{e.mean() - h:+.4f}, {e.mean() + h:+.4f}] {(e > 0).sum()}/{n}"
            print(t)


if __name__ == "__main__":
    report() if sys.argv[1] == "report" else main()
