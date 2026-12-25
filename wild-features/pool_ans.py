"""Private #36: columns that carry the raw item answers, as further members of the candidate pool (pool.py).

Column sets, all on the same folds and in the same run:
  v5   the reference (v7's columns: v4 table + item_all, the Ridge column over the item rows)
  v5a  v5 + the +1/-1/0 answer columns of the train items
  v4a  the v4 table + the answer columns, without item_all (no hand-made summary of the items)
Learners: ridge, tabpfn, icl, dpt (compare_tfm.py), default settings. Conditions are in the issue, written before the run.
  SEED=0 python wild-features/pool_ans.py make <data_dir> <forced_dir> <out_dir>/0.parquet     (repeat per seed)
  python wild-features/pool_ans.py report <out_dir>
The parquet holds predictions per student: it stays outside the repo and is never logged. Prints aggregates only.
"""
import glob
import os
import sys
import time
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import KFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
L = ["ridge", "tabpfn", "icl", "dpt"]
SETS = ["v5", "v5a", "v4a"]
V7 = "v5:ridge+tabpfn+icl+dpt"
DONE = [V7, "v5:ridge+tabpfn", "v5:icl", "v5:tabpfn+dpt", "v5:tabpfn+icl"]  # v5-column versions already submitted


def make(d, fd, out):
    import compare_item as I
    import compare_tfm as T
    import pool
    f = pool.tables(d, fd, None, "v5")
    y = pd.read_csv(d + "train_labels.csv").set_index("subject_id").outcome_score.reindex(f.index)
    X, _ = I.item_rows(d, "train")
    X = X.reindex(f.index).fillna(0)
    ans = [c for c in X.columns if not c.endswith("#g")]
    seed = int(os.environ["SEED"])
    o, t0 = pd.DataFrame(index=f.index, columns=[f"{c}:{m}" for c in SETS for m in L], dtype=float), time.time()
    fold = np.zeros(len(f), int)
    for i, (a, b) in enumerate(KFold(5, shuffle=True, random_state=seed).split(X)):
        ca, cb = I.item_cols("item1", X, y, f.index[a], f.index[b])
        va, vb, xa, xb = f.iloc[a], f.iloc[b], X.iloc[a][ans], X.iloc[b][ans]
        t = {"v5": (va.join(ca), vb.join(cb)), "v5a": (va.join(ca).join(xa), vb.join(cb).join(xb)), "v4a": (va.join(xa), vb.join(xb))}
        for c, (fa, fb) in t.items():
            assert list(fa.columns) == list(fb.columns) and fa.shape[1] <= 500
            for m, p in T.predict(fa, y.iloc[a], fb).items():
                o.iloc[b, o.columns.get_loc(f"{c}:{m}")] = p
        fold[b] = i
        print(f"seed {seed} fold {i} {time.time() - t0:.0f}s", flush=True)
    assert o.notna().all().all()
    o.assign(y=y, fold=fold, ktea3=f.ktea3).to_parquet(out)


def report(pdir):
    o = {int(os.path.basename(f)[:-8]): pd.read_parquet(f) for f in glob.glob(f"{pdir}/*.parquet")}
    P = {f"{c}:{'+'.join(u)}": {s: x[[f"{c}:{m}" for m in u]].mean(axis=1).to_numpy() for s, x in o.items()}
         for c in SETS for n in range(1, 5) for u in combinations(L, n)}

    def r2(k, seeds, part=None):
        v = []
        for s in seeds:
            x = o[s]
            for i in range(5):
                m = (x.fold == i).to_numpy() & (True if part is None else (x.ktea3 == part).to_numpy())
                y = x.y.to_numpy()[m]
                v.append(1 - ((y - P[k][s][m]) ** 2).sum() / ((y - y.mean()) ** 2).sum())
        return np.array(v)

    def line(name, e):
        se = e.std(ddof=1) / len(e) ** 0.5
        h = stats.t.ppf(0.95, len(e) - 1) * se
        return f"{name} {e.mean():+.4f} [{e.mean() - h:+.4f}, {e.mean() + h:+.4f}] p {stats.t.sf(e.mean() / se, len(e) - 1):.4f} wins {(e > 0).sum()}/{len(e)}"

    for seeds in ([0, 1, 2], [3, 4, 5]):
        if not set(seeds) <= set(o):
            continue
        base = r2(V7, seeds)
        print(f"== seeds {seeds}: v7 {base.mean():.4f}")
        for c in ("v5a", "v4a"):
            k = V7.replace("v5:", c + ":")
            print(line(f"  {k} - v7", r2(k, seeds) - base), "|", line("ktea3", r2(k, seeds, 1) - r2(V7, seeds, 1)), "|",
                  line("wj4", r2(k, seeds, 0) - r2(V7, seeds, 0)))
        print("  single:", ", ".join(f"{c}:{m} {r2(f'{c}:{m}', seeds).mean():.4f}" for c in SETS for m in L))
    s0 = [s for s in (0, 1, 2) if s in o]
    cv = {k: r2(k, s0).mean() for k in P}
    ok = [k for k in P if k[:3] in ("v5a", "v4a") and cv[k] >= cv[V7] - 0.005]
    if {3, 4, 5} <= set(o):
        ok = [k for k in ok if r2(k, [3, 4, 5]).mean() >= r2(V7, [3, 4, 5]).mean() - 0.005]
    cor = {k: np.mean([np.corrcoef(P[k][s], P[V7][s])[0, 1] for s in o]) for k in P}
    ok = [k for k in ok if cor[k] < 0.99]
    y = o[s0[0]].y.to_numpy()
    rng = np.random.default_rng(0)
    W = np.stack([np.bincount(rng.choice(len(y), 180), minlength=len(y)) for _ in range(3000)]).astype(float)
    ss = W @ y ** 2 - (W @ y) ** 2 / 180
    S = {k: np.concatenate([1 - W @ (y - P[k][s]) ** 2 / ss for s in o]) for k in ok + DONE}
    best = np.max([S[k] for k in DONE], axis=0)
    print(f"{len(ok)} candidates kept; expected best of the submitted v5 versions {best.mean():.4f}")
    for i in range(min(8, len(ok))):
        k = max(ok, key=lambda j: np.maximum(best, S[j]).mean())
        best = np.maximum(best, S[k])
        ok.remove(k)
        print(f"{i + 1} {k:28s} CV {cv[k]:.4f} corr v7 {cor[k]:.3f} expected best {best.mean():.4f}")


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make(sys.argv[2].rstrip("/") + "/", sys.argv[3].rstrip("/") + "/", sys.argv[4])
    else:
        report(sys.argv[2])
