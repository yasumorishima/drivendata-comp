"""Do the Gaussian process and said_ktea3 still help on students of unseen schools? Many random school splits.

Each split sends every school to one of 5 folds at random; R2 is pooled over all out-of-fold students of the split.
Splits reuse the same students, so the spread across splits is not a test: the interval comes from resampling schools.
  python wild-features/school_split.py <data_dir> <forced_dir> <kid_dir> <v5|v8> <first_split> <last_split> <out.parquet>
  python wild-features/school_split.py report <out.parquet> ...
The outputs hold predictions per student: they stay outside the repo. Prints aggregates only.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def make():
    import compare_item as I
    import compare_tfm as T
    import pool
    d, fd, kd = (x.rstrip("/") + "/" for x in sys.argv[1:4])
    cols, lo, hi = sys.argv[4], int(sys.argv[5]), int(sys.argv[6])
    f = pool.tables(d, fd, kd, cols)
    y = pd.read_csv(d + "train_labels.csv").set_index("subject_id").outcome_score.reindex(f.index)
    g = pd.read_csv(d + "train_student_metadata.csv").set_index("subject_id").school_id.reindex(f.index)
    assert g.notna().all()
    X = I.item_rows(d, "train")[0].reindex(f.index).fillna(0)
    out = []
    for s in range(lo, hi):
        u = np.random.default_rng(s).permutation(np.unique(g))
        fold = g.map({k: i % 5 for i, k in enumerate(u)}).to_numpy()
        o = pd.DataFrame({"split": s, "fold": fold, "y": y, "school": pd.factorize(g)[0], "ktea3": f.ktea3}, index=f.index)
        for i in range(5):
            a, b = np.flatnonzero(fold != i), np.flatnonzero(fold == i)
            ca, cb = I.item_cols("item1", X, y, f.index[a], f.index[b])
            fa, fb = f.iloc[a].join(ca), f.iloc[b].join(cb)
            o.loc[f.index[b], cols + ":icl"] = T.icl(fa, y.iloc[a])(fb)
            o.loc[f.index[b], cols + ":gp"] = pool.gp(fa, y.iloc[a], fb)
        o[cols + ":icl+gp"] = (o[cols + ":icl"] + o[cols + ":gp"]) / 2
        out.append(o.reset_index(drop=True).rename_axis("row").reset_index())
        print(cols, "split", s, "done", flush=True)
    pd.concat(out).to_parquet(sys.argv[7])


def report():
    t = {}
    for p in sys.argv[2:]:
        x = pd.read_parquet(p)
        t.setdefault([c for c in x if ":" in c][0][:2], []).append(x)
    a, b = (pd.concat(t[k]).set_index(["split", "row"]).sort_index() for k in ("v5", "v8"))
    assert a.index.equals(b.index) and (a.fold == b.fold).all()
    o = a.join(b[[c for c in b if ":" in c]])
    n, k = len(o.index.unique("row")), len(o.index.unique("split"))
    y, sch = o.y.to_numpy()[:n], o.school.to_numpy()[:n]
    E = {c: ((o[c] - o.y) ** 2).to_numpy().reshape(k, n) for c in o if ":" in c}
    ns, rng = sch.max() + 1, np.random.default_rng(0)
    W = np.stack([np.bincount(rng.integers(0, ns, ns), minlength=ns)[sch] for _ in range(4000)]).astype(float)
    ss = W @ y ** 2 - (W @ y) ** 2 / W.sum(1)
    tot = ((y - y.mean()) ** 2).sum()
    print(f"{n} students, {ns} schools, {k} splits")
    for c in E:
        r = 1 - E[c].sum(1) / tot
        print(f"{c:10s} R2 {r.mean():.4f} (sd over splits {r.std():.4f})")
    for p, q in (("v8:icl+gp", "v5:icl"), ("v8:gp", "v5:gp"), ("v8:icl", "v5:icl"), ("v5:gp", "v5:icl"), ("v8:gp", "v8:icl"),
                 ("v5:icl+gp", "v5:icl"), ("v8:icl+gp", "v5:icl+gp")):
        e = (E[q] - E[p]).mean(0)
        z = W @ e / ss
        s = pd.Series(e).groupby(sch).sum().sort_values(ascending=False)
        print(f"{p:10s} - {q:10s} {e.sum() / tot:+.4f} 90% [{np.quantile(z, .05):+.4f}, {np.quantile(z, .95):+.4f}] "
              f"P(<=0) {(z <= 0).mean():.3f}; schools better {(s > 0).sum()}/{ns}, without the best school {s.iloc[1:].sum() / tot:+.4f}")


if __name__ == "__main__":
    report() if sys.argv[1] == "report" else make()
