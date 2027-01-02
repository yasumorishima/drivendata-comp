"""Private #67: train the m6 member of v26 on the students plus one copy of each with a random part of the clips removed.

A copy keeps every clip with probability KEEP (0.8). Recomputed from the kept clips: mean score and duration by task, the
two forced-alignment columns, the blending misfit, and the item Ridge column (kept answers scaled by 1/KEEP, model of the
inner fold without that student). The given thetas cannot be recomputed: they move by (slope of theta on the mean score
among the training students) x (change of the mean score). Counts and gap flags stay. Held-out students are never changed
or copied.
  python wild-features/thin_member.py <data_dir> <forced_dir> <seed> <out_dir>
MODE=swap (#68): no doubling; RUNS (4) training sets in which every student is replaced by a thinned row, predictions averaged.
  python wild-features/thin_member.py check <data_dir> <forced_dir>       (KEEP=1 gives the original rows)
  python wild-features/thin_member.py report <work_dir> <out_dir> [seeds]
Saved predictions are per student: they stay outside the repo. Prints aggregates only.
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline as B  # noqa: E402
import compare_item as I  # noqa: E402
import misfit as M  # noqa: E402
import pool  # noqa: E402

KEEP = float(os.environ.get("KEEP", "0.8"))
FC = ["f_post", "f_gap"]


class Data:
    def __init__(self, d, fd):
        self.f = pool.tables(d, fd, None, "v5")
        self.y = pd.read_csv(d + "train_labels.csv").set_index("subject_id").outcome_score.reindex(self.f.index).astype(float)
        X, self.items = I.item_rows(d, "train")
        self.X = X.reindex(self.f.index).fillna(0)
        c = pd.read_csv(d + "train_clip_metadata.csv")
        self.c = c.merge(pd.read_parquet(fd + "train.parquet")[["filename", *FC]], on="filename", how="left")
        assert len(self.c) == len(c)
        self.P = self.blend(self.c)

    def blend(self, c):
        b = c[c.item_score.notna() & (c.task == "blending")]
        return b.pivot_table(index="subject_id", columns="expected_text", values="item_score").reindex(self.f.index)

    def thin(self, rng, keep):
        """Columns that only need the kept clips; rows in the order of f."""
        c, f = self.c[rng.random(len(self.c)) < keep], self.f.copy()
        a = c.groupby(["subject_id", "task"]).agg(mean_score=("item_score", "mean"), dur=("duration_sec", "mean"),
                                                  f_post=("f_post", "mean"), f_gap=("f_gap", "mean")).unstack("task")
        a.columns = [f"{x}_{t}" for x, t in a.columns]
        a = a.reindex(f.index)
        for k in [k for k in a.columns if k in f.columns]:
            f[k] = a[k].where(a[k].notna() & f[k].notna(), f[k])  # nothing kept: the original value stays
        m = c.assign(key=c.task + "|" + c.expected_text.astype(str))
        s = m.pivot_table(index="subject_id", columns="key", values="item_score", aggfunc="mean").reindex(columns=self.items)
        g = m.groupby(["subject_id", "key"]).size().unstack().reindex(columns=self.items).notna()
        X = pd.concat([(s * 2 - 1).fillna(0), g.astype(float).add_suffix("#g")], axis=1).reindex(f.index).fillna(0)
        return f, X[self.X.columns] / keep, self.blend(c).reindex(columns=self.P.columns)

    def rows(self, ia, ib, rng, keep):
        """(training rows, their outcomes, held-out rows); the copies are the second half of the training rows."""
        f, X, y = self.f, self.X, self.y
        ca, cb = I.item_cols("item1", X, y, ia, ib)
        h = f.join(pd.concat([ca, cb])).join(M.shrunk(self.P, ia, f.ktea3)[0])
        t, Xt, Pt = (z.loc[ia] for z in self.thin(rng, keep))
        for k in B.TASKS:
            th, ms = f"{k}_theta", f"mean_score_{k}"
            if th not in f:
                continue
            for v in (0, 1):
                j = ia[(f.ktea3[ia] == v) & f.loc[ia, [th, ms]].notna().all(axis=1)]
                if len(j) > 20 and f.loc[j, ms].std() > 0:
                    t.loc[j, th] += np.polyfit(f.loc[j, ms], f.loc[j, th], 1)[0] * (t.loc[j, ms] - f.loc[j, ms])
        u = pd.Series(index=ia, dtype=float)
        for p, q in KFold(5, shuffle=True, random_state=0).split(ia):  # the inner folds of compare_item.ridge_col
            u[ia[q]] = RidgeCV(alphas=I.ALPHAS).fit(X.loc[ia[p]], y[ia[p]]).predict(Xt.loc[ia[q]])
        new = ia.astype(str) + "~"
        k3 = pd.concat([f.ktea3, pd.Series(f.ktea3[ia].to_numpy(), index=new)])
        z = M.shrunk(pd.concat([self.P, Pt.set_axis(new)]), ia, k3)[0]
        t = t.assign(item_all=u).set_axis(new)
        t["misfit"] = z[new]
        t = t[h.columns]
        return pd.concat([h.loc[ia], t]), pd.concat([y[ia], y[ia].set_axis(new)]), h.loc[ib]


def main():
    import compare_tfm as T
    D = Data(*(x.rstrip("/") + "/" for x in sys.argv[1:3]))
    s, out = int(sys.argv[3]), sys.argv[4]
    o = pd.DataFrame({"fold": 0, "y": D.y, **{m: 0.0 for m in M.L}}, index=D.f.index)
    for i, (a, b) in enumerate(KFold(5, shuffle=True, random_state=s).split(D.X)):
        ia, ib = D.f.index[a], D.f.index[b]
        swap = os.environ.get("MODE") == "swap"
        ps = []
        for r in range(int(os.environ.get("RUNS", "4")) if swap else 1):
            fa, ya, fb = D.rows(ia, ib, np.random.default_rng([s, i, r] if swap else [s, i]), KEEP)
            if swap:
                fa, ya = fa.iloc[len(ia):], ya.iloc[len(ia):]
            ps.append(T.predict(fa, ya, fb))
        for m in M.L:
            o.loc[ib, m] = np.mean([p[m] for p in ps], axis=0)
        o.loc[ib, "fold"] = i
        print(f"seed {s} fold {i} rows {len(fa)} columns {fa.shape[1]}", flush=True)
    o["thin"] = o[M.L].mean(axis=1)
    o.to_parquet(f"{out}/{s}.parquet")


def check():
    D = Data(*(x.rstrip("/") + "/" for x in sys.argv[2:4]))
    a, b = next(KFold(5, shuffle=True, random_state=0).split(D.X))
    ia, ib = D.f.index[a], D.f.index[b]
    n = len(ia)
    for keep in (1.0, KEEP):
        x, y, t = D.rows(ia, ib, np.random.default_rng(0), keep)
        p, q = x.iloc[:n], x.iloc[n:].set_axis(ia)
        assert (p.isna() == q.isna()).all().all() and not set(ib) & set(x.index)
        e = (q - p).abs().max()
        print(f"keep {keep}: max abs diff {e.max():.1e} ({e.idxmax()}), shape {x.shape}")
        if keep < 1:
            s = pd.DataFrame({"mean shift / sd": (q - p).mean() / p.std(), "sd of change / sd": (q - p).std() / p.std()})
            print(s[(q - p).abs().max() > 0].round(3).to_string())


def report():
    import twin_member as W
    r = {}
    for s in [int(x) for x in (sys.argv[4] if len(sys.argv) > 4 else "12,13,14").split(",")]:
        o, _, ref = W.v26(sys.argv[2], s)
        t = pd.read_parquet(f"{sys.argv[3]}/{s}.parquet").reindex(o.index)
        assert (t.fold == o.fold).all() and (t.y == o.y).all()
        m6 = o[[f"shr:{m}" for m in M.L]].mean(axis=1)
        print(f"seed {s} corr with m6 {np.corrcoef(t.thin, m6)[0, 1]:.4f}, v26 {np.corrcoef(t.thin, ref)[0, 1]:.4f}")
        arms = [("replace m6", ref, ref + (t.thin - m6) / 6), ("7th", ref, (6 * ref + t.thin) / 7), ("thin - m6", m6, t.thin)]
        for name, old, p in arms + [(f"  {m} - m6", o[f"shr:{m}"], t[m]) for m in M.L]:
            for i in range(5):
                for g, k in (("all", o.ktea3 >= 0), ("ktea3", o.ktea3 == 1), ("wj4", o.ktea3 == 0)):
                    k = k & (o.fold == i)
                    v = ((o.y[k] - o.y[k].mean()) ** 2).sum()
                    r.setdefault(name, {}).setdefault(g, []).append([1 - ((o.y - z)[k] ** 2).sum() / v for z in (old, p)])
    for k in r:
        M.show(r[k], k)


if __name__ == "__main__":
    {"report": report, "check": check}.get(sys.argv[1], main)()
