"""Private #41: one more shrunk slope on top of m6, along word length axes, chosen inside each training fold (Ridge stage).

Axes: letters, syllables, words of the expected text and the item difficulty, per task; groups all / ktea3 / wj4; m6's own
column (blending difficulty, ktea3) and its two sister groups are left out: 27 choices. Prints aggregates only.
  python wild-features/axes.py <data_dir> <forced_dir> [seeds]
"""
import os
import re
import sys
from collections import Counter

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import KFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline as B  # noqa: E402
import compare_item as I  # noqa: E402
import misfit as M  # noqa: E402
import pool  # noqa: E402

AX = {"letters": lambda t: len(re.sub("[^a-z]", "", t.lower())), "words": lambda t: len(t.split()),
      "syll": lambda t: len(re.findall("[aeiouy]+", t.lower()))}


def slopes(x, tr):
    x = x.loc[:, x.loc[tr].notna().sum() > 0]
    b, k, v = M.difficulty(x.loc[tr]), x.notna().to_numpy(), x.fillna(0).to_numpy()
    p = 1 / (1 + np.exp(-(M.ability(k, v, b, np.zeros(len(x)), 60)[:, None] - b)))
    for n, a in {"difficulty": b, **{n: np.array([f(q) for q in x.columns], float) for n, f in AX.items()}}.items():
        if a.std() < 1e-6:
            continue
        a = (a - a.mean()) / a.std()
        d = (a - ((a * k).sum(1) / np.maximum(k.sum(1), 1))[:, None]) * k
        S, J = pd.Series((d * (v - p)).sum(1), index=x.index), pd.Series((d ** 2 * p * (1 - p)).sum(1), index=x.index)
        g = tr[J[tr] > 0]
        tau2 = max(float((S[g] ** 2 - J[g]).sum() / (J[g] ** 2).sum()), 0.01)
        yield n, (S / (J + 1 / tau2)).where(J > 0)


def main():
    d, fd = (x.rstrip("/") + "/" for x in sys.argv[1:3])
    f = pool.tables(d, fd, None, "v5")
    y = pd.read_csv(d + "train_labels.csv").set_index("subject_id").outcome_score.reindex(f.index).astype(float)
    X = I.item_rows(d, "train")[0].reindex(f.index).fillna(0)
    c = pd.read_csv(d + "train_clip_metadata.csv")
    c = c[c.item_score.notna()]
    P = {t: g.pivot_table(index="subject_id", columns="expected_text", values="item_score").reindex(f.index) for t, g in c.groupby("task")}
    r, pick = {}, []
    for s in [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "0,1,2").split(",")]:
        for a, b in KFold(5, shuffle=True, random_state=s).split(X):
            ia, ib = f.index[a], f.index[b]
            h = f.join(M.shrunk(P["blending"], ia, f.ktea3)[0])
            res = pd.Series(0.0, index=ia)
            for p, q in KFold(5, shuffle=True, random_state=100 + s).split(ia):
                ca, cb = I.item_cols("item1", X, y, ia[p], ia[q])
                res[ia[q]] = y[ia[q]] - B.fit_predict(h.loc[ia[p]].join(ca), y[ia[p]], h.loc[ia[q]].join(cb))
            best = (0, None, None)
            for t, x in P.items():
                for n, u in slopes(x, ia):
                    if (t, n) == ("blending", "difficulty"):
                        continue
                    for g, m in (("all", f.ktea3 >= 0), ("ktea3", f.ktea3 == 1), ("wj4", f.ktea3 == 0)):
                        z = u.where(m)
                        k = z[ia].notna()
                        if k.sum() > 40 and z[ia].std() > 0:
                            e = abs(stats.spearmanr(z[ia][k], res[k])[0]) * k.sum() ** 0.5
                            if e > best[0]:
                                best = (e, f"{t} {n} {g}", ((z - z[ia].mean()) / z[ia].std()).fillna(0).rename("axis"))
            pick.append(best[1])
            ca, cb = I.item_cols("item1", X, y, ia, ib)
            fa, fb = h.loc[ia].join(ca), h.loc[ib].join(cb)
            pr = [B.fit_predict(fa, y[ia], fb), B.fit_predict(fa.join(best[2]), y[ia], fb.join(best[2]))]
            t_, kt = y[ib].to_numpy(), f.ktea3[ib].to_numpy()
            for n, g in (("all", kt == kt), ("ktea3", kt == 1), ("wj4", kt == 0)):
                v = ((t_[g] - t_[g].mean()) ** 2).sum()
                r.setdefault(n, []).append([1 - ((t_[g] - q[g]) ** 2).sum() / v for q in pr])
    print("picked:", dict(Counter(pick)))
    M.show(r, "ridge")


if __name__ == "__main__":
    main()
