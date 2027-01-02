"""Private #70: the item Ridge column with weights shared between similar items.

weight of an item = linear function of its properties + its own remainder. Properties come from the expected text and
CMUdict only (sounds, syllables, consonants before / after the vowel, sentence length), within each task. Implemented as
extra columns X @ Z * s next to X; s (0, 0.3, 1, 3) and the Ridge penalty are chosen by leave-one-out error on the
training students. s = 0 is the present column.
  python wild-features/item_share.py screen <data_dir> <cmudict.dict> [seeds]      # R2 of the column alone, 15 pairs
  python wild-features/item_share.py cv <data_dir> <cmudict.dict> <forced_dir> <seed> <out_dir>   # m6 with this column
  python wild-features/thin_member.py report <work_dir> <out_dir> [seeds]                         # in place of m6 in v26
INNER=10 with cv (#71): the present column, training students' values averaged over that many inner 5-fold splits.
Saved predictions are per student: they stay outside the repo.
Prints aggregates only.
"""
import os
import re
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_item as I  # noqa: E402
import misfit as M  # noqa: E402

SHARE = (0.0, 0.3, 1.0, 3.0)
SONORANT = {"M", "N", "NG", "L", "R", "W", "Y"}
LINK = {"because", "that", "who", "which", "when", "if", "while", "after", "before", "until", "although", "but", "and", "so", "than"}


def cmu(path):
    d = {}
    for line in open(path, encoding="latin-1"):
        w, *p = line.split("#")[0].split()
        d.setdefault(re.sub(r"\(\d+\)$", "", w), p)
    return d


def word(w, d):
    """sounds, syllables, consonants before the first vowel, after the last, first / last sound sonorant; nan if unknown."""
    p = d.get(w)
    if p is None:
        return [np.nan] * 6
    v = [i for i, x in enumerate(p) if x[-1].isdigit()]
    son = [float(x in SONORANT or x[-1].isdigit()) for x in (p[0], p[-1])]
    return [len(p), len(v), v[0] if v else 0, len(p) - 1 - v[-1] if v else 0, *son]


def properties(items, d):
    """item x property, standardised within the task, 0 for other tasks and unknown words; a task intercept."""
    out, miss = {}, 0
    for t in I.TASKS:
        k = [i for i in items if i.startswith(t + "|")]
        r = []
        for i in k:
            ws = re.findall(r"[a-z']+", i.split("|", 1)[1].lower())
            q = np.array([word(w, d) for w in ws])
            miss += int(np.isnan(q).any())
            if t == "sentence_repetition":
                r.append([len(ws), np.nansum(q[:, 1]), np.nanmean(q[:, 0]), sum(w in LINK for w in ws)])
            else:
                r.append(list(np.nansum(q, axis=0) if not np.isnan(q).all() else q[0]))
        z = pd.DataFrame(r, index=k)
        z = ((z - z.mean()) / z.std().replace(0, 1)).fillna(0)
        z["one"] = 1.0
        out[t] = z.add_prefix(t + ":")
    return pd.concat(out.values()).reindex(items).fillna(0), miss


def fit(X, y, Z):
    best = None
    for s in SHARE:
        x = np.hstack([X, X @ Z * s]) if s else X
        m = RidgeCV(alphas=I.ALPHAS).fit(x, y)
        if best is None or m.best_score_ > best[0]:
            best = (m.best_score_, s, m)
    _, s, m = best
    return (lambda q: m.predict(np.hstack([q, q @ Z * s]) if s else q)), s


def column(X, y, tr, te, Z, name="item_all"):
    """Same inner folds as compare_item.ridge_col."""
    inner, S = pd.Series(index=tr, dtype=float, name=name), []
    A = X.to_numpy()
    X = pd.Series(np.arange(len(X)), index=X.index)

    def rows(ids):
        return A[X[ids]]
    for a, b in KFold(5, shuffle=True, random_state=0).split(tr):
        f, s = fit(rows(tr[a]), y[tr[a]].to_numpy(), Z)
        inner[tr[b]] = f(rows(tr[b]))
        S.append(s)
    f, s = fit(rows(tr), y[tr].to_numpy(), Z)
    return inner, pd.Series(f(rows(te)), index=te, name=name), S + [s]


def repeated(X, y, tr, te, runs, name="item_all"):
    """The present column; a training student's value = mean over `runs` inner splits of models without that student."""
    c, out = I.ridge_col(X, y, tr, te, list(X.columns), name)
    A, v, P = X.loc[tr].to_numpy(), y[tr].to_numpy(), [c.to_numpy()]  # split 0 is the present one
    for r in range(1, runs):
        q = np.zeros(len(tr))
        for a, b in KFold(5, shuffle=True, random_state=r).split(tr):
            q[b] = RidgeCV(alphas=I.ALPHAS).fit(A[a], v[a]).predict(A[b])
        P.append(q)
    print(f"sd between inner splits / sd of the column {np.std(P, 0, ddof=1).mean() / P[0].std():.3f}")
    return pd.Series(np.mean(P, 0), index=tr, name=name), out


def design(d, items, cmudict):
    """One property block for the answers, one for which items were given (the order of item_rows)."""
    z, miss = properties(items, cmu(cmudict))
    z, o = z.to_numpy(), np.zeros(z.shape)
    return np.block([[z, o], [o, z]]), miss


def screen():
    d = sys.argv[2].rstrip("/") + "/"
    X, items = I.item_rows(d, "train")
    st = pd.read_csv(d + "train_student_metadata.csv").set_index("subject_id")
    y = pd.read_csv(d + "train_labels.csv").set_index("subject_id").outcome_score.astype(float)
    X = X.reindex(y.index).fillna(0)
    k3 = (st.instrument.reindex(y.index) == "ktea3").to_numpy()
    Z, miss = design(d, items, sys.argv[3])
    print(f"items {len(items)}, with a word not in the dictionary {miss}, property columns {Z.shape[1]}")
    r, S = {}, []
    for s in [int(v) for v in (sys.argv[4] if len(sys.argv) > 4 else "12,13,14").split(",")]:
        for a, b in KFold(5, shuffle=True, random_state=s).split(X):
            ia, ib = y.index[a], y.index[b]
            old = I.ridge_col(X, y, ia, ib, list(X.columns), "item_all")[1]
            _, new, sh = column(X, y, ia, ib, Z)
            S += sh
            for g, k in (("all", np.ones(len(b), bool)), ("ktea3", k3[b]), ("wj4", ~k3[b])):
                t = y[ib][k]
                r.setdefault(g, []).append([1 - ((t - q[k]) ** 2).sum() / ((t - t.mean()) ** 2).sum() for q in (old, new)])
    print("share chosen:", pd.Series(S).value_counts().sort_index().to_dict())
    M.show(r, "shared - now (column alone)")


def cv():
    import compare_tfm as T
    import thin_member
    d, dic, fd, s, out = sys.argv[2].rstrip("/") + "/", sys.argv[3], sys.argv[4].rstrip("/") + "/", int(sys.argv[5]), sys.argv[6]
    D = thin_member.Data(d, fd)
    f, X, y = D.f, D.X, D.y
    runs = int(os.environ.get("INNER", "0"))
    Z, _ = design(d, D.items, dic)
    o = pd.DataFrame({"fold": 0, "y": y, **{m: 0.0 for m in M.L}}, index=f.index)
    for i, (a, b) in enumerate(KFold(5, shuffle=True, random_state=s).split(X)):
        ia, ib = f.index[a], f.index[b]
        ca, cb = repeated(X, y, ia, ib, runs) if runs else column(X, y, ia, ib, Z)[:2]
        h = f.join(pd.concat([ca, cb])).join(M.shrunk(D.P, ia, f.ktea3)[0])
        p = T.predict(h.loc[ia], y[ia], h.loc[ib])
        for m in M.L:
            o.loc[ib, m] = p[m]
        o.loc[ib, "fold"] = i
        print(f"seed {s} fold {i} columns {h.shape[1]}", flush=True)
    o["thin"] = o[M.L].mean(axis=1)  # the name thin_member.report reads
    o.to_parquet(f"{out}/{s}.parquet")


if __name__ == "__main__":
    {"screen": screen, "cv": cv}[sys.argv[1]]()
