"""Wild Features v7: the v5 columns, equal average of four learners (issue #29).

Ridge, TabPFN v2 (tabpfn==2.0.9), TabICL v2 (tabicl==2.2.1, BSD-3) and TabDPT (tabdpt==1.3.2, Apache-2.0), all with
default settings. CV vs v5 (compare_tfm.py, same run): seeds 0-2 +0.0079, 90% [+0.0029, +0.0129], p 0.007; seeds 3-5
+0.0080, p 0.003; both instruments up; school-grouped 0.160 -> 0.169. Built with PriorLabs-TabPFN (TabPFN v2 weights).
Each test student is predicted from their own row and the training rows only. TabICL and TabDPT get the rows in one call
for speed; test rows do not see each other, and the script checks that against one-row calls before it writes.
  python wild-features/v7.py submit <data_dir> <out.csv>
Prints aggregates only (the repo and the Actions logs are public).
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline as B  # noqa: E402
import compare_item as I  # noqa: E402
import compare_tfm as T  # noqa: E402
import ebm_member  # noqa: E402
import kumo_member  # noqa: E402
import mitra_member  # noqa: E402
import mlp_member  # noqa: E402
import pool  # noqa: E402
import v3  # noqa: E402
import v4  # noqa: E402


def learners(ftr, y, fte, use, answers):
    """Predictions of each learner for the test rows; stops if a test row changes another one's prediction."""
    p = {"ridge": B.fit_predict(ftr, y, fte)}  # always made, for the correlation print
    if "tabpfn" in use and not answers:
        p["tabpfn"] = v3.one_by_one(ftr, y, fte)
    if "tabpfn" in use and answers:
        # about 200 columns: one_by_one took 60 minutes on the runner (v18, 12-26) and ran out of memory in a 16 GB
        # container. One call for all rows, as in the CV, checked against one-row calls (max diff 3.1e-05 locally).
        m = v3.tabpfn("fit_preprocessors").fit(ftr.to_numpy(np.float32), y.to_numpy(np.float32))
        x = fte.to_numpy(np.float32)
        p["tabpfn"] = m.predict(x)
        one = np.array([m.predict(x[[i]])[0] for i in range(0, len(x), 90)])
        gap = np.abs(one - p["tabpfn"][::90]).max()
        assert gap < 0.01, f"tabpfn: test rows influence each other ({gap})"
        print(f"tabpfn: one-row check on {len(one)} students, max diff {gap:.1e}", flush=True)
    for n, f in (("icl", T.icl), ("dpt", T.dpt), ("mlp", mlp_member.fit5), ("mlp1", mlp_member.fit), ("mitra", mitra_member.fit), ("ebm", ebm_member.fit), ("kumo", kumo_member.fit)):
        if n not in use:
            continue
        g = f(ftr, y)
        p[n] = g(fte)
        one = np.array([g(fte.iloc[[i]])[0] for i in range(0, len(fte), 90)])
        gap = np.abs(one - p[n][::90]).max()
        assert gap < 0.01, f"{n}: test rows influence each other ({gap})"
        print(f"{n}: one-row check on {len(one)} students, max diff {gap:.1e}", flush=True)
    if "gp" in use:
        p["gp"] = pool.gp(ftr, y, fte)  # the predictive mean of a test row does not depend on the other test rows
        one = np.array([pool.gp(ftr, y, fte.iloc[[i]])[0] for i in range(0, len(fte), 120)])
        assert np.abs(one - p["gp"][::120]).max() < 1e-6
    return pd.DataFrame(p, index=fte.index)


def main(use=("ridge", "tabpfn", "icl", "dpt"), answers=False, split=False):
    """use: which learners are averaged (v7 = all four). answers: the +1/-1/0 item answers in place of item_all (v4a)."""
    mode, d = sys.argv[1], sys.argv[2].rstrip("/") + "/"
    assert mode == "submit"
    ftr = v4.table(d, "train")
    y = pd.read_csv(d + "train_labels.csv").set_index("subject_id").outcome_score.reindex(ftr.index)
    assert y.notna().all()
    fte = v4.table(d, "test").reindex(columns=ftr.columns)
    xtr, items = I.item_rows(d, "train")
    xte, _ = I.item_rows(d, "test", items)
    X = pd.concat([xtr.reindex(ftr.index), xte.reindex(fte.index)]).fillna(0)
    assert X.index.is_unique
    ca, cb = I.ridge_col(X, y, ftr.index, fte.index, list(X.columns), "item_all")
    assert ca.notna().all() and cb.notna().all()
    if answers:
        ans = [c for c in X.columns if not c.endswith("#g")]
        ftr, fte = ftr.join(X.loc[ftr.index, ans]), fte.join(X.loc[fte.index, ans])
        assert ftr.shape[1] <= 500
    else:
        ftr, fte = ftr.join(ca), fte.join(cb)
    if split:  # one model per instrument; columns that are empty or constant for that instrument go (separate.py, #46)
        p = []
        for g in (0, 1):
            ta, tb = ftr[ftr.ktea3 == g], fte[fte.ktea3 == g]
            k = [c for c in ftr.columns if ta[c].nunique() > 1]
            p.append(learners(ta[k], y[ta.index], tb[k], use, answers))
        p = pd.concat(p).reindex(fte.index)
    else:
        p = learners(ftr, y, fte, use, answers)
    q = p[list(use)].mean(axis=1)
    assert np.isfinite(p.to_numpy()).all() and len(q) == len(fte)
    sub = pd.read_csv(d + "submission_format.csv")
    sub["outcome_score"] = q.reindex(sub.subject_id).to_numpy()
    assert sub.outcome_score.notna().all()
    sub.to_csv(sys.argv[3], index=False)
    print(f"wrote {len(sub)} rows; cols {fte.shape[1]}; mean {q.mean():.2f} sd {q.std():.2f}; train mean {y.mean():.2f}")
    print(p.assign(submitted=q).corr().round(3).to_string())


if __name__ == "__main__":
    main()
