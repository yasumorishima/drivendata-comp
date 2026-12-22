"""Private #29: more pretrained tabular models next to TabPFN v2 (same v5 columns, only the learners change).

Learners: ridge, tabpfn (TabPFN v2, tabpfn==2.0.9), icl (TabICL v2, BSD-3, tabicl==2.2.1, checkpoint
tabicl-regressor-v2-20260212), dpt (TabDPT, Apache-2.0, tabdpt==1.3.2, tabdpt1_3). Allowed by the organizers (forum, 12-10
and 12-15). Default settings, no tuning. Averages, all with equal weights:
  base = ridge + tabpfn (v5);  all4 = the four (main);  icl3 = ridge + tabpfn + icl
Single learners and tfm3 (the three without ridge) are printed for information only.
  [SEEDS=0 SEGMENTS=1 PRINT_R2=1] python wild-features/compare_tfm.py <data_dir> <forced_dir>
  python wild-features/compare_tfm.py <data_dir> <forced_dir> check    # one-by-one predictions equal a batch predict
Prints aggregates only.
"""
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, KFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline as B  # noqa: E402
import compare as C  # noqa: E402
import compare_add as A  # noqa: E402
import compare_item as I  # noqa: E402

MIX = {"base": ["ridge", "tabpfn"], "all4": ["ridge", "tabpfn", "icl", "dpt"], "icl3": ["ridge", "tabpfn", "icl"],
       "tfm3": ["tabpfn", "icl", "dpt"], "ridge": ["ridge"], "tabpfn": ["tabpfn"], "icl": ["icl"], "dpt": ["dpt"]}


def icl(ftr, y):
    from tabicl import TabICLRegressor
    m = TabICLRegressor(device="cpu", random_state=0, checkpoint_version="tabicl-regressor-v2-20260212.ckpt")
    m.fit(ftr.to_numpy(np.float32), y.to_numpy(np.float32))
    return lambda x: np.asarray(m.predict(x.to_numpy(np.float32))).ravel()


def dpt(ftr, y):
    from tabdpt import TabDPTRegressor
    med = ftr.median()  # train medians, as for ridge; the missing flags are columns already
    m = TabDPTRegressor(device="cpu", compile=False, use_flash=False, verbose=False)
    m.fit(ftr.fillna(med).to_numpy(np.float32), y.to_numpy(np.float32))
    return lambda x: np.asarray(m.predict(x.fillna(med).to_numpy(np.float32), seed=0)).ravel()


def predict(fa, ya, fb):
    p = {"ridge": B.fit_predict(fa, ya, fb), "tabpfn": C.tabpfn_fit_predict(fa, ya, fb),
         "icl": icl(fa, ya)(fb), "dpt": dpt(fa, ya)(fb)}
    assert all(np.isfinite(v).all() and len(v) == len(fb) for v in p.values())
    return p


def main():
    d, fd = (x.rstrip("/") + "/" for x in sys.argv[1:3])
    f0, _ = B.table(d, "train")
    y = pd.read_csv(d + "train_labels.csv").set_index("subject_id").outcome_score.reindex(f0.index)
    v4 = f0.join(A.forced_table(d, fd, "train")[0][["f_post_deletion", "f_gap_deletion"]])
    X, _ = I.item_rows(d, "train")
    X = X.reindex(f0.index).fillna(0)
    sm = pd.read_csv(d + "train_student_metadata.csv").set_index("subject_id").reindex(f0.index)

    def fold(a, b):
        ca, cb = I.item_cols("item1", X, y, v4.index[a], v4.index[b])
        return v4.iloc[a].join(ca), y.iloc[a], v4.iloc[b].join(cb)

    if "check" in sys.argv:
        fa, ya, fb = fold(*next(KFold(5, shuffle=True, random_state=0).split(X)))
        for n, f in (("icl", icl), ("dpt", dpt)):
            t0 = time.time()
            g = f(fa, ya)
            p = g(fb)
            t1 = time.time()
            q = np.array([g(fb.iloc[[i]])[0] for i in range(12)])
            print(f"{n}: batch {t1 - t0:.0f}s, 12 one-by-one {time.time() - t1:.0f}s, max abs diff "
                  f"{np.abs(p[:12] - q).max():.2e} (sd of predictions {p.std():.2f})", flush=True)
        return

    ins = sm.instrument.to_numpy()
    r = {k: [] for k in MIX}
    rs = {(k, v): [] for k in MIX for v in sorted(set(ins))}
    for seed in C.SEEDS:
        oof = {k: np.zeros(len(y)) for k in ("ridge", "tabpfn", "icl", "dpt")}
        for a, b in KFold(5, shuffle=True, random_state=seed).split(X):
            p = predict(*fold(a, b))
            for n in p:
                oof[n][b] = p[n]
            for k, ms in MIX.items():
                q = np.mean([p[m] for m in ms], axis=0)
                r[k].append(r2_score(y.iloc[b], q))
                for v in sorted(set(ins)):
                    m = ins[b] == v
                    rs[(k, v)].append(r2_score(y.iloc[b][m], q[m]))
        print(f"seed {seed} done; corr of predictions:\n{pd.DataFrame(oof).corr().round(3)}", flush=True)
    sd = ",".join(map(str, C.SEEDS))
    for k in MIX:
        print(f"{k}: mean R2 {np.mean(r[k]):.4f}")
        print(f"R2 {k} seeds {sd} " + " ".join(f"{x:.5f}" for x in r[k]))
        for v in sorted(set(ins)):
            print(f"R2 {k}@ins={v} seeds {sd} " + " ".join(f"{x:.5f}" for x in rs[(k, v)]))
    if os.environ.get("SEGMENTS"):
        oof = {k: np.zeros(len(y)) for k in MIX}
        for a, b in GroupKFold(5).split(f0, y, sm.school_id):
            p = predict(*fold(a, b))
            for k, ms in MIX.items():
                oof[k][b] = np.mean([p[m] for m in ms], axis=0)
        for k in MIX:
            print(f"{k}: school-grouped R2 {r2_score(y, oof[k]):.4f}")


if __name__ == "__main__":
    main()
