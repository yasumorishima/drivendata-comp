"""Wild Features: several arms on the same 15 folds (students split at random, 5 folds x seeds 0-2).

Arms (issue #7 weekly stats, issue #12 TabPFN v2):
  l0  = v0 columns, LightGBM (fixed small trees)     ml0 = (r0 + l0) / 2   (issue #13)
  r0  = v0 columns, Ridge (the do-nothing arm)      t0 = v0 columns, TabPFN v2 regressor   m0 = (r0 + t0) / 2
  r2  = v0 + transcription columns (v2), Ridge      t2 = v2 columns, TabPFN v2             m2 = (r2 + t2) / 2
Every arm is compared to r0 with a paired one-sided t-test over the 15 folds (diff, 90% interval, p, wins).
TabPFN v2 (Prior Labs License 1.1 = Apache-2.0 + attribution, "Built with PriorLabs-TabPFN") uses tabpfn==2.0.9,
whose default regressor weights are TabPFN-v2-reg. Test rows attend to training rows only; `check` verifies that
predicting one row at a time gives the same numbers as predicting the fold at once.
  python wild-features/compare.py cv <data_dir> <feat_dir> [arms]
  python wild-features/compare.py check <data_dir> <feat_dir>
Prints aggregates only (the repo and the Actions logs are public).
"""
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, KFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline as B  # noqa: E402
import v1  # noqa: E402

SEEDS = [int(x) for x in os.environ.get("SEEDS", "0,1,2").split(",")]


def tabpfn_fit_predict(ftr, y, fte, one_by_one=False):
    from tabpfn import TabPFNRegressor
    m = TabPFNRegressor(device="cpu", random_state=0, ignore_pretraining_limits=True)
    m.fit(ftr.to_numpy(np.float32), y.to_numpy(np.float32))
    x = fte.to_numpy(np.float32)
    if one_by_one:
        return np.array([m.predict(x[i:i + 1])[0] for i in range(len(x))])
    return m.predict(x)


def lgb_fit_predict(ftr, y, fte):
    import lightgbm as lgb
    m = lgb.LGBMRegressor(num_leaves=7, min_child_samples=20, learning_rate=0.03, n_estimators=300, subsample=0.8,
                          subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, random_state=0, verbose=-1, n_jobs=4)
    return m.fit(ftr, y).predict(fte)


def load(d, fd):
    os.environ["WF_AUDIO"] = "none"
    f0, _, s = v1.tables(d, fd, "train")
    os.environ["WF_ASR"] = "1"
    _, f2, _ = v1.tables(d, fd, "train")
    y = pd.read_csv(d + "train_labels.csv").set_index("subject_id").outcome_score.reindex(f0.index)
    return f0, f2.reindex(f0.index), y, s.school_id.reindex(f0.index)


def summarize(name, dd):
    t = stats.ttest_1samp(dd, 0, alternative="greater")
    se = dd.std(ddof=1) / np.sqrt(len(dd))
    lo, hi = dd.mean() + np.array([-1, 1]) * stats.t.ppf(0.95, len(dd) - 1) * se
    print(f"{name} diff {dd.mean():+.4f} 90% [{lo:+.4f},{hi:+.4f}] p {t.pvalue:.4f} wins {(dd > 0).sum()}/{len(dd)}"
          f"  sd {dd.std(ddof=1):.4f}  detectable(2.5se) {2.5 * se:.4f}")


def predict_arms(arms, fs, y, a, b):
    p = {}
    if "l0" in arms or "ml0" in arms:
        p["l0"] = lgb_fit_predict(fs["0"].iloc[a], y.iloc[a], fs["0"].iloc[b])
        p.setdefault("r0", B.fit_predict(fs["0"].iloc[a], y.iloc[a], fs["0"].iloc[b]))
        p["ml0"] = (p["r0"] + p["l0"]) / 2
    for k in ("0", "2"):
        f = fs[k]
        if f"r{k}" in arms or f"m{k}" in arms:
            p.setdefault(f"r{k}", B.fit_predict(f.iloc[a], y.iloc[a], f.iloc[b]))
        if f"t{k}" in arms or f"m{k}" in arms:
            p[f"t{k}"] = tabpfn_fit_predict(f.iloc[a], y.iloc[a], f.iloc[b])
        if f"m{k}" in arms:
            p[f"m{k}"] = (p[f"r{k}"] + p[f"t{k}"]) / 2
    return p


def main():
    mode, d, fd = sys.argv[1], sys.argv[2].rstrip("/") + "/", sys.argv[3].rstrip("/") + "/"
    f0, f2, y, g = load(d, fd)
    fs = {"0": f0, "2": f2}
    print("rows", len(y), "cols v0", f0.shape[1], "v2", f2.shape[1])
    if mode == "check":
        a, b = next(iter(KFold(5, shuffle=True, random_state=0).split(np.zeros(len(y)))))
        p1 = tabpfn_fit_predict(f0.iloc[a], y.iloc[a], f0.iloc[b])
        p2 = tabpfn_fit_predict(f0.iloc[a], y.iloc[a], f0.iloc[b], one_by_one=True)
        print(f"batch vs one-by-one: max abs diff {np.abs(p1 - p2).max():.2e}  R2 {r2_score(y.iloc[b], p1):.4f}")
        return
    arms = sys.argv[4].split(",") if len(sys.argv) > 4 else ["r0", "t0", "m0", "r2", "t2", "m2"]
    if "r0" not in arms:
        arms = ["r0"] + arms
    r = {k: [] for k in arms}
    t0 = time.time()
    for seed in SEEDS:
        for a, b in KFold(5, shuffle=True, random_state=seed).split(np.zeros(len(y))):
            p = predict_arms(arms, fs, y, a, b)
            for k in arms:
                r[k].append(r2_score(y.iloc[b], p[k]))
        print(f"seed {seed} done {time.time() - t0:.0f}s", flush=True)
    r = {k: np.array(v) for k, v in r.items()}
    for k in arms:
        print(f"{k}: mean R2 {r[k].mean():.4f}  fold sd {r[k].std(ddof=1):.4f}")
    base = os.environ.get("BASE", "r0")
    for k in arms:
        if k != base:
            summarize(k + " vs " + base + " |", r[k] - r[base])
            print("  pairs", " ".join(f"{x:+.3f}" for x in r[k] - r[base]))
    oof = {k: np.zeros(len(y)) for k in arms}
    for a, b in GroupKFold(5).split(f0, y, g):
        p = predict_arms(arms, fs, y, a, b)
        for k in arms:
            oof[k][b] = p[k]
    print("school-grouped R2", " ".join(f"{k} {r2_score(y, oof[k]):.4f}" for k in arms))


if __name__ == "__main__":
    main()
