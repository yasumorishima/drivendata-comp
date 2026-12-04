"""Issue #3: learn from clips (14.7k) instead of students (541), on top of v4, and compare on 15 folds.

Embeddings come from clip_emb.py (Whisper base.en encoder, mean + std over the frames of the clip).
Arms (same run, same folds as compare.py; v3 model = average of Ridge and TabPFN v2):
  base  = v4 columns
  clip3 = v4 + per task, the student's mean of clip-level predictions. A Ridge per task maps a clip's embedding to
          the student's end-of-year score; it is fit on the training students' clips only. The training students'
          own columns come from an inner 5-fold split by student, so no student's column was fit on that student.
  pca8  = v4 + 8 principal components of the student's mean embedding (PCA fit on the training students only)
  [SEEDS=0,1,2 ARMS=base,clip3,pca8 SEGMENTS=1] python wild-features/compare_clip.py <data_dir> <forced_dir> <emb_dir>
Prints aggregates only.
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline as B  # noqa: E402
import compare as C  # noqa: E402
import compare_add as A  # noqa: E402

TASKS = ["blending", "deletion", "sentence_repetition"]
ALPHAS = np.logspace(0, 5, 11)


def load_emb(d, ed, part):
    c = pd.read_csv(f"{d}{part}_clip_metadata.csv")[["filename", "subject_id", "task"]]
    e = pd.read_parquet(f"{ed}{part}.parquet")
    cols = [k for k in e.columns if k.startswith("e")]
    x = c.merge(e, on="filename", how="inner")
    ok = x[cols].notna().all(axis=1)
    return x.loc[ok, ["subject_id", "task"]].reset_index(drop=True), x.loc[ok, cols].to_numpy(np.float32), int((~ok).sum())


def clip_model(meta, X, y, fit_ids):
    """Per task, Ridge from clip embedding to the student's score, fit on clips of fit_ids."""
    ms = {}
    for t in TASKS:
        m = meta.subject_id.isin(fit_ids).to_numpy() & (meta.task == t).to_numpy()
        ms[t] = make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS)).fit(X[m], y.reindex(meta.subject_id[m]).to_numpy())
    return ms


def clip_cols(ms, meta, X, ids):
    """Student x task mean of clip predictions for students in ids (each clip predicted on its own)."""
    out = []
    for t in TASKS:
        m = meta.subject_id.isin(ids).to_numpy() & (meta.task == t).to_numpy()
        p = pd.Series(ms[t].predict(X[m]), index=meta.subject_id[m].to_numpy())
        out.append(p.groupby(level=0).mean().rename(f"clip_{t}"))
    return pd.concat(out, axis=1).reindex(ids)


def clip3(meta, X, y, tr, te):
    inner = []
    for a, b in KFold(5, shuffle=True, random_state=0).split(tr):
        inner.append(clip_cols(clip_model(meta, X, y, tr[a]), meta, X, tr[b]))
    return pd.concat(inner).reindex(tr), clip_cols(clip_model(meta, X, y, tr), meta, X, te)


def pca8(meta, X, tr, te):
    mean = pd.DataFrame(X).groupby(meta.subject_id.to_numpy()).mean()
    p = make_pipeline(StandardScaler(), PCA(8, random_state=0)).fit(mean.reindex(tr).dropna())
    f = lambda ids: pd.DataFrame(p.transform(mean.reindex(ids).fillna(mean.reindex(tr).mean())), index=ids,  # noqa: E731
                                 columns=[f"pc{i}" for i in range(8)])
    return f(tr), f(te)


def arm_tables(k, v4, meta, X, y, a, b):
    tr, te = v4.index[a], v4.index[b]
    if k == "base":
        return v4.iloc[a], v4.iloc[b]
    ca, cb = clip3(meta, X, y, tr, te) if k == "clip3" else pca8(meta, X, tr, te)
    return v4.iloc[a].join(ca), v4.iloc[b].join(cb)


def main():
    d, fd, ed = (x.rstrip("/") + "/" for x in sys.argv[1:4])
    f0, _ = B.table(d, "train")
    y = pd.read_csv(d + "train_labels.csv").set_index("subject_id").outcome_score.reindex(f0.index)
    g, _, _ = A.forced_table(d, fd, "train")
    v4 = f0.join(g[["f_post_deletion", "f_gap_deletion"]])
    meta, X, bad = load_emb(d, ed, "train")
    print(f"clips with embeddings {len(meta)}, failed {bad}, dims {X.shape[1]}")
    arms = os.environ.get("ARMS", "base,clip3,pca8").split(",")
    r = {k: [] for k in arms}
    ins = pd.read_csv(d + "train_student_metadata.csv").set_index("subject_id").instrument.reindex(f0.index).to_numpy()
    ri = {(k, i): [] for k in arms for i in sorted(set(ins))}  # R2 within each instrument, per fold
    for seed in C.SEEDS:
        for a, b in KFold(5, shuffle=True, random_state=seed).split(np.zeros(len(y))):
            for k in arms:
                fa, fb = arm_tables(k, v4, meta, X, y, a, b)
                p = A.v3(fa, y.iloc[a], fb)
                r[k].append(r2_score(y.iloc[b], p))
                for i in sorted(set(ins)):
                    m = ins[b] == i
                    ri[(k, i)].append(r2_score(y.iloc[b][m], p[m]))
            if seed == C.SEEDS[0] and len(r[arms[0]]) == 1 and "clip3" in arms:
                _, cb = clip3(meta, X, y, v4.index[a], v4.index[b])
                print("fold 1 clip columns alone, corr with outcome:",
                      {t: round(cb[t].corr(y.iloc[b]), 3) for t in cb.columns}, flush=True)
        print(f"seed {seed} done", flush=True)
    r = {k: np.array(v) for k, v in r.items()}
    for k in arms:
        print(f"{k}: mean R2 {r[k].mean():.4f}")
        if os.environ.get("PRINT_R2"):
            print(f"R2 {k} seeds {','.join(map(str, C.SEEDS))} " + " ".join(f"{x:.5f}" for x in r[k]))
            for i in sorted(set(ins)):
                print(f"R2 {k}@{i} seeds {','.join(map(str, C.SEEDS))} " + " ".join(f"{x:.5f}" for x in ri[(k, i)]))
    for k in arms:
        if k != "base":
            C.summarize(k + " vs base |", r[k] - r["base"])
            print("  pairs", " ".join(f"{x:+.3f}" for x in r[k] - r["base"]))
    if os.environ.get("SEGMENTS"):
        sm = pd.read_csv(d + "train_student_metadata.csv").set_index("subject_id").reindex(f0.index)
        for k in arms:
            oof = np.zeros(len(y))
            for a, b in GroupKFold(5).split(f0, y, sm.school_id):
                fa, fb = arm_tables(k, v4, meta, X, y, a, b)
                oof[b] = A.v3(fa, y.iloc[a], fb)
            oo = np.zeros(len(y))
            for a, b in KFold(5, shuffle=True, random_state=C.SEEDS[0]).split(np.zeros(len(y))):
                fa, fb = arm_tables(k, v4, meta, X, y, a, b)
                oo[b] = A.v3(fa, y.iloc[a], fb)
            ins = {i: round(r2_score(y[sm.instrument == i], oo[(sm.instrument == i).to_numpy()]), 4)
                   for i in sm.instrument.unique()}
            print(f"{k}: school-grouped R2 {r2_score(y, oof):.4f}; by instrument (seed {C.SEEDS[0]}) {ins}")


if __name__ == "__main__":
    main()
