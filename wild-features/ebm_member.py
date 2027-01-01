"""Private #63: additive model with known directions (EBM, interpret-core 0.7.8, MIT) on the m6 columns as a 7th member of v26.

mono: a higher task score never lowers the prediction (MONO columns); free: no constraint (shown next to it only).
Defaults otherwise, no interactions, gaps stay gaps (EBM gives them their own bin).
  python wild-features/ebm_member.py <data_dir> <forced_dir> <seed> <out_dir>
Report: [COL=mono|free] python wild-features/twin_member.py report <work_dir> <out_dir> [seeds]
Saved predictions are per student: they stay outside the repo. Prints aggregates only.
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
T3 = ("blending", "deletion", "sentence_repetition")
MONO = [f"{t}_theta" for t in T3] + [f"mean_score_{t}" for t in T3] + ["f_post_deletion", "f_gap_deletion", "item_all"]


def fit(xa, ya, mono=True):
    from interpret.glassbox import ExplainableBoostingRegressor
    assert all(c in xa.columns for c in MONO)
    m = ExplainableBoostingRegressor(interactions=0, n_jobs=1, random_state=0, feature_types=["continuous"] * xa.shape[1],
                                     monotone_constraints=[int(mono and c in MONO) for c in xa.columns])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit(xa, ya)
    return m.predict


def main():
    import pandas as pd
    from sklearn.model_selection import KFold
    import compare_item as I
    import misfit as M
    import pool
    d, fd, s, out = sys.argv[1].rstrip("/") + "/", sys.argv[2].rstrip("/") + "/", int(sys.argv[3]), sys.argv[4]
    f = pool.tables(d, fd, None, "v5")
    y = pd.read_csv(d + "train_labels.csv").set_index("subject_id").outcome_score.reindex(f.index).astype(float)
    X = I.item_rows(d, "train")[0].reindex(f.index).fillna(0)
    c = pd.read_csv(d + "train_clip_metadata.csv")
    c = c[c.item_score.notna() & (c.task == "blending")]
    P = c.pivot_table(index="subject_id", columns="expected_text", values="item_score").reindex(f.index)
    o = pd.DataFrame({"fold": 0, "y": y, "mono": 0.0, "free": 0.0}, index=f.index)
    for i, (a, b) in enumerate(KFold(5, shuffle=True, random_state=s).split(X)):
        ia, ib = f.index[a], f.index[b]
        ca, cb = I.item_cols("item1", X, y, ia, ib)
        h = f.join(pd.concat([ca, cb])).join(M.shrunk(P, ia, f.ktea3)[0]).astype(float)
        o.loc[ib, "fold"] = i
        for k in ("mono", "free"):
            o.loc[ib, k] = fit(h.loc[ia], y[ia], k == "mono")(h.loc[ib])
        print(f"seed {s} fold {i} columns {h.shape[1]}, constrained {len(MONO)}", flush=True)
    o.to_parquet(f"{out}/{s}.parquet")


if __name__ == "__main__":
    main()
