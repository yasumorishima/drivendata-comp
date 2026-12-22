"""Screen of the error-type features of private #28 (error_types.py): is anything left for them to explain after v5?

Values are adjusted for item x item_score, averaged per student, and compared with the v5 residual (screen.py), for all
students and by instrument. Holm p-values cover every feature x task tried (all students). Drop-only: see screen.py.
  python wild-features/screen_errors.py <data_dir> <forced_dir> <read_dir>
Prints aggregates only.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline as B  # noqa: E402
import error_types as X  # noqa: E402
from screen import oof  # noqa: E402


def main():
    d, fd, rd = (x.rstrip("/") + "/" for x in sys.argv[1:4])
    t = X.table(pd.read_csv(d + "train_clip_metadata.csv"), pd.read_parquet(rd + "train.parquet"))
    y, p = oof(d, fd)
    e, k3 = y - p, B.table(d, "train")[0].ktea3.astype(bool)
    rng, out = np.random.default_rng(0), []
    for task, fs in X.FEATS.items():
        for v in fs:
            q = t[t.task == task]
            q = X.adjusted(q, q, v)
            m = q.groupby("subject_id").q.mean().reindex(y.index)
            h = q.groupby(["subject_id", rng.integers(0, 2, len(q))]).q.mean().unstack().dropna().corr().iloc[0, 1]
            r = {"task": task[:8], "value": v, "raw mean": q[v].mean(), "n": m.notna().sum(), "reliab": 2 * h / (1 + h)}
            for nm, k in (("all", m.notna()), ("ktea3", m.notna() & k3), ("wj4", m.notna() & ~k3)):
                r["r " + nm], pv = stats.pearsonr(m[k], e[k])
                r["rank " + nm] = stats.spearmanr(m[k], e[k])[0]
                if nm == "all":
                    r["p"] = pv
            out.append(r)
    o = pd.DataFrame(out)
    s = o.p.sort_values()
    o["holm"] = (s * np.arange(len(s), 0, -1)).cummax().clip(upper=1)
    print(f"{len(o)} values; null sd of r: all {len(y) ** -.5:.3f}, one instrument about {k3.sum() ** -.5:.3f}")
    print(o.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
