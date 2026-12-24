"""Private #26: how much the child said in sentence repetition (phonemes heard by the children's speech model).

Arms (same run, same folds; v3 model = average of Ridge and TabPFN v2):
  base = v5
  adj  = v5 + student mean of k_n minus the train mean of the same sentence (pulled towards the task mean with the weight
         of 10 clips), divided by the train sd (main comparison: which sentences were given is taken out)
  raw  = v5 + student mean of k_n (what the screen looked at)
  ktea = v5 + adj for ktea3 students only; wj4 students and missing values get the ktea3 mean (private #27)
All sentence repetition clips count, scored or not. Means and sd come from train clips. Segments as in compare_sr.py.
The idea was picked from a screen of 20 values on these same students, so this CV is optimistic (new seeds do not fix that).
  [SEEDS=0,1,2 ARMS=base,adj,raw SEGMENTS=1 PRINT_R2=1] python wild-features/compare_said.py <data_dir> <forced_dir> <kid_dir>
Prints aggregates only.
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline as B  # noqa: E402
import compare_add as A  # noqa: E402
import compare_kid as K  # noqa: E402
import compare_sr as S  # noqa: E402

TASK = "sentence_repetition"


def said(tr, x, index):
    tr, x = (v[(v.task == TASK) & v.k_n.notna()] for v in (tr, x))
    m, sd = tr.k_n.mean(), tr.k_n.std()
    g = tr.groupby("expected_text").k_n.agg(["sum", "size"])
    item = (g["sum"] + 10 * m) / (g["size"] + 10)
    adj = (x.k_n - x.expected_text.map(item).fillna(m)) / sd
    by = x.subject_id
    return (adj.groupby(by).mean().rename("said_adj").to_frame().reindex(index),
            x.k_n.groupby(by).mean().rename("said_raw").to_frame().reindex(index))


def ktea_only(adj, ktea3):
    v = adj.said_adj.where(ktea3.astype(bool))
    return v.fillna(v.mean()).rename("said_ktea3").to_frame()


def main():
    d, fd, kd = (x.rstrip("/") + "/" for x in sys.argv[1:4])
    f0, _ = B.table(d, "train")
    y = pd.read_csv(d + "train_labels.csv").set_index("subject_id").outcome_score.reindex(f0.index)
    v4 = f0.join(A.forced_table(d, fd, "train")[0][K.DEL])
    x, _ = K.clips(d, kd, "train")
    adj, raw = said(x, x, f0.index)
    print(f"students {adj.said_adj.notna().sum()}/{len(adj)}; corr with outcome: "
          f"adj {adj.said_adj.corr(y):.3f} raw {raw.said_raw.corr(y):.3f}; adj/raw {adj.said_adj.corr(raw.said_raw):.3f}", flush=True)
    variants = {"base": v4, "adj": v4.join(adj), "raw": v4.join(raw), "ktea": v4.join(ktea_only(adj, f0.ktea3))}
    orig = S.arm_tables
    S.arm_tables = lambda k, _, X, sr, y, a, b: orig("base", variants[k], X, sr, y, a, b)
    os.environ.setdefault("ARMS", "base,adj,raw")
    sys.argv = sys.argv[:3]
    S.main()


if __name__ == "__main__":
    main()
