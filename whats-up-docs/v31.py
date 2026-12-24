"""Extractive v31: v28 plus the syntax of each word pair for the pair model.

11-29 analysis (ana1129): among pairs no LLM abstract voted for, v28 under-rates noun-noun, noun-and, adjective-noun
pairs and pairs inside one noun chunk, and over-rates pairs in citing sentences and pairs holding the main verb.
v28 sees no parts of speech. New columns, from the pair's occurrence closest to the parse root over the candidate
sentences (spaCy en_core_web_sm, MIT): pos1, pos2 (UPOS ids), chunk, link, depth, subj, obj, root, and the
sentence type (st_self, st_find, st_cite).

  PYTHONHASHSEED=0 python whats-up-docs/v31.py cv <data_dir>          # v28 vs v31, 5 folds x 3 seeds, same run
  python whats-up-docs/v31.py submit <data_dir> <out.csv>
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v10  # noqa: E402
import v17  # noqa: E402
import v26  # noqa: E402
from extractive import rouge2  # noqa: E402
from ana1129 import syntax  # noqa: E402
from v5 import load_picks  # noqa: E402
from v9 import oof  # noqa: E402
from v11 import W, choose_units, mix  # noqa: E402
from v18 import Bag  # noqa: E402
from v21 import ABS4, load3  # noqa: E402

N = 120
SYN = ["pos1", "pos2", "chunk", "link", "depth", "subj", "obj", "root", "st_self", "st_find", "st_cite"]
SEEDS = [int(x) for x in os.environ.get("V31_SEEDS", "0,10,20").split(",")]
_feats = v26.feats


def add_syn(r, sents):
    sx = syntax(sents)
    nan = {c: np.nan for c in SYN}
    out = []
    for p in r.pair:
        f = sx.get(p)
        if f is None:
            out.append(nan)
            continue
        out.append({**{c: f[c] for c in SYN[:8]}, "st_self": float(f["stype"] == "self"),
                    "st_find": float(f["stype"] == "finding"), "st_cite": float(f["stype"] == "cite")})
    g = pd.DataFrame(out, index=r.index)
    for c in SYN:
        r[c] = g[c].astype(float)
    return r


def feats(df, text, s, l1, opening, picks, t2, t3, t4, *a, **k):
    r, sents = _feats(df, text, s, l1, opening, picks, t2, t3, t4, *a, **k)
    return add_syn(r, sents), sents


v26.feats = feats  # v28.build and v26.submit call v26.feats
v26.SETS["syn"] = v26.SETS["both"] + SYN
from v28 import build  # noqa: E402

SETS = {"v28": v26.SETS["both"], "v31": v26.SETS["syn"]}


def main():
    mode, d = sys.argv[1], sys.argv[2].rstrip("/") + "/"
    tr = pd.read_csv(d + "train.csv")
    refs, texts, res = oof(d)
    a2, a3, a4 = v17.load2(d), load3(d), load3(d, ABS4)
    pk = load_picks(d, tr.paper_id)
    b = build(tr, refs, texts, res, pk, a2, a3, a4, N)  # leaves v10.N_TOP = 120 for the test papers
    print("built", len(b), flush=True)
    if mode == "submit":
        os.environ["V26_SET"] = "syn"
        return v26.submit(d, tr, texts, b, pk, a2, a3, a4, sys.argv[3])
    for seed in SEEDS:
        for f in range(5):
            tr_ids = [i for i, x in res.items() if x[2] != f]
            te_ids = [i for i, x in res.items() if x[2] == f]
            trows = v10.with_te([b[i][0] for i in tr_ids])
            ms = {k: Bag(fs, seed).fit(trows) for k, fs in SETS.items()}
            erows = [b[i][0].copy() for i in te_ids]
            v10.target_encode([b[i][0] for i in tr_ids], erows)
            sc = {k: [] for k in SETS}
            for i, r in zip(te_ids, erows):
                for k, m in ms.items():
                    sc[k].append(rouge2(refs[i], choose_units(r, b[i][1], mix(r, m.predict(r), W))))
            print(f"seed {seed} fold {f} " + " ".join(f"{k} {np.mean(v):.5f}" for k, v in sc.items()), flush=True)
            if seed == SEEDS[0] and f == 0:
                g = ms["v31"].ms[0].booster_.feature_importance("gain")
                print("gain:", " ".join(f"{c} {x / g.sum():.3f}" for c, x in zip(SETS["v31"], g) if c in SYN + ["llm_votes"]), flush=True)


if __name__ == "__main__":
    main()
