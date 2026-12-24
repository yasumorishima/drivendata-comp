"""11-29 analysis on v28 (no new part yet): do the syntax of a word pair (parts of speech, dependency link, noun
chunk, subject side) and the type of its sentence explain what v28 gets wrong? Out-of-fold v28 probabilities (seed 0,
5 folds, n120), then the residual y - p by bins of each syntax feature, for all pairs and for pairs no LLM abstract
voted for (llm_votes == 0).

  PYTHONHASHSEED=0 python whats-up-docs/ana1129.py <data_dir>
Writes ~/drivendata-env/whats-up-docs/work/ana1129-pairs.parquet (pair features, y, p; outside the repo) and prints only bins.
Parser: spaCy en_core_web_sm (MIT).
"""

import os
import re
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
import spacy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v10  # noqa: E402
import v17  # noqa: E402
from v5 import load_picks  # noqa: E402
from v9 import oof  # noqa: E402
from v18 import Bag  # noqa: E402
from v21 import ABS4, load3  # noqa: E402
from v28 import FEATS, build  # noqa: E402

OUT = os.path.expanduser("~/drivendata-env/whats-up-docs/work")
NLP = spacy.load("en_core_web_sm", disable=["ner", "lemmatizer"])
SUBJ = {"nsubj", "nsubjpass", "csubj"}
OBJ = {"dobj", "pobj", "attr", "oprd"}


def depth(t):
    d = 0
    while t.head.i != t.i and d < 50:
        t, d = t.head, d + 1
    return d


def sent_type(doc):
    low = doc.text.lower()
    if re.search(r"\b(we|our|this paper|this study|this work)\b", low):
        return "self"
    if re.search(r"\b(results?|show|find|found|demonstrate|suggest|indicate)\w*\b", low):
        return "finding"
    if re.search(r"\(\s*\d{4}|et al|\[\d", low):
        return "cite"
    return "other"


def syntax(sents):
    """Per pair: features of its best occurrence (the one closest to the root) over the candidate sentences."""
    best = {}
    keys = list(sents)
    for k, doc in zip(keys, NLP.pipe([sents[k] for k in keys], batch_size=64)):
        chunk = {}
        for ci, c in enumerate(doc.noun_chunks):
            for t in c:
                chunk[t.i] = ci
        st = sent_type(doc)
        sub = []  # (word, spacy token) in tokens() order
        for t in doc:
            for w in re.findall(r"[a-z0-9]+", t.text.lower()):
                sub.append((w, t))
        for (w1, t1), (w2, t2) in zip(sub, sub[1:]):
            dep = min(depth(t1), depth(t2))
            f = {"pos": f"{t1.pos_}_{t2.pos_}", "pos1": t1.pos, "pos2": t2.pos, "link": float(t1.i == t2.i or t1.head.i == t2.i or t2.head.i == t1.i),
                 "chunk": float(t1.i in chunk and chunk.get(t1.i) == chunk.get(t2.i)),
                 "subj": float(any(a.dep_ in SUBJ for x in (t1, t2) for a in [x, *x.ancestors])),
                 "obj": float(t1.dep_ in OBJ or t2.dep_ in OBJ), "root": float(t1.dep_ == "ROOT" or t2.dep_ == "ROOT"),
                 "depth": dep, "stype": st}
            p = (w1, w2)
            if p not in best or dep < best[p]["depth"]:
                best[p] = f
    return best


def main():
    d = sys.argv[1].rstrip("/") + "/"
    os.makedirs(OUT, exist_ok=True)
    tr = pd.read_csv(d + "train.csv")
    refs, texts, res = oof(d)
    a2, a3, a4 = v17.load2(d), load3(d), load3(d, ABS4)
    pk = load_picks(d, tr.paper_id)
    b = build(tr, refs, texts, res, pk, a2, a3, a4, 120)
    print("built", len(b), flush=True)
    out = []
    for f in range(5):
        tr_ids = [i for i, x in res.items() if x[2] != f]
        te_ids = [i for i, x in res.items() if x[2] == f]
        m = Bag(FEATS, 0).fit(v10.with_te([b[i][0] for i in tr_ids]))
        erows = [b[i][0].copy() for i in te_ids]
        v10.target_encode([b[i][0] for i in tr_ids], erows)
        for i, r in zip(te_ids, erows):
            sx = syntax(b[i][1])
            miss = defaultdict(lambda: np.nan)
            g = pd.DataFrame([sx.get(p, miss) for p in r.pair])
            g["paper"], g["fold"], g["y"], g["p"], g["llm_votes"] = i, f, r.y.values, m.predict(r), r.llm_votes.values
            out.append(g)
        print("fold", f, flush=True)
    a = pd.concat(out, ignore_index=True)
    a.to_parquet(f"{OUT}/ana1129-pairs.parquet")
    a["res"] = a.y - a.p
    a["depth"] = a.depth.clip(upper=4)
    top = a.pos.value_counts().index[:12]
    a["pos"] = a.pos.where(a.pos.isin(top), "rest")
    for name, s in (("all", a), ("novote", a[a.llm_votes == 0])):
        print(f"== {name}: n {len(s)} y {s.y.mean():.4f} p {s.p.mean():.4f}")
        for c in ["pos", "link", "chunk", "subj", "obj", "root", "depth", "stype"]:
            t = s.groupby(c).agg(n=("y", "size"), y=("y", "mean"), p=("p", "mean"), res=("res", "mean"))
            t["share"] = t.n / len(s)
            print(f"-- {c}\n" + t.round(4).to_string(), flush=True)


if __name__ == "__main__":
    main()
