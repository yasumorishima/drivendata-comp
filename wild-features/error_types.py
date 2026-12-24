"""Private #28: types of answers, from kid_read.py. One row per clip; feature list fixed before looking at the outcome.

Sounds are compared with the expected text (CMUdict units, kid_phone.py). All clips:
  e_none   1 if at most one sound was heard;  e_onset  seconds to the first sound
blending:  e_seg   longest gap between sounds inside the answer (s) - said in pieces, not blended
one word:  e_first / e_last  share of the expected word matched from its start / end inside the best-matching stretch
deletion:  e_long  1 if every expected sound was heard in order with 2 or more extra sounds (the part was not taken off)
sentence:  e_omit / e_sub / e_ins  share of expected sounds left out / replaced / added;  e_break  how far (0-1) the child
           got before the first run of 3 lost sounds;  e_pause  longest gap (s)
adjusted(): value minus the train mean of clips with the same item and item_score (pulled to the task x score mean with
the weight of 10 clips). Usage: import from a comparison script.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kid_phone import UNITS, units  # noqa: E402
from phone_ctc import lexicon  # noqa: E402

FEATS = {"blending": ["e_none", "e_onset", "e_seg", "e_first", "e_last"],
         "deletion": ["e_none", "e_onset", "e_first", "e_last", "e_long"],
         "sentence_repetition": ["e_none", "e_onset", "e_omit", "e_sub", "e_ins", "e_break", "e_pause"]}


def align(heard, want):
    """Edit alignment. Returns per wanted unit 'm' (match), 's' (replaced) or 'd' (left out), and the number added."""
    n, m = len(heard), len(want)
    d = np.zeros((n + 1, m + 1), int)
    d[:, 0], d[0] = np.arange(n + 1), np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (heard[i - 1] not in UNITS[want[j - 1]]))
    i, j, ops, ins = n, m, [""] * m, 0
    while i or j:
        if i and j and d[i, j] == d[i - 1, j - 1] + (heard[i - 1] not in UNITS[want[j - 1]]):
            ops[j - 1] = "m" if heard[i - 1] in UNITS[want[j - 1]] else "s"
            i, j = i - 1, j - 1
        elif j and d[i, j] == d[i, j - 1] + 1:
            ops[j - 1] = "d"
            j -= 1
        else:
            ins, i = ins + 1, i - 1
    return "".join(ops), ins


def lead(ops):
    return len(ops) - len(ops.lstrip("m"))


def clip(task, heard, on, want):
    n, gaps = len(heard), np.diff(on) * 0.02 if len(on) > 1 else np.zeros(1)
    r = {"e_none": float(n <= 1), "e_onset": on[0] * 0.02 if n else np.nan}
    if n <= 1:
        return r  # the other types need an answer
    if task == "sentence_repetition":
        ops, ins = align(heard, want)
        k = min([i for i in range(len(ops) - 2) if "m" not in ops[i:i + 3]], default=len(ops))
        r.update(e_omit=ops.count("d") / len(ops), e_sub=ops.count("s") / len(ops), e_ins=ins / len(ops),
                 e_break=k / len(ops), e_pause=gaps.max())
        return r
    a, b = 0, 0  # longest start / end of the word heard anywhere (children often repeat the prompt first)
    for i in range(n):
        x = 0
        while x < len(want) and i + x < n and heard[i + x] in UNITS[want[x]]:
            x += 1
        z = 0
        while z < len(want) and i - z >= 0 and heard[i - z] in UNITS[want[-1 - z]]:
            z += 1
        a, b = max(a, x), max(b, z)
    r.update(e_first=a / len(want), e_last=b / len(want))
    if task == "blending":
        r["e_seg"] = gaps.max()
    else:
        ops, ins = align(heard, want)
        r["e_long"] = float(set(ops) == {"m"} and ins >= 2)
    return r


def table(meta, reads):
    lex = lexicon()
    x = meta.merge(reads, on="filename")
    assert reads.filename.is_unique and len(x) == len(meta), "clips missing"
    want = {e: units(lex, e) for e in x.expected_text.unique()}
    rows = [clip(t, h, o, want[e]) if isinstance(h, str) else {}
            for t, h, o, e in zip(x.task, x.r_heard, x.r_on, x.expected_text)]
    return pd.concat([x[["filename", "subject_id", "task", "expected_text", "item_score"]].reset_index(drop=True),
                      pd.DataFrame(rows)], axis=1)


def adjusted(tr, x, v):
    """v of the scored clips in x with item x score means of the train clips tr taken out."""
    tr, x = (t[t.item_score.notna() & t[v].notna()] for t in (tr, x))
    cell, item = ["task", "item_score"], ["task", "expected_text", "item_score"]
    m = tr.groupby(cell)[v].mean().rename("m").reset_index()
    g = tr.groupby(item)[v].agg(s="sum", n="size").reset_index()
    t = x[item].merge(m, on=cell, how="left").merge(g, on=item, how="left").fillna({"s": 0, "n": 0})
    return x.assign(q=x[v].to_numpy() - ((t.s + 10 * t.m) / (t.n + 10)).to_numpy())
