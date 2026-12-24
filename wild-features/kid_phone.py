"""How close each answer sounds to the expected text, from a children's speech model (all three tasks).

drivendata/pasketti-phonetic (WavLM Large fine-tuned on child speech, bigcode-openrail-m; named as allowed in the problem
description); expected text -> phonemes from CMUdict. For each clip on its own:
  k_dist  phoneme edit distance between the model's reading and the expected text / the longer length (0 = same)
  k_fit   CTC log-probability of the expected phonemes minus the best free path, per phoneme
  k_conf  mean probability of the sounds it heard;  k_n  how many;  k_span  seconds from the first to the last
The score of a clip depends only on that clip and its expected text (no test statistics, no other clips).
Texts and readings are not written anywhere; the output keeps filename + the numbers.
  [SHARD=k/n THREADS=t] python wild-features/kid_phone.py <audio_dir> <clip_metadata.csv> <train_clip_metadata.csv> <out.parquet> [limit]
"""
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from huggingface_hub import hf_hub_download
from transformers import WavLMForCTC

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phone_ctc import ctc_logp, lexicon  # noqa: E402

NAME = "drivendata/pasketti-phonetic"
COLS = ["k_dist", "k_fit", "k_conf", "k_n", "k_span"]
SILENT = "|͡\u0303ː"  # word space, tie bar, nasal mark, length: not sounds of their own
# ARPAbet phone -> units; a unit is the set of the model's symbols that count as that sound
PH = {"AA": ["ɑɔɐ"], "AE": ["æ"], "AH": ["ʌəɐ"], "AO": ["ɔɑo"], "AW": ["ɑæɐ", "ʊ"], "AY": ["ɑɐ", "ɪ"], "B": ["b"],
      "CH": ["ʧ"], "D": ["dɾ"], "DH": ["ð"], "EH": ["ɛ"], "ER": ["ɚ"], "EY": ["e", "ɪ"], "F": ["f"], "G": ["gɟ"],
      "HH": ["h"], "IH": ["ɪ"], "IY": ["i"], "JH": ["ʤ"], "K": ["kc"], "L": ["lɫɬ"], "M": ["m"], "N": ["n"], "NG": ["ŋ"],
      "OW": ["o", "ʊ"], "OY": ["ɔo", "ɪ"], "P": ["p"], "R": ["ɹr"], "S": ["s"], "SH": ["ʃ"], "T": ["tɾʔ"], "TH": ["θ"],
      "UH": ["ʊ"], "UW": ["u"], "V": ["v"], "W": ["w"], "Y": ["j"], "Z": ["z"], "ZH": ["ʒ"]}
UNITS = sorted({u for us in PH.values() for u in us})


def units(lex, text):
    """Units of a text, first CMUdict pronunciation of each word (a word not in the dictionary is left out)."""
    ws = re.findall(r"[a-z']+", str(text).lower().replace("’", "'"))
    return [UNITS.index(u) for w in ws if w in lex for p in lex[w][0] for u in PH[p]]


def edit(heard, want):
    """Edit distance between heard symbols and units (a symbol matches a unit that contains it)."""
    d = np.arange(len(want) + 1)
    for i, x in enumerate(heard, 1):
        prev, d[0] = d[0], i
        for j, u in enumerate(want, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x not in UNITS[u]))
    return int(d[-1])


def score(full, want, sym, silent):
    """full: frames x symbols log-probs; want: units; sym: id -> symbol; silent: ids that count as blank."""
    unit_lp = np.stack([np.logaddexp.reduce(full[:, [i for i, s in sym.items() if s in u and i not in silent]], 1)
                        for u in UNITS], 1)
    blank = np.logaddexp.reduce(full[:, silent], 1)
    free = np.maximum(unit_lp.max(1), blank).sum()
    top = full.argmax(1)
    on = [t for t in range(len(top)) if top[t] not in silent and (t == 0 or top[t] != top[t - 1])]
    heard = [sym[top[t]] for t in on]
    r = dict(k_dist=edit(heard, want) / max(len(heard), len(want)), k_n=len(on),
             k_fit=(ctc_logp(unit_lp, blank, [want])[0] - free) / len(want),
             k_span=(on[-1] - on[0]) * 0.02 if on else 0.0)
    r["k_conf"] = float(np.exp(full[on, top[on]]).mean()) if on else np.nan
    return r


def main():
    adir, meta, _, out = sys.argv[1:5]
    limit = int(sys.argv[5]) if len(sys.argv) > 5 else None
    torch.set_num_threads(int(os.environ.get("THREADS", "4")))
    v = json.load(open(hf_hub_download(NAME, "vocab.json"), encoding="utf-8"))
    sym = {i: s for s, i in v.items()}
    silent = [v["<blank>"]] + [v[s] for s in SILENT]
    assert not {x for u in UNITS for x in u} - set(v)
    model = WavLMForCTC.from_pretrained(NAME).eval()
    lex = lexicon()
    c = pd.read_csv(meta)
    if limit:
        c = c.sample(limit, random_state=0)
    k, n = map(int, os.environ.get("SHARD", "0/1").split("/"))
    c = c.iloc[k::n]
    want = {e: units(lex, e) for e in c.expected_text.unique()}
    rows, bad, t0 = [], 0, time.time()
    for i, (f, e) in enumerate(zip(c.filename, c.expected_text)):
        r = {"filename": f}
        try:
            y, sr = sf.read(os.path.join(adir, os.path.basename(f)), dtype="float32")
            if y.ndim > 1:
                y = y.mean(1)
            assert sr == 16000 and len(y) > 1600
            y = (y - y.mean()) / np.sqrt(y.var() + 1e-7)
            full = []
            for a in range(0, len(y), 30 * sr):  # the model was trained on clips of at most 30 s
                if len(y[a:a + 30 * sr]) > 1600:
                    with torch.no_grad():
                        x = model(torch.from_numpy(y[a:a + 30 * sr])[None]).logits[0]
                    full.append(torch.log_softmax(x.double(), -1).numpy())
            r.update(score(np.concatenate(full), want[e], sym, silent))
        except Exception:
            bad += 1
        rows.append(r)
        if (i + 1) % 100 == 0:
            print(f"{i + 1}/{len(c)} {time.time() - t0:.0f}s bad {bad}", flush=True)
    pd.DataFrame(rows, columns=["filename"] + COLS).to_parquet(out, index=False)
    print(f"done {len(rows)} clips, failed {bad}, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
