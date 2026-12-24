"""What each child said, as the children's speech model heard it: sounds, times and how sure the model was (all tasks).

Same model as kid_phone.py. Saved per clip so that features of *how* an answer went wrong can be built locally:
  r_heard  heard symbols, one character each;  r_on  start frame of each (20 ms);  r_p  probability of each (0-100);
  r_word   index of the word (between word spaces) each symbol belongs to;  r_nf  number of frames in the clip
A clip's row depends only on that clip. The output is derived from competition audio: it goes to the private data-cache only,
never to git, a log or an artifact. No one reads the test rows; they are only turned into features by code.
  [SHARD=k/n THREADS=t] python wild-features/kid_read.py <audio_dir> <clip_metadata.csv> <train_clip_metadata.csv> <out.parquet> [limit]
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from huggingface_hub import hf_hub_download
from transformers import WavLMForCTC

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kid_phone import NAME, SILENT  # noqa: E402

COLS = ["r_heard", "r_on", "r_p", "r_word", "r_nf"]


def read(full, sym, silent, space):
    top, p = full.argmax(1), np.exp(full.max(1))
    heard, on, pr, word, w = [], [], [], [], 0
    for t in range(len(top)):
        if t and top[t] == top[t - 1]:
            continue
        if top[t] == space:
            w += bool(word) and word[-1] == w
        elif top[t] not in silent:
            heard.append(sym[top[t]]), on.append(t), pr.append(round(100 * p[t])), word.append(w)
    return dict(r_heard="".join(heard), r_on=on, r_p=pr, r_word=word, r_nf=len(top))


def main():
    adir, meta, _, out = sys.argv[1:5]
    limit = int(sys.argv[5]) if len(sys.argv) > 5 else None
    torch.set_num_threads(int(os.environ.get("THREADS", "4")))
    v = json.load(open(hf_hub_download(NAME, "vocab.json"), encoding="utf-8"))
    sym = {i: s for s, i in v.items()}
    silent = {v["<blank>"]} | {v[s] for s in SILENT}
    assert all(len(s) == 1 for i, s in sym.items() if i not in silent and not s.startswith("<"))
    model = WavLMForCTC.from_pretrained(NAME).eval()
    c = pd.read_csv(meta)
    if limit:
        c = c.sample(limit, random_state=0)
    k, n = map(int, os.environ.get("SHARD", "0/1").split("/"))
    c = c.iloc[k::n]
    rows, bad, t0 = [], 0, time.time()
    for i, f in enumerate(c.filename):
        r = {"filename": f}
        try:
            y, sr = sf.read(os.path.join(adir, os.path.basename(f)), dtype="float32")
            if y.ndim > 1:
                y = y.mean(1)
            assert sr == 16000 and len(y) > 1600
            y = (y - y.mean()) / np.sqrt(y.var() + 1e-7)
            full = []
            for a in range(0, len(y), 30 * sr):
                if len(y[a:a + 30 * sr]) > 1600:
                    with torch.no_grad():
                        x = model(torch.from_numpy(y[a:a + 30 * sr])[None]).logits[0]
                    full.append(torch.log_softmax(x.double(), -1).numpy())
            r.update(read(np.concatenate(full), sym, silent, v["|"]))
        except Exception:
            bad += 1
        rows.append(r)
        if (i + 1) % 100 == 0:
            print(f"{i + 1}/{len(c)} {time.time() - t0:.0f}s bad {bad}", flush=True)
    pd.DataFrame(rows, columns=["filename"] + COLS).to_parquet(out, index=False)
    print(f"done {len(rows)} clips, failed {bad}, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
