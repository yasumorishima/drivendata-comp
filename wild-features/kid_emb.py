"""Private #30: one embedding per clip from the children's speech model (drivendata/pasketti-phonetic, WavLM Large).

For each clip on its own: hidden states after layers 6, 12, 18 and 24, averaged over the frames from the first to the last
heard sound (all frames if nothing was heard). 4 x 1024 numbers, e0..e4095 (float16), layers in that order.
The output is derived from competition audio: private data-cache only, never git, a log or an artifact.
  [SHARD=k/n THREADS=t] python wild-features/kid_emb.py <audio_dir> <clip_metadata.csv> <train_clip_metadata.csv> <out.parquet> [limit]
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

LAYERS = [6, 12, 18, 24]


def main():
    adir, meta, _, out = sys.argv[1:5]
    limit = int(sys.argv[5]) if len(sys.argv) > 5 else None
    torch.set_num_threads(int(os.environ.get("THREADS", "4")))
    v = json.load(open(hf_hub_download(NAME, "vocab.json"), encoding="utf-8"))
    silent = torch.tensor([v["<blank>"]] + [v[s] for s in SILENT])
    model = WavLMForCTC.from_pretrained(NAME).eval()
    c = pd.read_csv(meta)
    if limit:
        c = c.sample(limit, random_state=0)
    k, n = map(int, os.environ.get("SHARD", "0/1").split("/"))
    c = c.iloc[k::n]
    embs, bad, t0 = [], 0, time.time()
    for i, f in enumerate(c.filename):
        e = np.full(1024 * len(LAYERS), np.nan, np.float32)
        try:
            y, sr = sf.read(os.path.join(adir, os.path.basename(f)), dtype="float32")
            if y.ndim > 1:
                y = y.mean(1)
            assert sr == 16000 and len(y) > 1600
            y = (y - y.mean()) / np.sqrt(y.var() + 1e-7)
            hs, tops = [], []
            for a in range(0, len(y), 30 * sr):
                if len(y[a:a + 30 * sr]) > 1600:
                    with torch.no_grad():
                        o = model(torch.from_numpy(y[a:a + 30 * sr])[None], output_hidden_states=True)
                    assert len(o.hidden_states) == 25
                    hs.append(torch.cat([o.hidden_states[j][0] for j in LAYERS], 1))
                    tops.append(o.logits[0].argmax(1))
            h, on = torch.cat(hs), torch.nonzero(~torch.isin(torch.cat(tops), silent)).ravel()
            if len(on):
                h = h[on[0]:on[-1] + 1]
            e = h.mean(0).numpy()
        except Exception:
            bad += 1
        embs.append(e.astype(np.float16))
        if (i + 1) % 100 == 0:
            print(f"{i + 1}/{len(c)} {time.time() - t0:.0f}s bad {bad}", flush=True)
    df = pd.DataFrame(np.stack(embs), columns=[f"e{j}" for j in range(1024 * len(LAYERS))])
    df.insert(0, "filename", c.filename.to_numpy())
    df.to_parquet(out, index=False)
    print(f"done {len(df)} clips, failed {bad}, inf {int(np.isinf(df.iloc[:, 1:].to_numpy()).sum())}, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
