"""Issue #3: one embedding per clip from the Whisper base.en encoder (MIT weights, transformers, CPU).

For each clip on its own: run the encoder on the clip (Whisper pads to 30 s), keep only the frames that cover the
audio (50 frames per second), and store the mean and the standard deviation of those frames (512 + 512 numbers).
The embedding of a clip depends only on that clip. Output: filename + e0..e1023 (float16), kept out of git and
out of Actions artifacts (private data cache only).
  [SHARD=k/n THREADS=t] python wild-features/clip_emb.py <audio_dir> <clip_metadata.csv> <train_clip_metadata.csv> <out.parquet> [limit]
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from transformers import WhisperModel, WhisperProcessor

NAME = "openai/whisper-base.en"


def main():
    adir, meta, _, out = sys.argv[1:5]
    limit = int(sys.argv[5]) if len(sys.argv) > 5 else None
    torch.set_num_threads(int(os.environ.get("THREADS", "4")))
    proc = WhisperProcessor.from_pretrained(NAME)
    enc = WhisperModel.from_pretrained(NAME).encoder.eval()
    c = pd.read_csv(meta)
    if limit:
        c = c.sample(limit, random_state=0)
    k, n = map(int, os.environ.get("SHARD", "0/1").split("/"))
    c = c.iloc[k::n]
    names, embs, bad, t0 = [], [], 0, time.time()
    for i, f in enumerate(c.filename):
        e = np.full(1024, np.nan, np.float32)
        try:
            y, sr = sf.read(os.path.join(adir, os.path.basename(f)), dtype="float32")
            if y.ndim > 1:
                y = y.mean(1)
            assert sr == 16000 and len(y) > 1600
            y = y[:16000 * 30]
            feats = proc(y, sampling_rate=16000, return_tensors="pt").input_features
            with torch.no_grad():
                h = enc(feats).last_hidden_state[0]
            m = max(1, min(h.shape[0], int(np.ceil(len(y) / 16000 * 50))))
            h = h[:m].numpy()
            e = np.concatenate([h.mean(0), h.std(0)])
        except Exception:
            bad += 1
        names.append(f)
        embs.append(e.astype(np.float16))
        if (i + 1) % 500 == 0:
            print(f"{i + 1}/{len(c)} {time.time() - t0:.0f}s bad {bad}", flush=True)
    df = pd.DataFrame(np.stack(embs), columns=[f"e{j}" for j in range(1024)])
    df.insert(0, "filename", names)
    df.to_parquet(out, index=False)
    print(f"done {len(df)} clips, failed {bad}, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
