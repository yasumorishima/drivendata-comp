"""Speech onset per clip of the one-word tasks with Silero VAD 6.3 (MIT), default settings; each clip on its own.

  python wild-features/vad_onset.py <audio.tar> <clip_metadata.csv> <out.parquet> [n_proc]
Columns: v_on (start of the first speech, s), v_last (start of the last speech, s), v_gap (longest silence between speech
segments, s), v_nseg. The output stays outside the repo. Prints counts only.
"""
import io
import os
import sys
import tarfile
from math import gcd
from multiprocessing import Pool

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from scipy.signal import resample_poly

V = None


def work(a):
    global V
    from silero_vad import get_speech_timestamps, load_silero_vad
    torch.set_num_threads(1)
    V = V or load_silero_vad(onnx=True)
    tar, names = a
    out = []
    with tarfile.open(tar) as t:
        for m in t:
            f = os.path.basename(m.name)
            if f not in names:
                continue
            y, sr = sf.read(io.BytesIO(t.extractfile(m).read()), dtype="float32", always_2d=True)
            y = y.mean(axis=1)
            if sr != 16000:
                g = gcd(sr, 16000)
                y = resample_poly(y, 16000 // g, sr // g).astype(np.float32)
            g = np.array([[s["start"], s["end"]] for s in get_speech_timestamps(torch.from_numpy(y), V)]) / 16000
            r = {"filename": names[f], "v_nseg": len(g)}
            if len(g):
                r.update(v_on=g[0, 0], v_last=g[-1, 0], v_gap=(g[1:, 0] - g[:-1, 1]).max() if len(g) > 1 else 0.0)
            out.append(r)
    return out


def main():
    tar, meta, out = sys.argv[1:4]
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    c = pd.read_csv(meta)
    c = c[c.task.isin(["blending", "deletion"])]
    names = {os.path.basename(f): f for f in c.filename}
    k = list(names)
    with Pool(n) as p:
        d = pd.DataFrame(sum(p.map(work, [(tar, {f: names[f] for f in k[i::n]}) for i in range(n)]), []))
    assert len(d) == len(c) and d.filename.is_unique
    d.to_parquet(out)
    print("clips", len(d), "no speech found", int((d.v_nseg == 0).sum()), "median segments", d.v_nseg.median())


if __name__ == "__main__":
    main()
