"""Private #76: partial credit in sentence repetition from a larger recogniser (Parakeet TDT 0.6b v2, CC-BY-4.0, int8, CPU).

Each clip is transcribed on its own, straight from the audio tar. Per clip: words of the expected sentence said in order
(longest common subsequence) / its length, and words said / its length. Transcripts are not saved.
  python wild-features/partial.py <audio.tar> <clip_metadata.csv> <model_dir> <out.parquet> <part> <parts> [limit]
WHISPER=base.en uses faster-whisper instead (comparison). Needs onnx-asr 0.14.0 (MIT). Prints aggregates only.
"""
import io
import os
import re
import sys
import tarfile
import time

import numpy as np
import pandas as pd
import soundfile as sf


def words(x):
    return re.findall(r"[a-z']+", str(x).lower())


def lcs(a, b):
    p = [0] * (len(b) + 1)
    for x in a:
        q = [0]
        for j, y in enumerate(b):
            q.append(p[j] + 1 if x == y else max(p[j + 1], q[j]))
        p = q
    return p[-1]


def reader(mdir):
    if os.environ.get("WHISPER"):
        from faster_whisper import WhisperModel
        m = WhisperModel(os.environ["WHISPER"], device="cpu", compute_type="int8", cpu_threads=1)
        return lambda y: " ".join(s.text for s in m.transcribe(y, beam_size=1, language="en", condition_on_previous_text=False, without_timestamps=True)[0])
    import onnx_asr
    import onnxruntime as rt
    o = rt.SessionOptions()
    o.intra_op_num_threads = o.inter_op_num_threads = 1
    m = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v2", mdir, quantization="int8", sess_options=o, providers=["CPUExecutionProvider"])
    return lambda y: m.recognize(y, sample_rate=16000)


def main():
    tar, meta, mdir, out = sys.argv[1:5]
    part, parts = int(sys.argv[5]), int(sys.argv[6])
    c = pd.read_csv(meta)
    c = c[c.task == "sentence_repetition"].sample(frac=1, random_state=0)
    c = c.iloc[:int(sys.argv[7])] if len(sys.argv) > 7 else c
    c = c.iloc[part::parts]
    want = {os.path.basename(f): (f, words(e)) for f, e in zip(c.filename, c.expected_text)}
    read, rows, bad, t0, sec = reader(mdir), [], 0, time.time(), 0.0
    with tarfile.open(tar) as t:
        for m in t:
            k = os.path.basename(m.name)
            if k not in want:
                continue
            f, e = want[k]
            try:
                y, sr = sf.read(io.BytesIO(t.extractfile(m).read()), dtype="float32")
                assert sr == 16000
                h = words(read(y if y.ndim == 1 else y.mean(axis=1)))
                rows.append({"filename": f, "part": lcs(h, e) / len(e), "said": len(h) / len(e)})
                sec += len(y) / sr
            except Exception as x:
                bad += 1
                rows.append({"filename": f, "part": np.nan, "said": np.nan})
                print("failed:", type(x).__name__, flush=True)
            if len(rows) % 200 == 0:
                print(part, "done", len(rows), "of", len(want), f"{time.time() - t0:.0f}s", flush=True)
    assert len(rows) == len(want)
    pd.DataFrame(rows).to_parquet(out)
    print(f"part {part}: clips {len(rows)}, failed {bad}, {time.time() - t0:.0f}s for {sec:.0f}s of audio")


if __name__ == "__main__":
    main()
