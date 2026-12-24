"""Build what the v5 columns need from a fresh download, on the machine that uses it (nothing is stored elsewhere).

<data_dir> holds the files of the competition's data page. Both audio archives are unpacked next to it, every deletion clip
is scored by forced_feats.py (Whisper base.en, each clip on its own; WORKERS processes, 1 thread each), and the scores go to
<data_dir>/../forced-fresh/{train,test}.parquet, where v4.forced reads them. The unpacked audio is deleted at the end.
The v8 columns also need kid_phone.py on every sentence clip (hours on one runner), so they are not offered here.
  [WORKERS=4] python wild-features/fresh.py <data_dir>
Prints counts only (the Actions logs are public).
"""
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
NEED = ["submission_format.csv", "train_labels.csv"] + [
    f"{p}_{x}" for p in ("train", "test") for x in ("audio.tar", "clip_metadata.csv", "student_metadata.csv")]


def score(adir, meta, train_meta, out, work, workers):
    env = {**os.environ, "FORCED_TASKS": "deletion", "THREADS": "1", "OMP_NUM_THREADS": "1", "WHISPER_NAME": "openai/whisper-base.en"}
    parts = [f"{work}/{os.path.basename(out)}.{k}" for k in range(workers)]
    ps = [subprocess.Popen([sys.executable, f"{HERE}/forced_feats.py", adir, meta, train_meta, parts[k]],
                           env={**env, "SHARD": f"{k}/{workers}"}, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
          for k in range(workers)]
    codes = [p.wait() for p in ps]
    assert not any(codes), f"scoring failed: exit codes {codes}"
    a = pd.concat([pd.read_parquet(f) for f in parts], ignore_index=True)
    c = pd.read_csv(meta)
    assert a.filename.is_unique and set(a.filename) == set(c.filename[c.task == "deletion"])
    bad = int(a.f_post.isna().sum())
    assert bad <= 0.01 * len(a), f"{bad} of {len(a)} clips could not be scored"
    a.to_parquet(out, index=False)
    return len(a), bad


def main():
    d = os.path.abspath(sys.argv[1])
    miss = [f for f in NEED if not os.path.isfile(f"{d}/{f}")]
    assert not miss, f"{len(miss)} of {len(NEED)} files missing after the download"
    from huggingface_hub import snapshot_download
    snapshot_download("openai/whisper-base.en", allow_patterns=["*.json", "*.txt", "*.safetensors"])  # once, before the workers
    out = f"{os.path.dirname(d)}/forced-fresh"
    os.makedirs(out, exist_ok=True)
    work = tempfile.mkdtemp(dir=os.path.dirname(d))
    try:
        for p in ("train", "test"):
            t = time.time()
            with tarfile.open(f"{d}/{p}_audio.tar") as f:
                f.extractall(work, filter="data")
            n, bad = score(f"{work}/{p}_audio", f"{d}/{p}_clip_metadata.csv", f"{d}/train_clip_metadata.csv",
                           f"{out}/{p}.parquet", work, int(os.environ.get("WORKERS", os.cpu_count())))
            print(f"{p}: {n} clips scored, {bad} failed, {time.time() - t:.0f}s", flush=True)
    finally:
        shutil.rmtree(work)


if __name__ == "__main__":
    main()
