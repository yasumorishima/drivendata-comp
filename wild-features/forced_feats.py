"""Issue #11: score one-word answers (blending, deletion) against the expected word instead of transcribing them.

Whisper base.en (MIT weights, transformers, CPU). For each clip on its own:
  f_lp     mean log-probability per token of the expected word, teacher-forced after the start-of-transcript prompt
  f_gap    f_lp minus the mean log-probability per token of the greedy transcription (how far from what it heard)
  f_post   posterior of the expected word among the task's candidate words (its word list in the train metadata)
  f_rank   rank of the expected word among those candidates (0 = best), divided by the number of candidates
The score of a clip depends only on that clip and its expected word (no test statistics, no other clips).
Words and transcripts are not written anywhere; the output keeps filename + the four numbers.
  [SHARD=k/n THREADS=t FORCED_TASKS=deletion] python wild-features/forced_feats.py <audio_dir> <clip_metadata.csv> <train_clip_metadata.csv> <out.parquet> [limit]
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

TASKS = tuple(os.environ.get("FORCED_TASKS", "blending deletion").split())
NAME = os.environ.get("WHISPER_NAME", "openai/whisper-base.en")


def word_ids(tok, w):
    return tok(" " + str(w).strip().lower(), add_special_tokens=False).input_ids


def seq_logprobs(model, enc, prompt, cands):
    """Mean log-prob per token of each candidate token list after `prompt`, for one encoded clip.
    The prompt (and the cross-attention keys/values over the audio) is run once and shared by all candidates."""
    with torch.no_grad():
        out = model.model.decoder(input_ids=torch.tensor([prompt]), encoder_hidden_states=enc, use_cache=True)
        first = torch.log_softmax(model.proj_out(out.last_hidden_state[:, -1]), -1)[0]
        cache = out.past_key_values
        L = max(len(c) for c in cands)
        ids = torch.zeros((len(cands), L), dtype=torch.long)
        mask = torch.zeros((len(cands), L), dtype=torch.bool)
        for i, c in enumerate(cands):
            ids[i, :len(c)] = torch.tensor(c)
            mask[i, :len(c)] = True
        tok_lp = torch.zeros((len(cands), L))
        tok_lp[:, 0] = first[ids[:, 0]]
        more = mask.sum(1) > 1  # a one-token candidate is fully scored by the first step
        if more.any():
            n = int(more.sum())
            cache.batch_repeat_interleave(n)
            rest = model.model.decoder(input_ids=ids[more, :-1], encoder_hidden_states=enc.expand(n, -1, -1),
                                       past_key_values=cache, use_cache=True).last_hidden_state
            lp = torch.log_softmax(model.proj_out(rest), -1)
            tok_lp[more, 1:] = lp.gather(-1, ids[more, 1:].unsqueeze(-1)).squeeze(-1)
        tok_lp *= mask
    return (tok_lp.sum(1) / mask.sum(1)).numpy()


def main():
    adir, meta, train_meta, out = sys.argv[1:5]
    limit = int(sys.argv[5]) if len(sys.argv) > 5 else None
    torch.set_num_threads(int(os.environ.get("THREADS", "4")))
    proc = WhisperProcessor.from_pretrained(NAME)
    model = WhisperForConditionalGeneration.from_pretrained(NAME).eval()
    tok = proc.tokenizer
    prompt = tok.convert_tokens_to_ids(["<|startoftranscript|>", "<|notimestamps|>"])
    tr = pd.read_csv(train_meta)
    vocab = {t: sorted(set(tr.loc[tr.task == t, "expected_text"].str.strip().str.lower())) for t in TASKS}
    c = pd.read_csv(meta)
    c = c[c.task.isin(TASKS)]
    if limit:
        c = c.sample(limit, random_state=0)
    k, n = map(int, os.environ.get("SHARD", "0/1").split("/"))  # run part k of n (split by row order)
    c = c.iloc[k::n]
    rows, bad, t0 = [], 0, time.time()
    for k, (f, t, e) in enumerate(zip(c.filename, c.task, c.expected_text)):
        r = {"filename": f}
        try:
            y, sr = sf.read(os.path.join(adir, os.path.basename(f)), dtype="float32")
            if y.ndim > 1:
                y = y.mean(1)
            assert sr == 16000 and len(y) > 1600
            feats = proc(y, sampling_rate=16000, return_tensors="pt").input_features
            with torch.no_grad():
                enc = model.model.encoder(feats).last_hidden_state
                g = model.generate(feats, max_new_tokens=8, return_dict_in_generate=True)
            heard = [i for i in g.sequences[0].tolist() if i < tok.eos_token_id][:8] or [tok.eos_token_id]
            e = str(e).strip().lower()
            words = vocab[t] if e in vocab[t] else vocab[t] + [e]
            cands = [word_ids(tok, w) for w in words]
            lps = seq_logprobs(model, enc, prompt, cands + [heard])
            lp_heard, lps = lps[-1], lps[:-1]
            j = words.index(e)
            z = lps - lps.max()
            r.update(f_lp=lps[j], f_gap=lps[j] - lp_heard, f_post=np.exp(z[j]) / np.exp(z).sum(),
                     f_rank=(lps > lps[j]).sum() / len(words))
        except Exception:
            bad += 1
        rows.append(r)
        if (k + 1) % 500 == 0:
            print(f"{k + 1}/{len(c)} {time.time() - t0:.0f}s bad {bad}", flush=True)
    pd.DataFrame(rows).to_parquet(out, index=False)
    print(f"done {len(rows)} clips, failed {bad}, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
