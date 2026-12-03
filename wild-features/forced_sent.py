"""Score sentence-repetition clips against the expected sentence instead of transcribing them.

Whisper base.en (MIT weights, transformers, CPU), the same model and prompt as forced_feats.py. For each clip:
  s_lp    mean log-probability per token of the expected sentence, teacher-forced after the start-of-transcript prompt
  s_gap   s_lp minus the mean log-probability per token of Whisper's own greedy reading
  s_min   lowest token log-probability within the expected sentence (the worst-said part)
  s_low   share of the expected sentence's tokens with probability below 0.05
  s_post  posterior of the expected sentence among the task's sentences (its sentence list in the train metadata)
The score of a clip depends only on that clip and its expected sentence (no test statistics, no other clips).
Sentences and transcripts are not written anywhere; the output keeps filename + the five numbers.
  [SHARD=k/n THREADS=t] python wild-features/forced_sent.py <audio_dir> <clip_metadata.csv> <train_clip_metadata.csv> <out.parquet> [limit]
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

TASK = "sentence_repetition"
NAME = "openai/whisper-base.en"


def ids_of(tok, s):
    return tok(" " + " ".join(str(s).split()), add_special_tokens=False).input_ids


def token_logprobs(model, enc, prompt, cands):
    """Per-token log-probs (n x L, masked) of each candidate after `prompt`, for one encoded clip.
    The prompt is run once; its cache is repeated for all candidates."""
    with torch.no_grad():
        out = model.model.decoder(input_ids=torch.tensor([prompt]), encoder_hidden_states=enc, use_cache=True)
        first = torch.log_softmax(model.proj_out(out.last_hidden_state[:, -1]), -1)[0]
        cache = out.past_key_values
        n, L = len(cands), max(len(c) for c in cands)
        cache.batch_repeat_interleave(n)
        ids = torch.zeros((n, L), dtype=torch.long)
        mask = torch.zeros((n, L), dtype=torch.bool)
        for i, c in enumerate(cands):
            ids[i, :len(c)] = torch.tensor(c)
            mask[i, :len(c)] = True
        rest = model.model.decoder(input_ids=ids, encoder_hidden_states=enc.expand(n, -1, -1), past_key_values=cache,
                                   use_cache=True).last_hidden_state
        lp = torch.log_softmax(model.proj_out(rest), -1)
    tok_lp = torch.cat([first[ids[:, :1]], lp[:, :-1].gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)], 1)
    return tok_lp.numpy(), mask.numpy()


def main():
    adir, meta, train_meta, out = sys.argv[1:5]
    limit = int(sys.argv[5]) if len(sys.argv) > 5 else None
    torch.set_num_threads(int(os.environ.get("THREADS", "4")))
    proc = WhisperProcessor.from_pretrained(NAME)
    model = WhisperForConditionalGeneration.from_pretrained(NAME).eval()
    tok = proc.tokenizer
    prompt = tok.convert_tokens_to_ids(["<|startoftranscript|>", "<|notimestamps|>"])
    tr = pd.read_csv(train_meta)
    norm = lambda s: " ".join(str(s).split())  # noqa: E731
    sents = sorted(set(tr.loc[tr.task == TASK, "expected_text"].map(norm)))
    c = pd.read_csv(meta)
    c = c[c.task == TASK]
    if limit:
        c = c.sample(limit, random_state=0)
    k, n = map(int, os.environ.get("SHARD", "0/1").split("/"))
    c = c.iloc[k::n]
    rows, bad, t0 = [], 0, time.time()
    for k, (f, e) in enumerate(zip(c.filename, c.expected_text)):
        r = {"filename": f}
        try:
            y, sr = sf.read(os.path.join(adir, os.path.basename(f)), dtype="float32")
            if y.ndim > 1:
                y = y.mean(1)
            assert sr == 16000 and len(y) > 1600
            feats = proc(y, sampling_rate=16000, return_tensors="pt").input_features
            with torch.no_grad():
                enc = model.model.encoder(feats).last_hidden_state
                g = model.generate(feats, max_new_tokens=48, return_dict_in_generate=True)
            heard = [i for i in g.sequences[0].tolist() if i < tok.eos_token_id][:48] or [tok.eos_token_id]
            e = norm(e)
            cands = sents if e in sents else sents + [e]
            lp, m = token_logprobs(model, enc, prompt, [ids_of(tok, s) for s in cands] + [heard])
            mean = (lp * m).sum(1) / m.sum(1)
            j = cands.index(e)
            z = mean[:-1] - mean[:-1].max()
            te = lp[j][m[j]]
            r.update(s_lp=mean[j], s_gap=mean[j] - mean[-1], s_min=te.min(), s_low=(te < np.log(0.05)).mean(),
                     s_post=np.exp(z[j]) / np.exp(z).sum())
        except Exception:
            bad += 1
        rows.append(r)
        if (k + 1) % 100 == 0:
            print(f"{k + 1}/{len(c)} {time.time() - t0:.0f}s bad {bad}", flush=True)
    pd.DataFrame(rows).to_parquet(out, index=False)
    print(f"done {len(rows)} clips, failed {bad}, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
