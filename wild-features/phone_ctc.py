"""Score deletion answers phoneme by phoneme against the expected word (phoneme CTC).

facebook/wav2vec2-lv-60-espeak-cv-ft (Apache-2.0, fine-tuned on Common Voice, CC0); word -> phonemes from CMUdict
(BSD-style licence). For each clip on its own, with log p = CTC log-probability of a phoneme sequence:
  c_post   posterior of the expected word among the task's words (its word list in the train metadata)
  c_gap    log p(expected) minus the best free path, per phoneme
  c_first / c_last / c_min   log-prob of the first / last / worst phoneme at its best frame in the Viterbi alignment
  c_per    phoneme edit distance between the free reading and the expected word, divided by the word's length
The score of a clip depends only on that clip and its expected word (no test statistics, no other clips).
Words and readings are not written anywhere; the output keeps filename + the numbers.
  [SHARD=k/n THREADS=t] python wild-features/phone_ctc.py <audio_dir> <clip_metadata.csv> <train_clip_metadata.csv> <out.parquet> [limit]
"""
import json
import os
import re
import sys
import time
import urllib.request

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from huggingface_hub import hf_hub_download
from transformers import Wav2Vec2ForCTC

TASK = "deletion"
NAME = "facebook/wav2vec2-lv-60-espeak-cv-ft"
CMU = "https://raw.githubusercontent.com/cmusphinx/cmudict/master/cmudict.dict"
COLS = ["c_post", "c_gap", "c_first", "c_last", "c_min", "c_per"]
# ARPAbet phone -> the model's espeak tokens that count as that phone
PH = {"AA": "ɑː ɑ a aː ɒ ɔ", "AE": "æ a æː", "AH": "ʌ ə ɐ", "AO": "ɔː ɔ ɑː ɒ", "AW": "aʊ au", "AY": "aɪ ai",
      "B": "b", "CH": "tʃ", "D": "d ɾ", "DH": "ð", "EH": "ɛ e", "ER": "ɜː ɚ ɜ", "EY": "eɪ eː e", "F": "f", "G": "ɡ",
      "HH": "h", "IH": "ɪ ᵻ i", "IY": "iː i", "JH": "dʒ", "K": "k kh kʰ", "L": "l ɫ əl", "M": "m", "N": "n", "NG": "ŋ",
      "OW": "oʊ oː əʊ o", "OY": "ɔɪ oɪ", "P": "p ph pʰ", "R": "ɹ r", "S": "s", "SH": "ʃ", "T": "t ɾ th tʰ", "TH": "θ",
      "UH": "ʊ", "UW": "uː u", "V": "v", "W": "w", "Y": "j", "Z": "z", "ZH": "ʒ",
      # vowel + r written as one token by espeak
      "AA+R": "ɑːɹ", "AO+R": "ɔːɹ oːɹ", "EH+R": "ɛɹ", "IH+R": "ɪɹ", "UH+R": "ʊɹ"}
PHONES = list(PH)


def lexicon():
    lex = {}
    for ln in urllib.request.urlopen(CMU, timeout=60).read().decode().splitlines():
        p = ln.split("#")[0].split()
        if p:
            lex.setdefault(re.sub(r"\(\d+\)$", "", p[0]), []).append([re.sub(r"\d", "", x) for x in p[1:]])
    return lex


def prons(lex, w):
    """All CMUdict pronunciations, each also with vowel + r merged into one phone (espeak's way)."""
    out = []
    for p in lex[w]:
        q, i = [], 0
        while i < len(p):
            two = "+".join(p[i:i + 2])
            q.append(two if two in PH else p[i])
            i += 2 if two in PH else 1
        for s in (p, q):
            if s not in out:
                out.append(s)
    return [[PHONES.index(x) for x in s] for s in out]


def ctc_logp(lp, blank, seqs):
    """CTC log-probability of each phone sequence. lp: frames x phones, blank: frames."""
    n, L = len(seqs), max(map(len, seqs))
    S = 2 * L + 1
    em = np.full((n, S), -1, int)  # -1 = blank, -2 = past the end
    for i, s in enumerate(seqs):
        em[i, 1:2 * len(s):2] = s
        em[i, 2 * len(s) + 1:] = -2
    skip = np.zeros((n, S), bool)
    skip[:, 3::2] = em[:, 3::2] != em[:, 1:-2:2]
    ext = np.concatenate([lp, np.full((len(lp), 1), -np.inf), blank[:, None]], 1)  # index -1 = blank, -2 = -inf
    a = np.full((n, S), -np.inf)
    a[:, :2] = ext[0][em[:, :2]]
    for t in range(1, len(lp)):
        b = a.copy()
        b[:, 1:] = np.logaddexp(b[:, 1:], a[:, :-1])
        b[:, 2:] = np.where(skip[:, 2:], np.logaddexp(b[:, 2:], a[:, :-2]), b[:, 2:])
        a = b + ext[t][em]
    e = np.array([2 * len(s) for s in seqs])
    i = np.arange(n)
    return np.logaddexp(a[i, e], a[i, e - 1])


def align(lp, blank, s):
    """Best frame log-prob of each phone in the Viterbi alignment of s."""
    S, T = 2 * len(s) + 1, len(lp)
    em = np.stack([blank if j % 2 == 0 else lp[:, s[j // 2]] for j in range(S)], 1)
    v = np.full((T, S), -np.inf)
    bp = np.zeros((T, S), int)
    v[0, :2] = em[0, :2]
    for t in range(1, T):
        for j in range(S):
            c = [(v[t - 1, j], j)] + ([(v[t - 1, j - 1], j - 1)] if j else [])
            if j > 2 and j % 2 and s[j // 2] != s[j // 2 - 1]:
                c.append((v[t - 1, j - 2], j - 2))
            m = max(c)
            v[t, j], bp[t, j] = m[0] + em[t, j], m[1]
    j = S - 1 if v[-1, -1] >= v[-1, -2] else S - 2
    best = np.full(len(s), -np.inf)
    for t in range(T - 1, -1, -1):
        if j % 2:
            best[j // 2] = max(best[j // 2], em[t, j])
        j = bp[t, j]
    return best


def edit(a, b):
    d = np.arange(len(b) + 1)
    for i, x in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
    return int(d[-1])


def score(full, lex, vocab_words, e, M, blank_id):
    """full: frames x tokens log-probs of one clip."""
    lp = np.stack([np.logaddexp.reduce(full[:, m], 1) for m in M], 1)
    blank = full[:, blank_id]
    words = vocab_words if e in vocab_words else vocab_words + [e]
    seqs, own = [], []
    for i, w in enumerate(words):
        for s in prons(lex, w):
            seqs.append(s)
            own.append(i)
    raw, own = ctc_logp(lp, blank, seqs), np.array(own)
    ln = np.array([len(s) for s in seqs])
    j = words.index(e)
    # word score = its best pronunciation, per phoneme (as the Whisper score is per token)
    w = np.array([(raw / ln)[own == i].max() for i in range(len(words))])
    z = w - w.max()
    k = max(np.flatnonzero(own == j), key=lambda i: raw[i])
    free = np.maximum(lp.max(1), blank).sum()
    ph = align(lp, blank, seqs[k])
    both = np.concatenate([lp, blank[:, None]], 1).argmax(1)
    heard = [x for i, x in enumerate(both) if x < lp.shape[1] and (i == 0 or x != both[i - 1])]
    per = min(edit(heard, s) / len(s) for s, o in zip(seqs, own) if o == j)
    return dict(c_post=np.exp(z[j]) / np.exp(z).sum(), c_gap=(raw[k] - free) / ln[k],
                c_first=ph[0], c_last=ph[-1], c_min=ph.min(), c_per=per)


def main():
    adir, meta, train_meta, out = sys.argv[1:5]
    limit = int(sys.argv[5]) if len(sys.argv) > 5 else None
    torch.set_num_threads(int(os.environ.get("THREADS", "4")))
    v = json.load(open(hf_hub_download(NAME, "vocab.json"), encoding="utf-8"))
    M = [[v[x] for x in PH[p].split()] for p in PHONES]
    model = Wav2Vec2ForCTC.from_pretrained(NAME).eval()
    lex = lexicon()
    low = lambda s: s.astype(str).str.strip().str.lower()  # noqa: E731
    tr = pd.read_csv(train_meta)
    vocab = sorted(set(low(tr.loc[tr.task == TASK, "expected_text"])))
    c = pd.read_csv(meta)
    c = c[c.task == TASK]
    miss = (set(vocab) | set(low(c.expected_text))) - set(lex)
    assert not miss, f"{len(miss)} words not in CMUdict"
    if limit:
        c = c.sample(limit, random_state=0)
    k, n = map(int, os.environ.get("SHARD", "0/1").split("/"))
    c = c.iloc[k::n]
    rows, bad, t0 = [], 0, time.time()
    for i, (f, e) in enumerate(zip(c.filename, low(c.expected_text))):
        r = {"filename": f}
        try:
            y, sr = sf.read(os.path.join(adir, os.path.basename(f)), dtype="float32")
            if y.ndim > 1:
                y = y.mean(1)
            assert sr == 16000 and len(y) > 1600
            y = (y - y.mean()) / np.sqrt(y.var() + 1e-7)
            with torch.no_grad():
                full = torch.log_softmax(model(torch.from_numpy(y)[None]).logits[0].double(), -1).numpy()
            r.update(score(full, lex, vocab, e, M, v["<pad>"]))
        except Exception:
            bad += 1
        rows.append(r)
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(c)} {time.time() - t0:.0f}s bad {bad}", flush=True)
    pd.DataFrame(rows, columns=["filename"] + COLS).to_parquet(out, index=False)
    print(f"done {len(rows)} clips, failed {bad}, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
