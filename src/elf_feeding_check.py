"""Sanity check: how should template sentences be fed to ELF?

For each feeding option we take CLEAN template sentences, run
    x = encode(ids);  z = t * x + (1 - t) * 2.0 * noise;  x_hat = denoise(z, t);  ids_hat = decode(x_hat)
at t = 0.95 and t = 1.0 (at t = 1.0, z = x exactly), and report how often all 5 word
tokens come back unchanged. We score only the 5 word positions of each sentence (not </s>).

Options
  pack   : template sentences (each 5 words + </s>) packed end to end into 1024-token sequences
  splice : one template sentence written into the middle of a real OpenWebText chunk
  alone  : the 6-token sentence by itself (model built with max_length = 6)
  alone_padded : the sentence + </s>, padded to 1024 with pad tokens (id 0). This matches
           how ELF saw short OpenWebText documents in training: the encoder attends only to
           real tokens, the denoiser sees all 1024 positions.

Run from the repo root with the ELF environment (optionally list options to run):
    .venv-elf/bin/python src/elf_feeding_check.py [pack splice alone alone_padded]
Writes results/elf_feeding_check.json.
"""
import json
import os
import random
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from elf_utils import ROOT, ELFRunner  # noqa: E402

SEED = 0
SEQ_LEN = 1024
N_SENT = 300          # template sentences per option (pack and alone)
N_SPLICE = 60         # OpenWebText chunks for splice (one sentence each)
N_DRAWS = 3           # noise draws at t = 0.95 (t = 1.0 has no noise)
T_VALUES = [0.95, 1.0]
SPLICE_AT = 500       # token position where the sentence is written in the OWT chunk
TEMPLATES = os.path.join(ROOT, "data", "templates", "templates_k4.jsonl")
OUT = os.path.join(ROOT, "results", "elf_feeding_check.json")


def load_sentences(n):
    rows = [json.loads(line) for line in open(TEMPLATES)]
    random.Random(SEED).shuffle(rows)
    return [r["sentence"] for r in rows[:n]]


def owt_chunks(n):
    """n full-length (1024-token) rows of ELF's own T5-tokenized OpenWebText training data.

    Uses one 500 MB shard. Each row is one document ending in </s>.
    """
    from datasets import Dataset
    from huggingface_hub import hf_hub_download
    path = hf_hub_download("embedded-language-flows/openwebtext-t5",
                           "data-00000-of-00075.arrow", repo_type="dataset")
    ds = Dataset.from_file(path)
    chunks = []
    for row in ds:
        if len(row["input_ids"]) == SEQ_LEN:
            chunks.append(row["input_ids"])
        if len(chunks) == n:
            break
    return chunks


def build_pack(runner, sentences):
    """Pack sentences end to end. Returns ids (B, 1024) and a list of (row, start) per sentence."""
    seqs, spans, cur, row = [], [], [], 0
    for s in sentences:
        ids = runner.sentence_ids(s)
        if len(cur) + len(ids) > SEQ_LEN:
            # fill the tail with the start of this sentence (not scored), then start a new row
            cur += ids[: SEQ_LEN - len(cur)]
            seqs.append(cur); cur = []; row += 1
        spans.append((row, len(cur)))
        cur += ids
    if cur:
        filler = runner.sentence_ids(sentences[0])
        while len(cur) < SEQ_LEN:
            cur += filler[: SEQ_LEN - len(cur)]
        seqs.append(cur)
    return torch.tensor(seqs), spans


def build_splice(runner, sentences, chunks):
    seqs, spans = [], []
    for i, (s, chunk) in enumerate(zip(sentences, chunks)):
        ids = runner.sentence_ids(s)
        seq = list(chunk)
        seq[SPLICE_AT: SPLICE_AT + len(ids)] = ids
        seqs.append(seq); spans.append((i, SPLICE_AT))
    return torch.tensor(seqs), spans


def build_alone_padded(runner, sentences):
    """Sentence + </s> + pad (id 0) up to 1024. Returns ids, spans, valid mask."""
    pad = runner.tokenizer.pad_token_id
    seqs, valid = [], []
    for s in sentences:
        ids = runner.sentence_ids(s)
        seqs.append(ids + [pad] * (SEQ_LEN - len(ids)))
        valid.append([1] * len(ids) + [0] * (SEQ_LEN - len(ids)))
    return torch.tensor(seqs), [(i, 0) for i in range(len(seqs))], torch.tensor(valid)


def build_alone(runner, sentences):
    seqs = [runner.sentence_ids(s) for s in sentences]
    return torch.tensor(seqs), [(i, 0) for i in range(len(seqs))]


def score(ids, pred, spans):
    """Per sentence: are all 5 word tokens unchanged? Also per-token accuracy."""
    whole, tokens = [], []
    for row, start in spans:
        true = ids[row, start: start + 5]
        got = pred[row, start: start + 5].cpu()
        same = (true == got)
        whole.append(bool(same.all())); tokens.extend(same.tolist())
    return sum(whole) / len(whole), sum(tokens) / len(tokens)


def run_option(runner, name, ids, spans, batch, valid=None):
    gen = torch.Generator().manual_seed(SEED)
    out = {"n_sentences": len(spans)}
    # baseline: decode the clean vectors directly, no denoiser
    preds = []
    for b in range(0, len(ids), batch):
        preds.append(runner.decode(runner.encode(ids[b: b + batch], None if valid is None else valid[b: b + batch])).cpu())
    out["decode_clean_x"] = score(ids, torch.cat(preds), spans)
    for t in T_VALUES:
        draws = 1 if t == 1.0 else N_DRAWS
        sent_acc, tok_acc = [], []
        for _ in range(draws):
            preds = []
            for b in range(0, len(ids), batch):
                x = runner.encode(ids[b: b + batch], None if valid is None else valid[b: b + batch])
                z = x if t == 1.0 else runner.add_noise(x, t, gen)
                preds.append(runner.decode(runner.denoise(z, t)).cpu())
            s, k = score(ids, torch.cat(preds), spans)
            sent_acc.append(s); tok_acc.append(k)
        out[f"t={t}"] = (sum(sent_acc) / draws, sum(tok_acc) / draws)
    print(f"{name:7s}", {k: (tuple(round(x, 3) for x in v) if isinstance(v, tuple) else v)
                         for k, v in out.items()}, flush=True)
    return out


def main():
    torch.manual_seed(SEED)
    runner = ELFRunner()
    print("device:", runner.device, flush=True)
    sentences = load_sentences(N_SENT)
    assert all(len(runner.sentence_ids(s)) == 6 for s in sentences), "expected 5 words + </s>"

    options = sys.argv[1:] or ["pack", "splice", "alone", "alone_padded"]
    results = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for opt in options:
        if opt == "pack":
            ids, spans = build_pack(runner, sentences)
            results[opt] = run_option(runner, opt, ids, spans, batch=2)
        elif opt == "splice":
            ids, spans = build_splice(runner, sentences[:N_SPLICE], owt_chunks(N_SPLICE))
            results[opt] = run_option(runner, opt, ids, spans, batch=2)
        elif opt == "alone":
            ids, spans = build_alone(runner, sentences)
            results[opt] = run_option(runner, opt, ids, spans, batch=300)
        elif opt == "alone_padded":
            ids, spans, valid = build_alone_padded(runner, sentences[:N_SPLICE])
            results[opt] = run_option(runner, opt, ids, spans, batch=2, valid=valid)

    results["_note"] = ("values are (fraction of sentences with all 5 words unchanged, "
                        "fraction of word tokens unchanged); t=0.95 averaged over "
                        f"{N_DRAWS} noise draws")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(results, open(OUT, "w"), indent=2)
    print("saved", OUT)


if __name__ == "__main__":
    main()
