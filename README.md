# When Do Diffusion Language Models Make Up Their Minds?

DSC 180 capstone, Team D32 (UCSD). Vedant Vardhaan, Shiv Mehta, Vishudh Shah. Mentor: Prof. Yusu Wang (with Qingsong Wang).

We measure when a continuous diffusion language model recovers each part of a sentence (pattern, word category, exact word), and test whether storing words as one-hot vectors (FLM) or as meaning vectors (ELF) changes that order.

## Repo layout

```
notebooks/
  preliminary/   01_toy_decision_time, 02_template_sentences, 03_elf_noise_recover
src/         toy.py, templates.py, noise_recover.py
data/templates/
figures/
```

## Setup

Main environment (PyTorch):

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

ELF uses JAX and lives in a separate environment so it does not clash with PyTorch. Setup steps will be added with `03_elf_noise_recover`.

## Reproducing figures

| Figure | How to reproduce |
| --- | --- |
| `figures/toy_recovery_curves.png`, `figures/toy_decision_time_vs_V.png` | Run `notebooks/preliminary/01_toy_decision_time.ipynb` top to bottom (seed 0), from inside `notebooks/preliminary/` |
| `data/templates/templates_k{2,4,8,16}.jsonl` and the tokenizer check | Run `notebooks/preliminary/02_template_sentences.ipynb` top to bottom (seed 0), from inside `notebooks/preliminary/`. Needs internet the first time to download the T5 and BERT tokenizers |

## Notes

- Random seeds are fixed in every notebook and script.
- Checkpoints, `data/raw/` and large results are never committed.
