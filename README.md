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

### ELF environment (separate)

We use the PyTorch port of ELF (`pytorch_elf` branch) with the converted checkpoint `embedded-language-flows/ELF-B-owt-torch`. Its pinned versions (Python 3.10, numpy < 2, transformers < 4.45) clash with the main environment, so it gets its own:

```bash
git clone --branch pytorch_elf --single-branch https://github.com/lillian039/ELF external/ELF
uv venv --python 3.10 .venv-elf
VIRTUAL_ENV=.venv-elf uv pip install -r external/ELF/requirements.txt ipykernel nbconvert pandas matplotlib
```

On Colab, skip the venv and run `pip install -r external/ELF/requirements.txt` in the runtime.

Sanity check (unconditional generation, expect Gen. PPL about 24.1 and entropy about 5.15). Run from `external/ELF/`:

```bash
bash scripts/launch.sh eval src/configs/training_configs/train_owt_ELF-B.yml \
    --checkpoint_path embedded-language-flows/ELF-B-owt-torch \
    --config_override use_wandb=false \
    --config_override global_batch_size=32 \
    --config_override eval_ppl_batch_size=8 \
    --config_override use_bf16=true \
    --config_override sampling_configs_path=$(pwd)/../../configs/elf_uncond_32step.yml
```

Use `use_bf16=false` on a T4 (no native bf16) and `global_batch_size=16` if memory runs out. `configs/elf_uncond_32step.yml` keeps only the 32-step sampler that the expected numbers refer to; the repo default also runs a 64-step sampler, which roughly triples the time.

On Python 3.13 (current Colab), `transformers<4.45` cannot be installed (its `tokenizers` 0.19 has no wheel and needs Rust to build). Use `transformers>=4.45,<5` with `huggingface-hub<1.0`; we checked that ELF gives the same predicted tokens and decoded text as the pinned versions.

## Reproducing figures

| Figure | How to reproduce |
| --- | --- |
| `figures/toy_recovery_curves.png`, `figures/toy_decision_time_vs_V.png` | Run `notebooks/preliminary/01_toy_decision_time.ipynb` top to bottom (seed 0), from inside `notebooks/preliminary/` |
| `data/templates/templates_k{2,4,8,16}.jsonl` and the tokenizer check | Run `notebooks/preliminary/02_template_sentences.ipynb` top to bottom (seed 0), from inside `notebooks/preliminary/`. Needs internet the first time to download the T5 and BERT tokenizers |
| `results/elf_feeding_check.json` (how to feed sentences to ELF) | From the repo root: `.venv-elf/bin/python src/elf_feeding_check.py` (downloads one 500 MB ELF training shard for the splice option) |
| ELF sanity check, `figures/elf_recovery_examples.png`, `figures/elf_recovery_by_position.png` (and their `_snr` versions), `results/elf_decision_times.csv` | Open `notebooks/preliminary/03_elf_noise_recover_colab.ipynb` in Colab with a T4 GPU and run all cells |

## Notes

- Random seeds are fixed in every notebook and script.
- Checkpoints, `data/raw/` and large results are never committed.
