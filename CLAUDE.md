# CLAUDE.md: Project context for Claude Code

## Project
DSC 180 capstone, Team D32 (UCSD). Team: Vedant Vardhaan, Shiv Mehta, Vishudh Shah. Mentor: Prof. Yusu Wang (with Qingsong Wang). TA: Ben TenWolde.

**Title:** When Do Diffusion Language Models Make Up Their Minds?

**One line:** measure when a continuous diffusion language model recovers each part of a sentence (pattern, word category, exact word), and test whether storing words as one-hot vectors or as meaning vectors changes that order.

## Background papers
- **FLM** (Lee et al., 2026, arXiv 2602.16813, code github.com/david3684/flm, PyTorch). Words are one-hot vectors. Noise: x_t = (1 - t) * noise + t * onehot, t=0 noise, t=1 clean. Denoiser predicts the clean token with softmax + cross-entropy; ideal denoiser = exact posterior. Found decisions happen in a narrow late window that narrows as vocab grows (decoding error rate, Fig. 9). Trained on LM1B and OpenWebText; also Sudoku.
- **ELF** (Hu et al., 2026, arXiv 2605.10938, code github.com/lillian039/ELF, JAX on TPU, PyTorch promised). Words are frozen T5-small embeddings (512 -> 128 dim bottleneck). Same linear noise, x-prediction, decodes to tokens only at t=1 with the same network in a "decode" mode. CFG built in. Checkpoints on Hugging Face (ELF-B 105M, M 342M, L 652M). Fig. 19 shows one example of coarse-to-fine refinement (qualitative only).
- **ELF vectors are contextual.** The clean vector x for each token is the T5 encoder output over the full sequence (x = h / 0.2), not a fixed per-word embedding. So pattern information is already present at every position, even in the clean target. The controlled pair may need three variants: one-hot, static (per-word) embeddings, and contextual embeddings.
- **Compare models by SNR, never by t.** All setups use z = t * x + (1 - t) * s * noise, but ELF uses noise scale s = 2.0 and x = T5 output / 0.2 (measured E[x_i^2] about 0.62 on packed templates, 0.75 on OpenWebText, not 1), while the toy model and FLM use one-hot x (E[x_i^2] = 1/V) with s = 1. Per-coordinate SNR(t) = t^2 E[x_i^2] / ((1 - t)^2 s^2); helper in `src/snr.py` (also per-token SNR, and FLM tau to t, since FLM conditions on and reports tau = P(argmax x_t is correct), not t). Say which SNR a plot uses.
- Gap: neither paper measures when each level is decided, explains it, or compares one-hot vs meaning space on decision timing.

## Method
**Noise-and-recover (main measurement):** take a known template sentence, add noise at level t, run the denoiser, check whether pattern, category and exact word are recovered. Decision time of a level = first t where recovery is reliable (for example 90%). Same idea as FLM decoding error rate. The model never needs to generate our sentences.

**Probe (second measurement):** small MLP per t on noisy states predicting final pattern / category / word.

**Three levels** for "the dog eats the bone": 1 pattern (animal + verb + object), 2 category (animal), 3 exact word (dog).

**Experiments**
1. Toy formula check: single one-hot token, exact softmax denoiser p(k | x_t) proportional to exp(t * x_t[k] / (1 - t)^2). Predicted decision time t = c / (1 + c), c = sqrt(2 ln V). First run: V=4,27,256,2000 gives predicted 0.62, 0.72, 0.77, 0.80 vs measured (90% top-1) 0.71, 0.78, 0.81, 0.83. Formula is a sanity check, not the main claim.
2. Controlled pair (main result): two small models, same architecture/size/settings, trained on template sentences; one one-hot, one meaning vectors. Differences then come only from representation.
3. Scale check: same measurement on real ELF and FLM.
4. Stretch: steering (CFG) only inside the decision window vs at every step.

## Data
- Template sentences we generate, 2 to 3 patterns, small fixed vocab of common English words, with labels per position. Vary vocab size by slot size.
- Toy symbol data for the formula check.
- OpenWebText, LM1B, text8 for real-text checks.
- Must match each model tokenizer (T5 for ELF; bert-base-uncased for FLM LM1B; GPT-2 for FLM OWT).

## Metrics
Decision time per level; share of sentences where pattern < category < word; predicted vs measured decision time; probe vs readout timing; steering: target hit rate and generative perplexity.

## Deadlines
- Q1 proposal with preliminary results: Fri Dec 4, 2026 (toy plot, template generator, ELF running on a few sentences).
- Q2: report and code checkpoint Sun Feb 15; website and poster checkpoint Sun Feb 22; finals Sun Mar 8; showcase Fri Mar 13, 2027.

## Ownership
- Vedant: theory, toy model, formula, controlled pair; leads report.
- Shiv: template generator, labels, probes; leads poster.
- Vishudh: ELF and FLM setup, noise-and-recover on real models, steering; leads code repo and website.

## Repo layout
```
README.md, requirements.txt, .gitignore
notebooks/
  preliminary/   01_toy_decision_time, 02_template_sentences, 03_elf_noise_recover (placeholder),
                 03_elf_noise_recover_colab (ELF run, Colab T4)
src/         toy.py, templates.py, noise_recover.py (stub), elf_utils.py, elf_feeding_check.py, snr.py
configs/     elf_uncond_32step.yml (sampling config for the ELF eval sanity check)
data/templates/   generated by notebook 02 (not committed)
figures/     toy_*.png, elf_recovery_*.png (each ELF figure also has an _snr version)
results/     preliminary_results.md (committed); csv/json outputs (not committed)
external/    ELF (pytorch_elf branch) and FLM clones (not committed)
```

## Conventions
- Reproducibility matters (course requirement): every figure must be reproducible from the README.
- Keep ELF in a separate environment (`.venv-elf`, Python 3.10, ELF pinned versions). We use the PyTorch port (`pytorch_elf` branch), not the JAX code. On Colab (Python 3.13) use transformers >= 4.45 < 5 with Colab numpy; checked to give the same outputs.
- In Colab, start from a fresh runtime (Runtime > Disconnect and delete runtime) after a push, or `/content` keeps a stale clone. Do not use File > Save a copy in GitHub on main.
- Never commit checkpoints, data/raw/ or large results.
- Fix random seeds. Keep plots in figures/.
- Writing style for drafts: no em dashes, no apostrophes.

## Open questions
- Confirm with Prof. Wang / Qingsong the switch from one model to the comparison plus controlled pair.
- FLM checkpoint availability.
- Resolved: GPU access (Colab T4 works for ELF-B); ELF runs through the PyTorch port with converted checkpoints, so the JAX code is not needed.
- Pending: the 1000-sample ELF eval sanity check (Gen. PPL about 24.1, entropy about 5.15) has not been run yet.
