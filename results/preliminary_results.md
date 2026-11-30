# Preliminary Results: When Do Diffusion Language Models Make Up Their Minds?

**Team D32 (DSC 180, UCSD):** Vedant Vardhaan, Shiv Mehta, Vishudh Shah
**Mentor:** Prof. Yusu Wang (with Qingsong Wang)
**Date:** November 29, 2026

## Status

| Notebook | Owner | Status |
| --- | --- | --- |
| 01_toy_decision_time | Vedant | Done |
| 02_template_sentences | Shiv | Done |
| 03_elf_noise_recover (Colab) | Vishudh | Done on a T4; 1000-sample eval sanity check still to run |

## 01: Toy decision time

**Question:** When does a perfect denoiser decide which word a single token is, and how does that depend on vocabulary size V?

**Setup**
- Single one-hot token with FLM noise: x_t = (1 - t) * noise + t * onehot (t = 0 is noise, t = 1 is clean).
- Exact softmax denoiser p(k | x_t) proportional to exp(t * x_t[k] / (1 - t)^2), so there is no training error.
- 5000 noise samples per t, t from 0.01 to 0.99, seed 0. Prediction: t = c / (1 + c) with c = sqrt(2 ln V).

**Results**

| V | Measured (90% top-1) | Measured (prob > 0.5) | Predicted c / (1 + c) |
| --- | --- | --- | --- |
| 4 | 0.71 | 0.56 | 0.62 |
| 27 | 0.78 | 0.70 | 0.72 |
| 256 | 0.81 | 0.76 | 0.77 |
| 2000 | 0.83 | 0.79 | 0.80 |

Figures: [recovery curves](../figures/toy_recovery_curves.png), [measured vs predicted decision time](../figures/toy_decision_time_vs_V.png)

**Key observations**
- Decisions happen in a narrow window late in the process. Before it, recovery stays near chance (1/V).
- Bigger vocabularies decide later and more sharply, which matches FLM Fig. 9.
- The formula captures the trend and closely tracks the prob > 0.5 decision point for large V (0.80 vs 0.79 at V = 2000). It is always earlier than the stricter 90% point, with the gap shrinking from 0.09 to 0.03 as V grows.

**Next step:** Move from one token to template sentences and measure pattern, category and word decision times separately.

## 02: Template sentences

**Question:** Can we generate labeled sentences (pattern, category, exact word per position)?

**Setup**
- 3 patterns, all 5 words long so length does not reveal the pattern: animal_eats ("the dog bit the bone"), person_visits ("the girl visited the park"), animal_rests ("the small cat lay quietly").
- 9 categories x 16 words, with no word in two categories.
- 3000 sentences per slot size (2, 4, 8, 16 words per slot), saved to `data/templates/templates_k{k}.jsonl`.

**Results**

| Slot size | Vocab | Possible sentences | Unique in 3000 |
| --- | --- | --- | --- |
| 2 | 18 | 32 | 32 |
| 4 | 36 | 384 | 374 |
| 8 | 72 | 5120 | 1757 |
| 16 | 144 | 73728 | 2758 |

**Key observations**
- The generator and labels work. Small slot sizes repeat heavily, which is fine for measurement but not for training.
- First word lists: 40 of 144 words split into more than one token. Rechecking on full sentences confirmed the T5 count was real, not caused by the leading space. T5 (ELF) split all 40 (mostly verbs ending in -s, plus pig, lion, tiger, wolf, fox, king, nut and four adverbs). BERT (FLM) split 8.
- Fix: we replaced the split words instead of measuring recovery at the word level, since multi-token words would make sentence length in tokens depend on the pattern again. All verbs are now past tense, because most -s forms split in T5. After the fix, all 73728 possible sentences are exactly 5 tokens in both T5 and BERT, so one word is one token.

**Next step:** Use these sentences in Notebook 03 to run noise and recover on ELF.

## 03: ELF noise and recover

**Question:** When does a pretrained ELF model recover each word of a template sentence as the noise level t goes from noise (t = 0) to clean (t = 1)?

**Setup**
- ELF-B (105M, PyTorch port, checkpoint `ELF-B-owt-torch`) on a Colab T4. Clean vector x = T5 encoder output / 0.2 (contextual, so every position carries information about the whole sequence), noise z = t * x + (1 - t) * 2.0 * noise, one denoiser call (self-conditioning input zeros, scale 3), then decode the denoised estimate and take the top token per position.
- Feeding: template sentences (5 words + `</s>`) packed end to end into 1024-token rows. In a check on clean sentences, packing and splicing into real web text both recover about 96% of sentences unchanged at t = 0.95; a sentence on its own recovers 9% (12% at t = 1.0), and padded to 1024 recovers 44%.
- 339 sentences from `templates_k4.jsonl` (113 per pattern), 20 noise draws per t, t from 0.05 to 0.95 (the denoiser was trained with t from a logit-normal distribution, median 0.18 and 99% below 0.59, so t = 1.0 is never seen). Exact-word scoring, case-insensitive, on the 5 word positions only. A word is decided at the first t with recovery of at least 90%.

**Results**

First t with 90% recovery, with per-coordinate SNR in brackets (SNR = t^2 P / ((1 - t)^2 * 2.0^2), measured P = E[x_i^2] = 0.62):

| Position | animal_rests | animal_eats | person_visits |
| --- | --- | --- | --- |
| 1 (the) | 0.35 (0.045) | 0.30 (0.029) | 0.35 (0.045) |
| 2 | adjective 0.50 (0.16) | animal 0.70 (0.85) | person 0.55 (0.23) |
| 3 | animal 0.65 (0.54) | verb 0.55 (0.23) | verb 0.50 (0.16) |
| 4 | rest verb 0.65 (0.54) | the 0.35 (0.045) | the 0.35 (0.045) |
| 5 | adverb 0.85 (5.0) | food 0.60 (0.35) | place 0.60 (0.35) |

Figures: [recovery by position](../figures/elf_recovery_by_position.png) ([vs SNR](../figures/elf_recovery_by_position_snr.png)), [three example sentences](../figures/elf_recovery_examples.png) ([vs SNR](../figures/elf_recovery_examples_snr.png)). Table: `results/elf_decision_times.csv`.

**Key observations**
- The function word "the" is recovered first in every pattern (t about 0.30 to 0.35). In the two "the X Y the Z" patterns the verb is decided before both nouns, and the subject is often last (the animal in animal_eats at 0.70).
- Single draws show a coarse to fine hint: at t = 0.4 the model often has the right category but the wrong word (horse for dog), and at lower t the wrong category.
- The adverb stays near 80% recovery from t = 0.55 to 0.75 and only crosses 90% at 0.85, which suggests one of the four adverbs is often confused with another. Decisions at 0.70 and 0.85 lie where the denoiser barely trained (99.9% of training t is below 0.73), so those two numbers are the least reliable.
- This measures only the exact-word level, and ELF chooses among all 32k T5 tokens, not the 4 options per slot, so the times reflect its prior over English. Pattern and category levels are not scored yet.
- The feeding check on the T4 matched the local run to every digit, and the single-draw tables were identical, so results do not depend on the machine.

**Next step:** Run the 1000-sample eval sanity check (expected Gen. PPL about 24.1, entropy about 5.15), score the category and pattern levels, and find which adverb causes the plateau.

## Summary for the proposal

- In an exact toy model, a token is decided in a narrow, late window that moves later as the vocabulary grows, and a simple formula, t = c / (1 + c) with c = sqrt(2 ln V), predicts this shift.
- In pretrained ELF, words of a template sentence are not decided all at once: "the" is decided first (t about 0.3), verbs next, and content nouns and modifiers last (t about 0.55 to 0.85).
- Next we score the pattern and category levels to test whether sentences are decided level by level, and compare ELF with FLM and the toy model by SNR, not t, since the models use different noise and data scales.
