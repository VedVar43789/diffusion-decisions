# Preliminary Results: When Do Diffusion Language Models Make Up Their Minds?

**Team D32 (DSC 180, UCSD):** Vedant Vardhaan, Shiv Mehta, Vishudh Shah
**Mentor:** Prof. Yusu Wang (with Qingsong Wang)
**Date:** November 29, 2026

## Status

| Notebook | Owner | Status |
| --- | --- | --- |
| 01_toy_decision_time | Vedant | Done |
| 02_template_sentences | Shiv | Done |
| 03_elf_noise_recover | Vishudh | Not started |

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

**Question:** _To fill in (Vishudh)._

**Setup**
- _To fill in._

**Results**
_To fill in._

**Key observations**
- _To fill in._

**Next step:** _To fill in._

## Summary for the proposal

- In an exact toy model, a token is decided in a narrow, late window, and that window moves later as the vocabulary grows.
- A simple formula, t = c / (1 + c) with c = sqrt(2 ln V), predicts this shift and is closest for large vocabularies.
- Next we test whether real sentences are decided level by level (pattern, then category, then exact word), and whether one-hot (FLM) and meaning-vector (ELF) models differ in that order.
