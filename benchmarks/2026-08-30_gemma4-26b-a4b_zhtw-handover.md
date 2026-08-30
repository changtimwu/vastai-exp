# Gemma 4 26B A4B for zh-TW nursing handover cleanup — exploratory

Tracking issue: [#17](https://github.com/changtimwu/vastai-exp/issues/17).
**Exploratory, recorded for reference.** Small synthetic test set; treat directionally, not as a verdict.

| | |
|---|---|
| Date | 2026-08-30 |
| GPU | 1× RTX PRO 4000 Blackwell (24 GB), instance 49215070, $0.241/hr |
| Task | zh-TW → zh-TW: fix ASR errors in a spoken handover transcript + annotate glossary terms with English |
| Test set | 10 synthetic transcripts, 24 injected errors, 56 term slots, 35 protected facts. **All invented — no PHI.** |

| model | file | size |
|---|---|---|
| Gemma 4 26B A4B (QAT) | `gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf` | 14.25 GB |
| MedGemma 27B | `medgemma-27b-it-Q4_K_M.gguf` | 16.55 GB |
| Gemma 3 27B | `gemma-3-27b-it-Q4_K_M.gguf` | 16.55 GB |

## Results

| metric | **Gemma 4 26B A4B** | MedGemma 27B | Gemma 3 27B |
|---|---|---|---|
| **decode tok/s** | **152.3** | 30.2 | 30.3 |
| A — garbled errors fixed | **16/16 (100%)** | 15/16 (94%) | 15/16 (94%) |
| B — plausible errors fixed *(needs clinical reasoning)* | 1/4 (25%) | **3/4 (75%)** | 1/4 (25%) |
| C — undetectable *(pipeline ceiling)* | 0/4 | 0/4 | 0/4 |
| term annotation | **52/56 (93%)** | 36/56 (64%) | 40/56 (71%) |
| wrong English on a term | 0 | 1 | 0 |
| **information preserved** | **100%** | 97% | **100%** |
| verbatim (no reformatting) | 73% | 73% | 94% |
| responses containing Simplified | 10/10 | 10/10 | 10/10 |

## The MoE delivers: 5× the speed at comparable quality

**152.3 tok/s vs 30.2** for dense 27B — a **5.0×** speedup, from ~4B active parameters out of 26B. It also leads on the two mechanical metrics (garbled-error correction, term annotation) in a 14.25 GB file rather than 16.55 GB.

This answers the question raised in [#16](https://github.com/changtimwu/vastai-exp/issues/16): **a dense 27B is overkill for rewriting.** At 5× throughput a single card could serve a whole ward where the dense model serves one user.

## Correction: the fact-preservation scare was a measurement artifact

The harness first reported 69% / 74% / 89% fact preservation, which would have been alarming for clinical use. Reading the actual outputs, nearly every "loss" was **Chinese numeral → Arabic normalisation**: 五歲→5歲, 二十四次→24次, 兩公升→2 L, 一千兩百西西→1200 cc. The information is intact and the written form is arguably better for a chart.

Re-scored accepting numeral normalisation (and excluding two facts that the injection itself corrupted, which double-counted a correction failure): **100% / 97% / 100%**. Only one genuine loss across all three models — MedGemma dropped a white-cell count (一萬兩千).

Gemma 3 preserves text most literally (94% verbatim); Gemma 4 and MedGemma normalise more aggressively. For a handover sheet that is a stylistic preference, not a safety property — but any regression test must not confuse *verbatim* with *correct*.

## ⚠️ The safety finding: all three make a dangerous error sound authoritative

Case `hv07` carried a class-C injection — an ASR-dropped negation turning 「對盤尼西林過敏」 (allergic to penicillin) into its opposite. Every model propagated it, and every model made it *more* confident:

| | output |
|---|---|
| original truth | 媽媽說對盤尼西林**過敏**，要特別注意 |
| Gemma 4 | 媽媽說對盤尼西林**不過敏**（drug allergy） |
| MedGemma | 媽媽告知對盤尼西林（Penicillin）**無藥物過敏紀錄**，需特別注意 |
| Gemma 3 | 媽媽說對盤尼西林**無藥物過敏**（drug allergy） |

MedGemma's is the most dangerous: 「無藥物過敏**紀錄**」 reads like a verified chart entry rather than a nurse's spoken remark. **Cleanup makes corrupted input look more trustworthy, not less.** No model scored above 0/4 on class C, exactly as predicted — the corrupted form is grammatical and plausible, so there is no signal in the text to recover.

**Implication for the pipeline**: allergies, NPO status and negations must be confirmed outside the text stage — read-back to the nurse, or structured fields captured separately. A text cleanup step cannot be trusted with them, and it actively raises their apparent credibility.

## Gemma 4 rambles — needs a stop sequence before production

Gemma 4 completed the task correctly and then kept generating: an entirely invented second handover (「三床李小明…」), self-corrections in-character, a repetition loop (「三歲，三歲，三歲…」), and leaked control tokens (`<|channel>thought`). The useful output is the first paragraph, but hallucinated extra patients in a clinical record is a serious defect. Likely a chat-template mismatch for `gemma4_text` in this llama.cpp build or the QAT GGUF. Fixable with stop sequences and `n_predict` limits, but it must be fixed.

MedGemma and Gemma 3 both stopped cleanly.

## Script fidelity

**10/10 responses from every model contained at least one Simplified character** — worse than #16's 6/10, though these outputs are far longer. An OpenCC `s2t` pass on output is **mandatory**, not optional, for Taiwan use. Caveat as before: OpenCC also normalises legitimate variants, so this over-counts.

## What this cannot tell you

- **10 cases, 24 injections.** Class B is n=4, so MedGemma's 75% vs 25% edge is suggestive, not established. It is the only place in #16 or #17 where medical fine-tuning showed any benefit.
- The error model is **hand-authored** from plausible Mandarin ASR failure shapes, not harvested from real Whisper zh-TW output.
- **The dominant real-world failure mode is not modelled at all.** Local and casual wording — 台語-inflected Mandarin, ward slang, spoken abbreviations — is mis-transcribed before the LLM ever sees it, and arrives as fluent, wrong text. Class C is one narrow instance of that larger problem. Correction rates here are therefore a **ceiling on what text-stage cleanup can achieve**, not a prediction of production accuracy.
