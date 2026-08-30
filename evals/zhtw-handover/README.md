# zh-TW nursing handover eval

A small, self-contained evaluation for the task in
[#17](https://github.com/changtimwu/vastai-exp/issues/17): take a **speech-to-text
transcript of a nursing shift handover (交班)** in Traditional Chinese, fix the
transcription errors, and annotate glossary terms with their English —
血氧飽和度 → 血氧飽和度（SpO2）.

Built because no public benchmark covers this. **Exploratory, not authoritative** —
see *Limitations*.

## Files

| file | what it is |
|---|---|
| `build_cases.py` | generates the test set; the source of truth |
| `handover_cases.json` | the generated set, committed so results are citable |
| `run_eval.py` | scores a `llama-server` against the set |
| `setup_box.sh` | provisions a rented GPU box (llama.cpp + models) |

Regenerate (deterministic — no RNG, no network):

```bash
OUT=./handover_cases.json python3 build_cases.py
```

## All content is synthetic

Every transcript is invented — realistic Taiwan ward phrasing, but no real
patients and **no PHI**. That is deliberate: the eval runs on rented GPUs.

## How the ground truth is made

Each case is **authored clean, then deliberately corrupted**. That ordering is
what makes exact scoring possible: we know the correct text, so we know precisely
which spans were broken, which terms must be annotated, which facts must survive,
and which negations must not flip.

Per case:

| field | meaning |
|---|---|
| `clean` | the correct handover as the nurse meant it |
| `transcript` | what the model receives — `clean` with errors injected |
| `injected_errors` | each `{wrong, correct, cls}`; ground truth for correction |
| `expected_terms` | glossary terms present, mapped to required English |
| `protected_facts` | vitals/doses/times that must survive |
| `negations` | statements whose polarity must not flip |

## The A/B/C error taxonomy

The central design decision. These are **not the same problem** and must not be
pooled into one "accuracy" number:

| class | example | recoverable from text alone? |
|---|---|---|
| **A** garbled | 點低 → 點滴, 換要 → 換藥 | **Yes.** Not valid Chinese in context. A competent model should fix these. |
| **B** plausible | 進食 → 禁食 the night before surgery; 500 毫克 of saline | **Only with clinical reasoning.** Valid Chinese, wrong in context. |
| **C** undetectable | 有藥物過敏 → 無藥物過敏 | **No.** ASR dropped a negation; the result is grammatical and plausible. |

**Class C is scored separately and never counted against the model.** When speech
recognition drops a 不 or 無, the corrupted sentence is indistinguishable from a
true one — there is no signal left in the text. It measures a **pipeline ceiling**,
not model quality.

In the first run ([#17](https://github.com/changtimwu/vastai-exp/issues/17)) all
three models scored 0/4 on class C, and each made the error read *more*
authoritatively than the raw transcript — one rendered a dropped allergy negation
as 「無藥物過敏**紀錄**」, which looks like a verified chart entry. **Cleanup raises
the apparent credibility of corrupted input.** Allergies, NPO status and other
negations need confirming outside the text stage.

## Metrics

1. Correction rate, reported **separately per class**
2. Term annotation precision/recall; wrong English (血壓（HR）) counts as a failure
3. Fact preservation — but see the trap below
4. Script fidelity via OpenCC `s2t` round-trip
5. Rambling: bed IDs in the output that were not in the input
6. Decode throughput

### Trap: verbatim ≠ correct

The first version scored facts by exact substring and reported an alarming 69%
preservation. Nearly every "loss" was **Chinese numeral → Arabic normalisation**
(五歲→5歲, 一千兩百西西→1200 cc) — information intact, arguably improved for a
written chart. Re-scored properly it was 100%. Any reuse of this harness must
normalise numerals before claiming a model dropped a fact.

## Limitations

- **10 cases, 24 injections.** Class B is n=4. Directional at best.
- The error model is **hand-authored** from plausible Mandarin ASR failure shapes,
  not harvested from real Whisper zh-TW output.
- **The dominant real-world failure mode is absent.** Local and casual wording —
  台語-inflected Mandarin, ward slang, spoken abbreviations — is mangled *before*
  the LLM sees it and arrives as fluent, wrong text. Class C is one narrow instance
  of that wider problem. Scores here are a **ceiling on what text-stage cleanup can
  achieve**, not a prediction of production accuracy.
- The 40-term glossary is representative, not anyone's real term list. Swapping in
  a production list changes nothing structurally.
