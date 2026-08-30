# MedGemma in Traditional Chinese, and WhisperX vs whisper.cpp — RTX PRO 4000

Tracking issue: [#16](https://github.com/changtimwu/vastai-exp/issues/16). Companion to [#15](https://github.com/changtimwu/vastai-exp/issues/15).

| | |
|---|---|
| Date | 2026-08-30 |
| GPU | 1× RTX PRO 4000 (24467 MiB), **machine 45427 — the same physical card as #15** |
| vast.ai | instance 49206653, $0.247/hr, 120 GB disk |
| Stack | llama.cpp `c589f0e`, whisper.cpp `c4ac001`, WhisperX 3.8.6 / torch 2.8.0+cu128, all CUDA sm_120 |

---

# Job A — MedGemma's Traditional Chinese: no transfer, no harm

**Benchmark**: [`ikala/tmmluplus`](https://huggingface.co/datasets/ikala/tmmluplus) medical subjects — Traditional Chinese, from Taiwan professional licensing exams, multiple choice. 1125 questions, greedy, identical prompts.

**Control**: `gemma-3-27b-it-Q4_K_M.gguf` is **16.55 GB, byte-identical in size to `medgemma-27b-it-Q4_K_M.gguf`**. Same architecture, same quant. The only variable is the medical fine-tune.

| subject | MedGemma | Gemma-3 base | Δ |
|---|---|---|---|
| basic_medical_science | 73.5% | 69.5% | +4.0 |
| pharmacology | 63.5% | 60.0% | +3.5 |
| pharmacy | 40.5% | 43.5% | −3.0 |
| dentistry | 62.0% | 61.0% | +1.0 |
| traditional_chinese_medicine_clinical_medicine | 51.0% | 52.0% | −1.0 |
| clinical_psychology | 68.8% | 70.4% | −1.6 |
| **OVERALL (n=1125)** | **59.3%** | **58.7%** | **+0.6** |

Random baseline is 25%, so both models are doing real work. But **+0.6 pp is about 7 questions out of 1125 — noise.** Of the three outcomes anticipated in #16, this is the middle one: **the medical fine-tune is English-specific. It neither transferred to Traditional Chinese nor caused catastrophic forgetting.**

Subject deltas alternate sign (+4.0, +3.5, −3.0, +1.0, −1.0, −1.6), which is what noise looks like — not a consistent edge.

**The one real difference is format compliance.** Failures to emit a parseable A/B/C/D:

| | unparsed | rate |
|---|---|---|
| MedGemma | 7 / 1125 | **0.62%** |
| Gemma-3 base | 31 / 1125 | 2.76% |

A **4.4× gap** in instruction-following. That is a genuine, practical advantage of the tuned model — it just isn't medical knowledge.

## Script fidelity: both leak Simplified characters

Ten open-ended zh-TW medical questions per model, output round-tripped through OpenCC `s2t`; any character that changes was Simplified.

| | responses w/ Simplified | chars | rate |
|---|---|---|---|
| MedGemma | 6 / 10 | 11 / 3422 | 0.32% |
| Gemma-3 base | 6 / 10 | 12 / 3151 | 0.38% |

So the failure is **not** "answers in Simplified" — it is mostly-Traditional prose with occasional Simplified characters leaking in, at roughly 1 character in 300. For Taiwan clinical documentation that still needs an OpenCC pass on output, but it is a cosmetic defect, not a language failure. Identical in both models, so again unrelated to the medical tuning.

**Caveat**: OpenCC `s2t` also normalises some legitimate Traditional variants (裏/裡, 著/着), so these counts are an **upper bound** on true Simplified drift.

---

# Job B — WhisperX is 3.2× whisper.cpp alone, but a much worse co-tenant

Same **30.1 min clip built from 199 distinct LibriSpeech test-clean utterances** — deliberately varied, because #15's `jfk.wav`×16 has no natural silence structure and would flatter a VAD-chunking pipeline.

## Standalone

| pipeline | wall | ×RT | peak VRAM |
|---|---|---|---|
| whisper.cpp large-v3 (seq. 30 s windows, no VAD, batch 1) | 58.2 s | **31.0** | 4276 MiB |
| WhisperX large-v3, bs=16 (VAD + batched, warm) | 18.0 s | **100.1** | 9774 MiB |
| WhisperX bs=8 | 20.6 s | 87.7 | 7022 MiB |
| WhisperX bs=4 | 27.8 s | 65.0 | 5550 MiB |
| WhisperX bs=2 | 41.4 s | 43.6 | 5006 MiB |
| WhisperX + wav2vec2 alignment | 24.8 s | 72.9 | 1774 MiB |

**WhisperX at bs=16 is 3.23× whisper.cpp**, at 2.3× the VRAM. The reported ~150×RT on a 4070 Super is in the same league as our 100×RT here — the claim broadly holds.

**Measure warm, not cold.** The first WhisperX run read 56.8 ×RT because VAD model init happened inside the timed `transcribe()` call. Warm, the same call is 100.1 ×RT. A cold first run understates it by ~44%.

This is **not a decoder-kernel comparison** and shouldn't be read as one: whisper.cpp here runs sequentially at batch 1 with no VAD, while WhisperX skips silence and batches. It is a pipeline-throughput comparison, which is the question that matters when transcribing bulk audio.

Word-level timestamps are real and good — **4568 words** with per-word confidence (`'He'` 0.994, `'hoped'` 0.789, `'stew'` 0.914). whisper.cpp gives nothing comparable.

## Co-tenancy with MedGemma: only fits at batch_size=2

MedGemma resident costs 18722 MiB, leaving **5745 MiB**.

| batch_size | result | peak VRAM | headroom |
|---|---|---|---|
| 16 | ❌ OOM | 23083 | 1384 |
| 8 | ❌ OOM | 23083 | 1384 |
| 4 | ❌ OOM | 23627 | 840 |
| **2** | ✅ **OK, 44.4 ×RT** | 23723 | **744** |

Both then driven simultaneously at bs=2:

| | alone | together | retained |
|---|---|---|---|
| MedGemma decode | 30.48 tok/s | **14.19** | **46.6%** |
| WhisperX | 43.6 ×RT | **40.4** | 92.7% |

## The actionable finding: on a shared card, whisper.cpp wins

| co-tenant | LLM retained | ASR retained | ASR speed |
|---|---|---|---|
| **whisper.cpp** (#15) | **76.2%** | 53.9% | 12.4 ×RT |
| **WhisperX** bs=2 | 46.6% | 92.7% | 40.4 ×RT |

WhisperX's advantage largely evaporates under co-tenancy and the cost lands on the LLM. Batching is exactly what makes WhisperX fast, and batching is exactly what it must give up to fit — bs=2 runs at 43.6 ×RT, only **1.4×** whisper.cpp, while halving the LLM's throughput instead of costing it a quarter.

**Choose by whether the GPU is shared.** Dedicated to ASR: WhisperX, 3.2× faster and word timestamps included. Sharing with a 27B LLM on 24 GB: whisper.cpp, because it leaves the LLM 76% of its speed instead of 47%.

Retained throughput still sums to 139% (>100%), so the GPU is genuinely interleaving rather than time-slicing — same effect as #15.

## Caveats

- WhisperX ran greedy, `float16`, no diarization (pyannote needs a gated HF token). `int8` compute type was not tried and might fit a larger batch alongside the LLM.
- The bs=2 co-tenant run sits at **744 MiB headroom** — that is thin, and a longer or noisier clip could still OOM.
- A `torchcodec`/FFmpeg version mismatch printed a loud warning; WhisperX fell back to another decoder and results are unaffected.
- whisper.cpp scored 31.0 ×RT here vs 22.98 in #15 — same binary, same model, different audio. Clean LibriSpeech read speech decodes faster per second than repeated JFK. This is why the clip was rebuilt, and it means #15's ASR figures are not comparable to these.
- Job B step 4 was rerun: the first version gated its descending sweep on `peak VRAM < 24000`, which stays true during an OOM, so it declared "fits at batch_size=16" for a run that had already failed and never tested 8/4/2. The table above comes from the rerun, which gates on an explicit success marker.
