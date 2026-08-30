# MedGemma-27B + Whisper large-v3 on one RTX PRO 4000 — yes, simultaneously

Tracking issue: [#15](https://github.com/changtimwu/vastai-exp/issues/15)

| | |
|---|---|
| Date | 2026-08-23 |
| GPU | 1× RTX PRO 4000, 24 GB (**24467 MiB = 23.89 GiB** actual), Blackwell sm_120 |
| vast.ai | instance 49202372, machine 45427, Michigan, **$0.236/hr** (80 GB disk) |
| LLM | [`unsloth/medgemma-27b-it-GGUF`](https://huggingface.co/unsloth/medgemma-27b-it-GGUF) **Q4_K_M** (15.40 GiB), llama.cpp `c589f0e` |
| ASR | `ggml-large-v3.bin` f16 (3.09 GB), whisper.cpp `c4ac001` |
| Both built | CUDA, `-DCMAKE_CUDA_ARCHITECTURES=120` |
| Test clip | 176 s, 16 kHz mono (whisper.cpp's `jfk.wav` ×16) |

## Verdict: it fits, with 1.44 GiB to spare, and both stay useful

| | alone | together | retained |
|---|---|---|---|
| **MedGemma** decode | 30.48 ± 0.07 tok/s | **23.23 tok/s** | **76.2%** |
| **Whisper** transcription | 22.98 ×RT | **12.40 ×RT** | **53.9%** |
| MedGemma prefill | 1328.26 ± 19.85 tok/s | — | — |

**VRAM, peak, sampled 3×/s across the whole contended window:**

| | MiB | GiB |
|---|---|---|
| llama-server resident | 18722 | 18.28 |
| whisper's share on top | 4273 | 4.17 |
| **peak, both active** | **22995** | **22.46** |
| headroom | 1472 | **1.44** |

No OOM in either process. Whisper's contended floor was **10.47 ×RT** — still ten times faster than real time, against a pre-registered failure bar of 1.0 ×RT. Live transcription alongside a 27B model is comfortably viable on this card.

## The interesting result: 130%, not 100%

If the two jobs simply time-sliced the GPU, each would retain ~50% of its solo throughput and the retained fractions would sum to 100%. They sum to **130%** (76.2 + 53.9).

That gap is real interleaving. Whisper's work is bursty — encoder passes punctuated by cheap decode steps — and llama.cpp's continuous token generation fills the gaps. The two workloads have complementary shapes, so co-tenancy costs much less than serializing them would.

The cost is asymmetric, and in the useful direction: the LLM (latency-visible, user-facing) gives up only 24%, while Whisper (batch-ish, already 23× faster than needed) absorbs 46%.

## The VRAM budget from #15 was accurate to 2%

Predicted before renting anything, then measured:

| | predicted | actual | error |
|---|---|---|---|
| llama.cpp side (weights + KV + buffers) | 18.41 GiB | 18.28 GiB | −0.13 |
| whisper side (weights + buffers) | 4.49 GiB | 4.17 GiB | −0.32 |
| **combined peak** | **22.90 GiB** | **22.46 GiB** | **−0.44** |

The "⚠️ tight" call on Q4_K_M + f16 Whisper was right in direction and slightly pessimistic in magnitude — real margin is 1.44 GiB rather than the ~0.6 GiB estimated. **The fallback ladder was never needed**: no step down to Whisper `q5_0`, `Q4_K_S` or `IQ4_XS`.

This is a useful counterweight to [#12](https://github.com/changtimwu/vastai-exp/issues/12), where the *bandwidth* model failed to transfer across architectures. Static VRAM accounting — weights + KV + compute buffers — transfers fine; it is the throughput extrapolation that doesn't.

## Decode speed beat the bandwidth prediction

The issue predicted "low-to-mid 20s tok/s" from 529 GB/s ÷ 16.55 GB ≈ 32 tok/s naive ceiling. Measured **30.48**, i.e. **95% of the theoretical ceiling** — the same suspiciously-high efficiency Blackwell showed on the 5060 Ti (90%), and far above Ampere's 69% on the 3090. Two data points now say Blackwell extracts substantially more of its nameplate bandwidth under llama.cpp than Ampere does.

## Caveats

- Gemma-3's sliding-window attention (5 of every 6 layers hold only a 1024-token window) is what makes 8k context cost ~1.8 GiB of KV instead of ~4. At much longer contexts the headroom closes fast; 8k was not stress-tested upward.
- `mmproj` was deliberately not loaded. MedGemma 27B is multimodal and the vision projector is another 0.86 GiB — that would eat most of the 1.44 GiB margin. Image input on this card is untested.
- Single host, single session. Whisper contended passes ranged 10.47–14.71 ×RT, so treat 12.40 as a mean with real spread.
- The first attempt at phase 3 was invalid and rerun: the VRAM sampler only flushed after completing all samples (killed first, so it wrote nothing), and Whisper finished in 14 s while the LLM loop ran 54 s, leaving 4 of 6 reps uncontended and inflating the LLM average to 28.74. The numbers above come from the rerun, where Whisper looped 12× and the loop was asserted still alive at the end.
