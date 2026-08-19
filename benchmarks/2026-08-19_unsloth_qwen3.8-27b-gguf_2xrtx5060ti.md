# Qwen3.8-27B UD-Q4_K_XL on 2× RTX 5060 Ti — split modes, MTP, and the context ceiling

Tracking issue: [#11](https://github.com/changtimwu/vastai-exp/issues/11)

| | |
|---|---|
| Date          | 2026-08-19 |
| Model         | [unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) |
| Quant         | UD-Q4_K_XL (16.68 GiB / 17.92 GB) |
| Architecture  | `qwen35` — hybrid, 65 blocks: **17 full-attention + 48 SSM**, 6:1 GQA, MTP head at `blk.64` |
| GPU           | 2× RTX 5060 Ti (15.47 GiB usable each, 30.96 GiB total, 448 GB/s per card, no NVLink) |
| vast.ai host  | machine 144285, Romania |
| Instance      | 48086356 |
| $/hr          | **$0.196 actual** (offer advertised $0.110; delta is the 120 GB disk) |
| llama.cpp     | master @ `0329fcd` |
| Image         | `nvidia/cuda:12.8.0-cudnn-devel-ubuntu22.04` |

## 1. Split mode — `layer` is the only one that works

`llama-bench -ts 1/1 -p 512 -n 128 -r 3`

| `-sm` | pp512 | tg128 |
|---|---|---|
| **layer** | **934.24 ± 16.47 t/s** | **22.75 ± 0.01 t/s** |
| row | ✗ failed to load | — |
| tensor | ✗ `ggml-cuda.cu:106: CUDA error`, `GGML_ASSERT(meta_buf_ctx->bufs[i])` | — |
| 1 GPU | ✗ failed to load (16.68 > 15.47 GiB) | — |

The premise of "one card for weights, one for KV cache" has no equivalent in llama.cpp — KV lives with the layers that produce it. The real choice is `-sm`, and here it isn't a choice: row won't allocate and tensor crashes.

## 2. Decode is pinned to *one* card's bandwidth

17.91 GB of weights read per token ÷ 448 GB/s = **25.0 t/s ceiling**. Measured 22.75 = **91% of it**.

Under `-sm layer` the GPUs form a sequential pipeline, so the second card contributes capacity, not bandwidth — confirming [#8](https://github.com/changtimwu/vastai-exp/issues/8) on a dense model. #8 hedged at "40–70% of spec-sheet"; the real figure here is 91%, so the model is *more* predictive than claimed and there is no tuning headroom left.

Same formula elsewhere: RTX 4090 = 56.3 t/s ceiling (**2.25×**), 3090 = 52.3, 5090 = 100.1.

## 3. MTP: real, but peaks at `n-max=1` and turns harmful fast

No separate model needed — the MTP head ships inside the standard GGUF (`blk.64.nextn.*`, `qwen35.nextn_predict_layers = 1`). Requires `llama-cli`; `llama-bench` has no speculation support.

`-c 65536 -fa on -ctk/-ctv q8_0 -n 256 -s 42 -st`

| `--spec-draft-n-max` | Generation | vs off |
|---|---|---|
| off | 22.4 t/s | 1.00× |
| **1** | **26.3 t/s** | **1.17×** |
| 2 | 23.1 t/s | 1.03× |
| 4 | 17.4 t/s | 0.78× |
| 6 | 11.6 t/s | 0.52× |

`n-max=1` at 26.3 t/s is the only config that **exceeds the 25.0 t/s bandwidth ceiling** — which is what speculative decoding is for, and proof MTP genuinely engages rather than being silently ignored.

The collapse above n=1 has a structural cause. From `common/speculative.cpp`:

```
//   chain_heads (step35): n_mtp_layers trained heads, one per draft step.
//   neither (qwen35 / qwen35moe): a single trained MTP head.
```

Qwen3.8 is `qwen35` — **one** head, trained to predict one token ahead. Larger `n-max` forces it to run autoregressively on its own output; acceptance decays while verification cost keeps climbing.

**1.17×, not the 1.4–2.2× Unsloth advertises for GGUFs.** A reference RTX 4090 config circulating with `--spec-draft-n-max 4` is likely leaving speed on the table for the same reason.

## 4. Context ceiling — 192K fits, 256K does not

`-fa on`, MTP `n-max=1`, short prompt (allocation test):

| ctx | KV type | KV size | result |
|---|---|---|---|
| 64K | q8_0 | 2.26 GiB | ✅ 26.3 t/s |
| **128K** | q8_0 | 4.52 GiB | ✅ 26.3 t/s |
| **128K** | **f16** | 8.50 GiB | ✅ 26.5 t/s |
| **192K** | q8_0 | 6.77 GiB | ✅ 26.3 t/s |
| 256K | q8_0 | 9.03 GiB | ❌ OOM — `cudaMalloc 1024 MiB on device 1` |

Long context is cheap on this model because only 17 of 65 layers hold a KV cache and those use 6:1 GQA — **68 KiB/token**, perhaps 20–30× less than a conventional 27B. Predicted headroom was +2.1 GiB at 128K f16 (correct) and +1.6 GiB at 256K q8_0 (optimistic — it OOMs, so the compute buffer grows with context faster than modelled).

**Caveat:** identical throughput at 64K/128K/192K is the tell that these are *allocation* tests. A short prompt leaves the cache nearly empty, so decode never reads it. They prove the context fits, not that it is fast when full — see §5.

## 5. Throughput at real KV depth — the number that actually matters

`llama-bench -d` prefills the cache to the stated depth before timing, so this is throughput with a *genuinely full* context, unlike §4.

| depth | tg128 | vs empty | pp512 | vs empty |
|---|---|---|---|---|
| 0 | 22.60 ± 0.03 | 100% | 924.60 ± 20.64 | 100% |
| 16K | 20.88 ± 0.01 | 92% | — | — |
| 64K | 16.99 ± 0.00 | 75% | 552.83 ± 3.63 | 60% |
| **128K** | **13.63 ± 0.00** | **60%** | **394.01 ± 2.19** | **43%** |

**128K is usable but not free: decode falls from 22.6 to 13.6 t/s.** With MTP `n-max=1` layered on (1.17× measured at shallow depth) it should land near ~16 t/s at 128K, though the MTP ratio was not re-measured at depth and may differ.

Prefill degrades harder than decode (43% vs 60% retained), which is the expected shape — attention cost grows with depth on the 17 full-attention layers while the 48 SSM layers stay flat, and prefill is attention-heavy per token.

The decay is still gentler than a conventional 27B would show, for the same reason long context is cheap here: only 17 of 65 layers carry a KV cache.

## Bugs found

1. **`remote_setup.sh` sent llama-bench a tensor-split it reads differently.** llama-bench uses `,` to separate *sweep configs* and `/` between devices, so `-ts 1,1` meant "run twice, 100% on GPU 0" → OOM reported as the useless `failed to load model`. llama-cli wants commas. Fixed per-binary.
2. **Every `destroy` in `bench.py` was a silent no-op.** `vastai destroy instance` prompts and **exits 0** when the prompt hits EOF under `capture_output=True`, so `check=True` saw success while the box billed on. Leaked one instance for 15 min and failed to tear down the main one. Fixed with `-y` plus verification that it left `show instances`.
3. **`llama-cli` needs `-st`.** Without it it loops in chat-REPL on EOF (the behaviour noted in the README), and the perf trailer never prints because the run only ends via SIGKILL.
