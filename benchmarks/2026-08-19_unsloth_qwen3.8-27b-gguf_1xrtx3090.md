# Qwen3.8-27B UD-Q4_K_XL on 1× RTX 3090 — and what it says about the bandwidth model

Tracking issue: [#11](https://github.com/changtimwu/vastai-exp/issues/11).
Companion to [`2026-08-19_..._2xrtx5060ti.md`](2026-08-19_unsloth_qwen3.8-27b-gguf_2xrtx5060ti.md).

| | |
|---|---|
| Date          | 2026-08-19 |
| Model / quant | [unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF), UD-Q4_K_XL (16.68 GiB) |
| GPU           | 1× RTX 3090 (24 GiB, 936 GB/s spec) |
| vast.ai       | instance 48096421, $0.129/hr with 60 GB disk |
| llama.cpp     | `ee4c505` (**note:** the 5060 Ti run used `0329fcd` — not a pristine A/B) |
| Config        | `-fa on -ctk q8_0 -ctv q8_0`, identical to the 5060 Ti run |

## Head-to-head

| metric | 2× RTX 5060 Ti | 1× RTX 3090 | 3090 advantage |
|---|---|---|---|
| $/hr | 0.196 | **0.129** | 1.52× cheaper |
| pp512 | 924.60 | **1221.19 ± 17.16** | 1.32× |
| tg128 (empty ctx) | 22.60 | **36.00 ± 1.58** | 1.59× |
| tg128 @ 128K depth | 13.63 | **19.17 ± 0.85** | 1.41× |
| best MTP (n-max=1) | 26.3 | **46.1** | 1.75× |
| context ceiling | **192K** | 128K | *5060 Ti pair wins* |
| **$/Mtok** | 2.41 | **1.00** | **2.42× cheaper** |

One card beats two on every speed and cost axis. The only thing the 5060 Ti pair wins is total VRAM, and therefore context ceiling — 192K vs 128K (192K OOMs on the 3090 at `cudaMalloc 1040 MiB`).

## The bandwidth model over-predicted — its efficiency factor is architecture-dependent

Predicted 49.8 t/s from vast's reported 805 GB/s median × the 1.11 efficiency factor calibrated on the 5060 Ti. **Actual: 36.00 t/s, 72% of prediction.**

| GPU | tg128 | spec BW | implied effective BW | % of spec |
|---|---|---|---|---|
| 2× RTX 5060 Ti (Blackwell) | 22.60 | 448 | 405 | **90%** |
| 1× RTX 3090 (Ampere) | 36.00 | 936 | 645 | **69%** |

Ampere's GDDR6X yields far less of its nameplate bandwidth to llama.cpp's access pattern than Blackwell's GDDR7 does. So `tok/s ≈ BW / bytes_per_token` (issue #8) holds *within* an architecture but **cannot be calibrated on one and applied to another** — the earlier cross-GPU ranking table is optimistic for every non-Blackwell entry in it and should be treated as a shortlist to measure, not as predictions.

## MTP: same shape on both architectures — the cause is the model, not the GPU

`-c 65536`, `-n 256`, seed 42, single-turn.

| `--spec-draft-n-max` | 3090 | vs off | 2× 5060 Ti | vs off |
|---|---|---|---|---|
| off | 38.4 | 1.00× | 22.4 | 1.00× |
| **1** | **46.1** | **1.20×** | **26.3** | **1.17×** |
| 2 | 45.8 | 1.19× | 23.1 | 1.03× |
| 4 | 36.3 | 0.95× | 17.4 | 0.78× |
| 6 | 28.8 | 0.75× | 11.6 | 0.52× |

**Peak at n-max=1 on both**, decaying above it — strong evidence the cause is `qwen35`'s *single* trained MTP head (it must run autoregressively on its own output for n>1), not anything about a particular GPU. Two ~1.2× gains, both far below Unsloth's advertised 1.4–2.2×.

The decay is gentler on the 3090 (n=2 nearly ties n=1; n=6 keeps 75% vs the 5060 Ti's 52%). Consistent with the mechanism: larger `n-max` costs verification *compute*, and the 3090 has more compute headroom relative to its bandwidth, so it absorbs the waste better.

## Throughput vs KV depth

| depth | 3090 tg128 | retained | 2× 5060 Ti | retained |
|---|---|---|---|---|
| 0 | 38.72 ± 0.94 | 100% | 22.60 | 100% |
| 16K | 31.73 ± 1.11 | 82% | 20.88 | 92% |
| 64K | 24.42 ± 1.18 | 63% | 16.99 | 75% |
| 128K | 19.17 ± 0.85 | **50%** | 13.63 | **60%** |

The 3090 *degrades faster* in relative terms but stays 1.41× ahead in absolute throughput at 128K. Attention work at depth is compute-heavier, which suits the Blackwell pair's newer SMs relatively better even though they lose on raw bandwidth.

## Caveats

- **Different llama.cpp commits** (`ee4c505` vs `0329fcd`). The gaps here are far larger than plausible few-day drift, but this is not a controlled comparison.
- The context-ceiling probe used `-n 64` from an empty cache, so its throughput figure is an allocation check, not a comparable measurement. Use the depth table for throughput at context.
- Single host each; vast.ai cards vary in clocks, power limit and PCIe topology.
