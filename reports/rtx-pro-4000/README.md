# RTX PRO 4000 — nursing handover stack report

Bilingual (繁體中文 / English) report on what a single **RTX PRO 4000 (24 GB)**
can run for a Traditional-Chinese nursing shift-handover pipeline: Whisper
speech-to-text plus an LLM transcript-cleanup pass, co-resident on one card.

**[`index.html`](index.html)** — open in any browser. One page, two languages,
toggle top-right. **Chinese is the default**, and the CSS treats *no* language
attribute as zh-TW, so the page reads correctly with JavaScript disabled and
never flashes English first.

## Sections

1. GPU under test — 受測 GPU 規格
2. VRAM usage with both models resident — 顯示記憶體用量
3. Gemma 4 26B A4B throughput and context, with the reasoning on/off effect — LLM 吞吐量
4. whisper.cpp large-v3 throughput in ×RT — 語音辨識吞吐量
5. Task accuracy: transcript correction and medical-term annotation — 任務準確率

## Where the numbers come from

Every figure is measured, not estimated. Source records:

| | |
|---|---|
| VRAM co-tenancy, whisper.cpp ×RT | [`benchmarks/2026-08-23_medgemma-27b_whisper-large-v3_1xrtxpro4000.md`](../../benchmarks/2026-08-23_medgemma-27b_whisper-large-v3_1xrtxpro4000.md) |
| whisper.cpp on varied audio, WhisperX comparison | [`benchmarks/2026-08-30_medgemma-zhtw_and_whisperx_1xrtxpro4000.md`](../../benchmarks/2026-08-30_medgemma-zhtw_and_whisperx_1xrtxpro4000.md) |
| Gemma 4 throughput, correction and annotation scores | [`benchmarks/2026-08-30_gemma4-26b-a4b_zhtw-handover.md`](../../benchmarks/2026-08-30_gemma4-26b-a4b_zhtw-handover.md) |
| Test set, scoring harness, A/B/C error taxonomy | [`evals/zhtw-handover/`](../../evals/zhtw-handover/) |
| Raw logs | `results/` (gitignored) |

Tracking issues: [#15](https://github.com/changtimwu/vastai-exp/issues/15),
[#16](https://github.com/changtimwu/vastai-exp/issues/16),
[#17](https://github.com/changtimwu/vastai-exp/issues/17).

## Two things to carry forward

**Dropped negations are unrecoverable.** When speech recognition loses a 不 or 無,
the corrupted sentence stays grammatical and plausible. All three models scored
0/4 on that class *and* rewrote the error into more confident prose than the raw
transcript. Cleanup raises the apparent credibility of corrupted input, so
allergies and NPO status must be confirmed outside the text stage.

**Accuracy figures are a floor, not a forecast.** They use a generic prompt and a
representative glossary; real field data should improve them. But they are also a
*ceiling* on what text-stage cleanup can fix at all — the dominant production
failure mode is local and casual wording mangled before the LLM ever sees it.

## Editing

The page is plain self-contained HTML — no build step, no dependencies beyond
Google Fonts. Text lives in paired elements:

```html
<p data-l="zh" lang="zh-TW">中文</p>
<p data-l="en" lang="en">English</p>
```

Edit both halves when changing a fact, or the two languages will disagree.
