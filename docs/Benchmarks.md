# Benchmarks

Real measurements on the target machine. Numbers marked _(measured)_ come from
actual runs on this repo; _(est.)_ are extrapolations. Re-run and update when the
hardware, models, or pipeline change.

## Machine

- MacBook Pro, **M4 Max, 64 GB** unified memory (Metal/MPS).
- Ollama LLM: `qwen2.5:14b` (9 GB), `qwen2.5:32b` (19 GB), `qwen3.6:27b` (17 GB on disk).
- ASR: `mlx-whisper large-v3` (Metal/GPU). Language detection: `faster-whisper large-v3 int8` (CPU).

## LLM: summary + pretty, per hour of audio _(measured)_

Method: `--summary --pretty` over the **same 5 transcripts** (0.1 / 7.8 / 16 / 54 / 157 min = **~3.7 h audio total**), once per model. Times parsed from per-file logs (summary stage, pretty stage). ASR is **not** included here — this is only the two LLM stages.

Files (same set for all models):

| dur | source |
|---|---|
| 0.1 min | Dec 11, 11.57 |
| 7.8 min | Dec 29, 22.06 мама говорит… |
| 16.1 min | Aug 25, 23.10 Папик Говорит |
| 54.4 min | Dec 23, 12.23 |
| 157.4 min | Dec 11, 14.56 PS |

| Model | summary | pretty | **total LLM** | wall clock |
|---|---|---|---|---|
| **qwen2.5:14b** | 145 s/h | 124 s/h | **269 s/h** (~4.5 min per rec-hour) | 9 min 29 s (5 files) |
| **qwen2.5:32b** | 332 s/h | 288 s/h | **620 s/h** (~10.3 min per rec-hour) | 22 min 06 s (5 files) |
| **qwen3.6:27b @40k** | 563 s/h | 1355 s/h | **1918 s/h** (~32 min per rec-hour) | 41 min 45 s (**4/5** — no PS) |
| **qwen3.6:27b @256k** | — | — | not usable | — |
| ratio 32b/14b | 2.3× | 2.3× | **2.3×** | 2.33× |

### qwen3.6:27b @ `num_ctx=40000` _(measured, partial)_

`--llm-model qwen3.6:27b --llm-ctx 40000` (chunk budget + Ollama `num_ctx`). Resident **19 GB**, CONTEXT 40000 (`ollama ps`). All 4 finished files were **single-pass** (no map-reduce).

| dur | summary | pretty | total |
|---|---|---|---|
| 0.1 min | 95 s | 61 s | 156 s |
| 7.8 min | 142 s | 280 s | 422 s |
| 16.1 min | 219 s | 413 s | 632 s |
| 54.4 min | 279 s | 1016 s | 1295 s |
| 157.4 min PS | — | — | **did not finish** (run aborted mid-summary) |

Aggregate over the **4 done** (~1.31 h audio): **563 + 1355 = 1918 s/h**. Missing PS means this per-hour is **pessimistic** vs 14b/32b (those include the long file that amortizes fixed overhead). Still ~7× slower than 14b and ~3× slower than 32b on the overlapping files.

Same 7.8-min file vs 256k default: summary **142 s** (was **441 s**, ~3× faster); pretty **280 s** (was **336 s**). Cap helps a lot on summary; pretty is still heavy.

> **@256k default** remains impractical: ~25× slower than 14b/32b on short files, 35 GB resident. Cap `num_ctx` (via `--llm-ctx`) before any serious use.

Notes:
- Per-hour rates are aggregate (total stage seconds ÷ total audio hours). Short
  clips cost more per-hour due to fixed overhead: e.g. a 6-second clip still took
  ~54 s of pretty on 14b / **95 s summary on qwen3.6@40k**.
- Long recordings (>~45 min of transcript) trigger map-reduce when `llm_ctx` is
  still 8192 → summary time grows super-linearly (157-min file alone was
  333 s summary on 14b, 780 s+ on 32b). At `llm_ctx=40000` the bench files stayed single-pass.
- Raw generation speed _(measured earlier)_: 14b **47.4 tok/s**, 32b **22.5 tok/s**.

## Context window (`llm_ctx` / `num_ctx`) — the memory driver

Two **independent** knobs (`--llm-ctx` / `--num-ctx`):

- **`llm_ctx`** — chunking budget only: split when transcript exceeds `~llm_ctx × 3` chars.
- **`num_ctx` (Ollama)** — KV-cache window, passed via `options.num_ctx`. Defaults to
  **0 = leave the model's own default** (qwen2.5 = **32k**, qwen3.6 = **256k**). Set it
  explicitly (e.g. `--num-ctx 40000`) to cap a long-context model like qwen3.6.

> **Do NOT couple `num_ctx` to `llm_ctx`.** An earlier attempt set `num_ctx = llm_ctx`;
> with the default `llm_ctx = 8192` that shrank the window below what a chunk needs.
> Summary survived (its output is tiny), but **pretty** (output ≈ input, and RU packs
> ~2.2 chars/token so a `llm_ctx × 3`-char chunk is ~11k tokens) overflowed 8192 and
> degenerated into a compressed meta-summary with a preamble and missing timecodes.
> Leaving `num_ctx` at the model default (32k for qwen2.5) keeps pretty intact.

KV-cache memory scales ~linearly with `num_ctx`. _(measured)_ qwen3.6: **35 GB @256k → 19 GB @40k**.

## Chunking vs single-pass, and dynamic context sizing

**Transcript sizes _(measured)_.** Conversational speaking density is **~536 chars/min
≈ ~244 tokens/min** (files >20 min). Even the longest current recordings are modest:
~30–40k tokens (e.g. 105-min  ≈ 39k tok, 157-min PS ≈ 30k tok).

**Current chunk budget.** `max_chars = llm_ctx × 3 = 24576` (~11k tok ≈ **~46 min of
speech**). So map-reduce only kicks in above ~46 min: 10–30 min are single-pass,
60 min → 2 chunks, 120 min → 3 chunks.

**Why chunking hurts (and how much).**
- **Summary (map-reduce):** each chunk is summarized blind to the others; the reduce
  step sees only the partial summaries, not the full transcript → lost cross-chunk
  connections, weaker dedup, less coherent narrative. Moderate for 2–3 chunks;
  eliminated for most recordings by raising `llm_ctx`.
- **Pretty (rewrite):** output ≈ input, so it MUST chunk sooner, and seams between
  chunks break flow/timecodes. Hurts more than summary.

**Single-pass reach depends on the model's context (`num_ctx`):**

| `num_ctx` | summary single-pass¹ | pretty single-pass² | notes |
|---|---|---|---|
| 8k | ~24 min | ~14 min | current-ish |
| 16k | ~57 min | ~30 min | |
| 32k | ~127 min (~2 h) | ~64 min | **qwen2.5 native max** |
| 64k | ~258 min (~4.3 h) | ~131 min (~2.2 h) | **needs qwen3.6** (qwen2.5 caps at 32k) |
| 256k | ~18 h | ~9 h | qwen3.6 default |

¹ summary output is small, so ≈ full context ÷ 244 tok/min.
² pretty output ≈ input, so ≈ half the context ÷ 244 tok/min.

**Dynamic context sizing (recommended design).** Size `num_ctx` per file instead of a
fixed value: `num_ctx = smallest tier ≥ (file tokens + prompt + output reserve)`, tiers
`[8k, 16k, 32k, 64k, 128k]`; for pretty the output reserve ≈ input (so it picks a bigger
tier). Two caveats:
- **`num_ctx` is a load-time param — changing it reloads the model** (a few seconds each).
  So **process files sorted by duration ascending** → `num_ctx` only steps up at tier
  boundaries (≤ a handful of reloads per batch) instead of thrashing per file.
- **64k+ single-pass requires a long-context model (qwen3.6, 256k native).** qwen2.5 tops
  out at 32k (~2 h summary / ~1 h pretty single-pass); beyond that it must chunk.

Net: raise `llm_ctx` (fewer needless chunks), pass `num_ctx` explicitly and size it to the
file, and use qwen3.6's big context for long recordings where single-pass quality matters.
Memory scales with `num_ctx` (KV cache), which is exactly why dynamic sizing beats a fixed
64k — short files don't reserve a huge cache.

## Model memory footprint _(measured via `ollama ps`)_

| Model | ctx | resident (weights + KV) | processor |
|---|---|---|---|
| qwen2.5:14b | 32k (default) | **15 GB** (9 weights + ~6 KV) | 100% GPU, no offload |
| qwen2.5:32b | 32k (default) | **28 GB** (19 weights + ~9 KV) | 100% GPU, no offload |
| qwen3.6:27b | **256k** (default) | **35 GB** (17 weights + ~18 KV) | 100% GPU, no offload |
| qwen3.6:27b | **40k** (`--llm-ctx 40000`) | **19 GB** | 100% GPU, no offload |

**All three fit entirely on the GPU** of a 64 GB machine for a **summary-only /
`--summary --pretty`** run (no CPU offload). Even 35 GB fits with headroom when
run in isolation. The OOM only happened when a big LLM ran **concurrently with the
full transcription pipeline** (mlx + pyannote + detector + per-file buffers) — see
below. Keep other big apps closed.

### Per-component memory (approx)

| Component | ~memory | device |
|---|---|---|
| mlx-whisper large-v3 (ASR) | ~3 GB | GPU |
| pyannote diarization (full mode only) | ~1–2 GB | GPU/MPS |
| faster-whisper detector (lang-detect) | ~1.5 GB | CPU |
| qwen2.5:14b @ 32k ctx | ~15 GB | GPU |
| qwen2.5:32b @ 32k ctx | ~28 GB | GPU |
| qwen3.6:27b @ 256k ctx | ~35 GB | GPU |
| qwen3.6:27b @ 40k ctx | ~19 GB | GPU |

## Summary quality — 14b vs 32b vs qwen3.6:27b _(observed)_

On a bilingual A*-algorithm talk and Russian home conversations:
- **14b** — shortest, occasionally uses a subject ("Valentin", "собеседник"), correct but thin.
- **32b** — impersonal, broader coverage, cleaner voice.
- **qwen3.6:27b** — **richest and most accurate**: caught nuances the others dropped
  (A*: evaluation-function decomposition, maze analogy, heuristic-strength trade-off;
  RU conversation: specific concrete details). JSON output valid (no "thinking" leakage).

Quality ranking: **qwen3.6:27b > 32b > 14b**. Cost ranking is the same order — pick
per how much the extra detail is worth vs the time/memory.

### ML seminar rerun — 14b → 32b, defaults _(observed, 1:51:58 file)_

Same raw, `--summary --pretty`, `num_ctx` left at the model default (32k):

| | 14b (original) | 32b (rerun) |
|---|---|---|
| summary+pretty wall-clock | ~4.5 min | **13:11** (3+3 chunks @32k) |
| pretty timecode blocks | 53 | **90** |
| coverage | gap 1:29:40→1:40:20, ends [111:04] | **full 00:00:00→01:51:51, in order** |
| Fisher/Hessian nuance ("Hessian may be indefinite, but semidefinite at the minimum") | dropped | **kept** |

32b at the 32k default is the sweet spot here: fuller coverage and it recovers the
math nuance 14b dropped, at ~3× the time. Timecodes now render as `HH:MM:SS` (no more
overflow `[111:04]`) and math as Obsidian `$…$` regardless of model.

## ASR / transcription _(measured on the night run)_

`mlx-whisper large-v3` on GPU, `--text` mode (no diarization, no LLM):

| Metric | value |
|---|---|
| RTF (compute ÷ audio) | **~0.06** (~16× realtime) |
| e.g. a 2 h 43 m recording | ~9.5 min ASR |
| ~ per hour of audio | ~3.5 min compute |
| faster-whisper large-v3 int8 on **CPU** (transcription, not used in night run) | RTF ~0.55 (~7–8× slower than mlx) |

Language detection (faster-whisper `detect_language`, 3× 30-s windows on CPU) runs
in pipeline stage A **concurrently** with GPU ASR — adds a few seconds per file,
overlapped, not on the critical path.

## Memory pressure / OOM — what NOT to run together

The overnight OOM (jetsam killed the run repeatedly) was **not** summary-only. It
was the **full pipeline running all models at once**: mlx (3) + pyannote (2) +
faster-whisper detector (1.5) + qwen LLM (15–28) + per-file buffers × `jobs`,
_plus_ stage A racing ahead through the whole batch. That stack + background apps
overflowed 64 GB → swap ballooned to ~49 GB → the OS killed processes.

Mitigations now in place:
- `stage_a_lookahead` (default **3**): stage A runs at most N files ahead of the GPU stage.
- Prefer `--text` for bulk transcription (no LLM, no pyannote resident), then a
  separate `--summary`/`--pretty` pass (LLM only).
- 32b + full pipeline concurrently does **not** fit; 32b for a summary-only pass does.

## Rules of thumb

- **Bulk transcript, unattended:** `--text` (mlx GPU), ~3.5 min compute per audio-hour, light on memory.
- **Add notes later:** `--summary --pretty`, 14b ≈ **4.5 min** / 32b ≈ **10 min** / qwen3.6@40k ≈ **~32 min** per audio-hour (latter from 4/5-file partial; PS missing).
- **14b vs 32b vs qwen3.6:** quality **3.6 > 32b > 14b**; speed inverse. Always pass `--llm-ctx` for qwen3.6 (never leave 256k default).
- **14b vs 32b:** 32b is ~2.3× slower but noticeably better on voice/bilingual quality
  (see the earlier A/B). Use 32b when quality matters and memory is free; 14b for speed.

## How to reproduce

```bash
# transcripts already exist in <systems>/raw/*.json (from a --text or full run)
time python -m transcriber --summary --pretty \
  --systems-folder ./night_run/systems --out ./night_run/out \
  --logs-folder ./night_run/logs --llm-model qwen2.5:14b   # or qwen2.5:32b

# qwen3.6: always cap context (default 256k is unusable)
time python -m transcriber --summary --pretty --jobs 1 \
  --systems-folder ./night_run/bench/36b-40k \
  --out ./night_run/bench/36b-40k/out \
  --logs-folder ./night_run/bench/36b-40k/logs \
  --llm-model qwen3.6:27b --llm-ctx 40000

ollama ps            # confirm CONTEXT + SIZE while it runs
```
Per-stage seconds are in the per-file logs (`summary done`, `pretty transcript done`).
