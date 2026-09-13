## Summary

Multi-stage manifest + post-pass `--diarize`. Manifest is the only source of truth for which stages ran (`text` / `diarize` / `summary` / `pretty`). Standalone `--diarize` adds speakers onto an existing transcript raw without re-running ASR. Sample mono pre-check skips full-file pyannote on solo recordings (closes #35).

Branch: `feat/multi-stage-manifest-diarize`  
Spec: `docs/superpowers/specs/2026-07-22-multi-stage-manifest-and-post-diarize-design.md`  
Plan: `docs/superpowers/plans/2026-07-22-multi-stage-manifest-and-post-diarize.md`

## Why

- ~30 files already done with `--text` need speakers; old root `status=done` blocked any later diarize.
- One boolean `done` lied: text-only looked “finished” even with no summary / diarize / pretty.
- Summary/pretty already supported later passes, but gated on raw fields / file existence — inconsistent with stage tracking.
- Timecodes come from ASR; diarize only answers *who*. Attaching speakers later is fine if we still have the audio.

## What changed

### 1. Manifest schema v2 — per-stage status

Each entry has:

```json
"stages": {
  "text":    { "status": "done", "updated_at": "…" },
  "diarize": { "status": "pending" },
  "summary": { "status": "pending" },
  "pretty":  { "status": "pending" }
}
```

Statuses: `pending` | `in_progress` | `done` | `skipped` | `failed`.  
`skipped` / `failed` may carry `reason` (`no_transcript`, `mono`, …).

Root `status` stays a coarse UI/batch flag. **Skip/run decisions use `stages` only.**

**Migration (on load):** legacy `status=done` with no `stages` → **`text=done` only**; `diarize` / `summary` / `pretty` → `pending`. No inference from existing raw/pretty artifacts (accepted: next `--summary` may re-run files that already have a summary in raw).

### 2. Stage-aware `scan_and_hash`

`need_stage=` + `force=` keyword args. Root `done` alone no longer skips when the requested stage is still pending — so post-pass diarize can see text-done files.

### 3. CLI: `want_diarize` + new `--diarize` meaning

| Invocation | Mode | Behavior |
|------------|------|----------|
| `--diarize` | `diarize` | Post-pass only (no ASR) |
| `--text --diarize` | `text` + `want_diarize` | ASR ∥ diarize on same wav |
| `full` (default) | `full` + `want_diarize` | ASR ∥ diarize + summary |
| `--text` | `text` | ASR only |

### 4. Post-pass `--diarize` (`run_diarize_pass`)

For each audio task:

1. No raw / `text` ≠ `done` → `diarize=skipped`, reason `no_transcript`
2. Else normalize → mono pre-check:
   - one voice → skip full pyannote, `diarize=skipped`, reason `mono`
   - multi / unsure → full pyannote → merge into existing raw (ASR rebuilt from doc via `asr_from_doc`) → re-render md → `diarize=done`
3. `--force` redoes done/skipped

### 5. Mono pre-check (`stages/mono_precheck.py`)

Same idea as lang-detect: up to 3 windows (short files → whole clip). Diarize windows only; if every successful window has ≤1 speaker → mono. Pre-check failure → fallback to full-file diarize.

### 6. Summary / pretty gate on manifest

- `filter_need_stage(manifest, paths, "summary", force=…)` replaces `filter_unsummarized` (raw `summary is None`).
- Pretty skip uses `stages.pretty == done`, not `out/pretty/*.md` existence.
- Content still written to raw / pretty files; manifest decides whether to run.

### 7. Docs

- `docs/Diarization.md` — post-pass semantics, stages, mono, timecodes vs speakers
- `docs/Summary.md` / `docs/prettier.md` — gate on stages
- Old diarize-mode spec Part 1 marked superseded

### Foundation on the same branch (earlier commits)

`--enroll-raw`, initial diarize-mode scaffolding, voiceprint enroll-from-named-speakers helper — then rewritten into the post-pass model above.

## Commits (feature slice)

```
feat: diarize mode + enroll-raw foundation for multi-stage work
feat: manifest schema v2 with per-stage status + legacy migration
feat: stage-aware scan_and_hash
feat: CLI want_diarize; --text --diarize combines
feat: pipeline records per-stage manifest status
feat: sample-based mono pre-check for diarize
feat: post-pass --diarize with mono pre-check
feat: gate summary/pretty on manifest stages
```

## How to use (existing ~30 text-only files)

```bash
# migrate manifest on first open, then attach speakers
python -m transcriber --diarize --input-folder ./audio

# later
python -m transcriber --summary
python -m transcriber --pretty --summary
```

## Acceptance

- [x] Legacy `done` → `text=done` only; other stages `pending`
- [x] `--diarize` on text-only raws adds speakers without re-ASR
- [x] No raw / no text → `skipped` / `no_transcript`
- [x] Mono pre-check → `skipped` / `mono`
- [x] Pre-check failure → fallback to full diarize
- [x] `--summary` / `--pretty` gate on manifest stages
- [x] `--text --diarize` runs ASR∥diarize together
- [x] Docs updated

## Test note

Full `pytest -q` is green (~340) and takes ~8s — no need to cherry-pick modules.

The earlier "mlx is flaky, don't run the whole suite" note was a misread of a crash that's fully explained now. `mlx_whisper/decoding.py` applies `@mx.compile` at **import** time; with no Metal device (`RuntimeError: [metal::load_device] No Metal device available` — headless SSH, sandboxed shell, VM) that C++ error escapes nanobind into `std::terminate` and `abort()`s the process. Python cannot catch a SIGABRT, so no amount of `try/except ImportError` in the pipeline helps — the run just dies, usually on the `worker_b` thread that lazily imports the ASR backend.

`tests/conftest.py` now has a `metal_device` fixture that probes for a GPU **in a subprocess** and skips the two tests which reach real mlx-whisper (`test_cmd_run_full_mode_fails_gracefully…`, `test_cmd_warmup_reports_a_clear_error…`). So the suite runs everywhere: 340 passed with a GPU, 338 passed + 2 skipped without one.

## Closes

#35
