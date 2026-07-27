"""argparse flags + config/CLI merge (§6.2)."""
from __future__ import annotations

import argparse

from .config import Config
from .pipeline import RunOptions


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="transcriber", description="Offline transcription + summary pipeline")
    parser.add_argument("--input-folder", "--folder", "--input", dest="input_folder", default=None)
    parser.add_argument("--out", dest="out_folder", default=None)
    parser.add_argument("--systems-folder", dest="systems_folder", default=None)
    parser.add_argument("--logs-folder", dest="logs_folder", default=None)
    parser.add_argument("--config", dest="config_path", default=None)
    parser.add_argument("--backend", dest="asr_backend", choices=["mlx", "faster-whisper"], default=None)
    parser.add_argument("--beam", dest="beam", type=int, default=5)
    parser.add_argument("--only", dest="only", default=None)
    parser.add_argument("--skip", "--exclude", dest="skip", nargs="+", default=None)
    parser.add_argument("--transcribe", "--text", dest="text_mode", action="store_true")
    parser.add_argument("--diarize", "--diarization", dest="diarize_mode", action="store_true")
    parser.add_argument("--summary", dest="summary_mode", action="store_true")
    parser.add_argument("--resummarize", dest="resummarize_mode", action="store_true")
    parser.add_argument("--rerender", dest="rerender_mode", action="store_true")
    parser.add_argument("--retry-failed", dest="retry_failed", action="store_true")
    parser.add_argument("--force", dest="force", action="store_true")
    parser.add_argument("--turbo", dest="turbo", action="store_true")
    parser.add_argument("--speakers", dest="speakers", type=int, default=None)
    parser.add_argument("--min-speakers", dest="min_speakers", type=int, default=None)
    parser.add_argument("--max-speakers", dest="max_speakers", type=int, default=None)
    parser.add_argument("--names", dest="names", default=None)
    parser.add_argument("--no-frontmatter", dest="no_frontmatter", action="store_true")
    parser.add_argument("--wikilink-speakers", dest="wikilink_speakers", action="store_true")
    parser.add_argument("--pretty", dest="pretty", action="store_true")
    parser.add_argument("--llm-model", dest="llm_model", default=None)
    parser.add_argument("--llm-ctx", dest="llm_ctx", type=int, default=None,
                        help="transcript chunk budget (map-reduce splits above ~llm_ctx*3 chars)")
    parser.add_argument("--num-ctx", dest="num_ctx", type=int, default=None,
                        help="Ollama context window; unset = model default (cap qwen3.6 with e.g. 40000)")
    parser.add_argument("--language", dest="language", default=None)
    parser.add_argument("--enroll", dest="enroll", default=None, metavar="NAME")
    parser.add_argument("--enroll-raw", dest="enroll_raw", default=None, metavar="PATH|NAME")
    parser.add_argument("--jobs", dest="jobs", type=int, default=None)
    parser.add_argument("--diarize-device", dest="diarize_device", choices=["mps", "cpu"], default=None)
    parser.add_argument("--dry-run", dest="dry_run", action="store_true")
    parser.add_argument("--warmup", dest="warmup", action="store_true")
    parser.add_argument("--no-progress", dest="no_progress", action="store_true")
    parser.add_argument("-v", "--verbose", dest="verbose", action="store_true")
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    return build_parser().parse_args(argv)


def resolve_mode(args: argparse.Namespace) -> str:
    if args.text_mode:
        return "text"  # --text --diarize still lands here; want_diarize carries the diarize request
    if args.diarize_mode:
        return "diarize"
    if args.summary_mode:
        return "summary"
    if args.resummarize_mode:
        return "resummarize"
    if args.rerender_mode:
        return "rerender"
    return "full"


def parse_names(raw: str | None) -> list[str] | None:
    if not raw:
        return None
    names = [n.strip() for n in raw.split(",") if n.strip()]
    return names or None


def apply_overrides(cfg: Config, args: argparse.Namespace) -> Config:
    if args.input_folder is not None:
        cfg.input_folder = args.input_folder
    if args.out_folder is not None:
        cfg.out_folder = args.out_folder
    if args.systems_folder is not None:
        cfg.systems_folder = args.systems_folder
    if args.logs_folder is not None:
        cfg.logs_folder = args.logs_folder
    if args.asr_backend is not None:
        cfg.asr_backend = args.asr_backend
    if args.llm_model is not None:
        cfg.llm_model = args.llm_model
    if args.llm_ctx is not None:
        cfg.llm_ctx = args.llm_ctx
    if args.num_ctx is not None:
        cfg.num_ctx = args.num_ctx
    if args.jobs is not None:
        cfg.jobs = args.jobs
    if args.diarize_device is not None:
        cfg.diarize_device = args.diarize_device
    if args.no_frontmatter:
        cfg.obsidian_frontmatter = False
    if args.wikilink_speakers:
        cfg.wikilink_speakers = True
    if args.language is not None:
        cfg.asr_language = args.language
    return cfg


def build_run_options(args: argparse.Namespace, mode: str) -> RunOptions:
    return RunOptions(
        mode=mode,
        only=args.only,
        skip=args.skip,
        turbo=args.turbo,
        speakers=args.speakers,
        min_speakers=args.min_speakers,
        max_speakers=args.max_speakers,
        names=parse_names(args.names),
        frontmatter=not args.no_frontmatter,
        wikilink_speakers=args.wikilink_speakers,
        pretty=args.pretty,
        force=args.force,
        want_diarize=bool(args.diarize_mode) or mode == "full",
    )
