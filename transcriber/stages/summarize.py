"""Ollama-backed summary/title/hashtags/topics generation (§10).

ollama is imported lazily inside call_ollama_json() so this module can be
unit-tested (with a fake module) without a running Ollama daemon.
"""
from __future__ import annotations

import json
import logging

from ..config import Config, SummaryTier
from ..models import Decision, KeyTopic, RawDoc, Summary, TopicRef

SYSTEM_PROMPT_TEMPLATE = """You are a bilingual (RU/EN) meeting-note assistant.
Respond ONLY with a single JSON object, no prose, matching this schema:
{{"title": str, "summary": str, "topics": [{{"term": str, "ts_hint": "MM:SS"}}],
"hashtags": [str], "key_topics": [{{"topic": str, "ts_hint": "MM:SS", "note": str}}],
"decisions": [{{"text": str, "ts_hint": "MM:SS"}}]}}
Write summary, topics, hashtags, key_topics, decisions in language code: {language}.
Write "summary" in a neutral, impersonal voice that names the subjects rather than
narrating a person's actions. {voice_hint}
Sentence-count guidance for "summary" (a guideline, NOT a hard rule — the number of
distinct substantive topics should drive the actual length, don't pad to fit): {sentences}.
Extract one "topics" entry per distinct subject discussed, in chronological order.
Do not limit the number of topics — a long recording with many subjects should have many topics. Do not pad with trivial or duplicate topics.
This is an automatic transcription: nonsense, or the same word/phrase repeated many times in one place, is usually recognition noise rather than real speech — ignore it. Reason logically about the context: if a common word does not fit, it was probably misheard, so interpret what was most likely actually meant. Apply this ONLY to ordinary, everyday words; leave domain-specific or unusual terms alone even if they look wrong — do not try to guess them.
{long_form_hint}
"""

DIALOGUE_VOICE_HINT = (
    "This is a conversation. Prefer passive/topic phrasing "
    '("Обсуждались археологические раскопки и история Беларуси") over active phrasing '
    'with a vague actor ("Собеседники обсудили ..."). Never use "the speakers" / '
    '"собеседники" as the grammatical subject and never invent a participant\'s name.'
)
MONOLOGUE_VOICE_HINT = (
    "This is a single-speaker recording. Do NOT invent a subject noun for the speaker "
    '(no "пассажир", "рассказчик", "автор", "докладчик", "the narrator"). Describe what '
    "the recording covers by topic, impersonally — name the subjects and what was said "
    'about them ("Поездка на экзамены: дорога в аэропорт, знакомство в самолёте, ..."), '
    "not the person doing things."
)

LONG_FORM_HINT = (
    "This is a long recording: also fill key_topics and decisions with real content. "
    "If there are no explicit decisions, return an empty list for decisions."
)
SHORT_FORM_HINT = "This is a short recording: return empty lists for key_topics and decisions."


def select_tier(duration_sec: float, tiers: list[SummaryTier]) -> SummaryTier:
    duration_min = duration_sec / 60
    for tier in tiers:
        if duration_min <= tier.up_to_min:
            return tier
    return tiers[-1]


def format_transcript_with_timestamps(doc: RawDoc) -> list[str]:
    lines = []
    for seg in doc.segments:
        m, s = divmod(int(seg.start), 60)
        lines.append(f"[{m:02d}:{s:02d}] {seg.text}")
    return lines


def chunk_transcript(lines: list[str], max_chars: int) -> list[list[str]]:
    chunks: list[list[str]] = []
    current: list[str] = []
    current_len = 0
    for line in lines:
        if current and current_len + len(line) > max_chars:
            chunks.append(current)
            current = []
            current_len = 0
        current.append(line)
        current_len += len(line)
    if current:
        chunks.append(current)
    return chunks


def parse_ts_hint(hint: str, doc: RawDoc) -> float:
    parts = [int(p) for p in hint.split(":")]
    if len(parts) == 2:
        seconds = parts[0] * 60 + parts[1]
    else:
        seconds = parts[0] * 3600 + parts[1] * 60 + parts[2]
    if not doc.segments:
        return float(seconds)
    nearest = min(doc.segments, key=lambda s: abs(s.start - seconds))
    return nearest.start


def llm_num_ctx(cfg: Config) -> int:
    """Ollama context window for one call.

    A chunk is ~llm_ctx tokens of input (llm_ctx * 3 chars; Cyrillic needs more
    tokens per char), and --pretty returns about as many tokens again, so ask
    Ollama for 4x headroom. Without an explicit num_ctx Ollama falls back to its
    own default and silently truncates long prompts.
    """
    return cfg.llm_ctx * 4


def ollama_kwargs(num_ctx: int | None) -> dict:
    # think=False: Qwen3.x and other reasoning models otherwise think before
    # every answer, which is much slower and adds nothing for these tasks.
    kwargs: dict = {"think": False}
    if num_ctx:
        kwargs["options"] = {"num_ctx": num_ctx}
    return kwargs


def call_ollama_json(
    model: str, system_prompt: str, user_prompt: str, log: logging.Logger, num_ctx: int | None = None,
) -> dict:
    import ollama

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    last_error: json.JSONDecodeError | None = None
    for attempt in range(2):
        response = ollama.chat(model=model, format="json", messages=messages, **ollama_kwargs(num_ctx))
        content = response["message"]["content"]
        try:
            return json.loads(content)
        except json.JSONDecodeError as exc:
            last_error = exc
            log.info(f"summary JSON parse failed (attempt {attempt + 1}), retrying")
    raise RuntimeError(f"Ollama returned invalid JSON after a retry: {last_error}")


def summarize(doc: RawDoc, cfg: Config, log: logging.Logger) -> Summary:
    tier = select_tier(doc.duration_sec, cfg.summary_tiers)
    is_long_form = (doc.duration_sec / 60) >= cfg.long_form_from_min
    hint = LONG_FORM_HINT if is_long_form else SHORT_FORM_HINT
    voice_hint = MONOLOGUE_VOICE_HINT if doc.is_monologue else DIALOGUE_VOICE_HINT
    system_prompt = SYSTEM_PROMPT_TEMPLATE.format(
        language=doc.language, sentences=tier.sentences, long_form_hint=hint, voice_hint=voice_hint,
    )

    lines = format_transcript_with_timestamps(doc)
    max_chars = cfg.llm_ctx * 3  # rough chars-per-token budget for the transcript chunk
    chunks = chunk_transcript(lines, max_chars)

    if len(chunks) <= 1:
        raw = call_ollama_json(cfg.llm_model, system_prompt, "\n".join(lines), log, num_ctx=llm_num_ctx(cfg))
    else:
        raw = _map_reduce(chunks, cfg, system_prompt, log)

    summary = _to_summary(raw, doc, tier, cfg.llm_model)
    log.info(f"summary done ({cfg.llm_model})")
    return summary


def _map_reduce(chunks: list[list[str]], cfg: Config, system_prompt: str, log: logging.Logger) -> dict:
    partials = []
    for i, chunk in enumerate(chunks):
        log.info(f"summary map chunk {i + 1}/{len(chunks)}")
        partials.append(
            call_ollama_json(cfg.llm_model, system_prompt, "\n".join(chunk), log, num_ctx=llm_num_ctx(cfg))
        )
    reduce_prompt = (
        "Combine these partial summaries (JSON list below) into ONE final JSON object "
        "with the same schema. Keep ALL distinct topics in chronological order; "
        "merge only topics that are duplicates or clearly the same subject. "
        "Do not drop distinct topics or cap their number:\n"
        + json.dumps(partials, ensure_ascii=False)
    )
    return call_ollama_json(cfg.llm_model, system_prompt, reduce_prompt, log, num_ctx=llm_num_ctx(cfg))


def _to_summary(raw: dict, doc: RawDoc, tier: SummaryTier, llm_model: str) -> Summary:
    topics = [
        TopicRef(term=t["term"], ts=parse_ts_hint(t["ts_hint"], doc)) for t in raw.get("topics", [])
    ]
    key_topics = [
        KeyTopic(topic=kt["topic"], ts=parse_ts_hint(kt["ts_hint"], doc), note=kt.get("note", ""))
        for kt in raw.get("key_topics", [])
    ]
    decisions = [
        Decision(text=d["text"], ts=parse_ts_hint(d["ts_hint"], doc)) for d in raw.get("decisions", [])
    ]
    return Summary(
        title=raw.get("title", ""),
        text=raw.get("summary", ""),
        topics=topics,
        hashtags=list(raw.get("hashtags", [])),
        key_topics=key_topics,
        decisions=decisions,
        length_tier=tier.sentences,
        generated=True,
        llm_model=llm_model,
    )
