"""RawDoc -> Markdown per the Obsidian-ready template (§11)."""
from __future__ import annotations

from ..models import RawDoc, Segment
from ..naming import slugify_tag


def format_timecode(seconds: float, use_hours: bool) -> str:
    total = max(0, int(round(seconds)))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if use_hours else f"{m:02d}:{s:02d}"


def to_obsidian_math(text: str) -> str:
    """Normalize LaTeX math delimiters to the ones Obsidian (MathJax) renders.

    Models emit inline math as ``\\(...\\)`` and display math as ``\\[...\\]``,
    which Obsidian shows as raw text. Obsidian only renders ``$...$`` (inline)
    and ``$$...$$`` (display). We ask the model to keep one consistent style in
    the prompt, then normalize algorithmically here so the output always renders.
    Safe on text that already uses ``$``: it only touches the backslash forms.
    """
    return (
        text.replace("\\[", "$$").replace("\\]", "$$")
        .replace("\\(", "$").replace("\\)", "$")
    )


def yaml_escape(value: str) -> str:
    return '"' + value.replace('"', '\\"') + '"'


def speaker_order_of(segments: list[Segment]) -> list[str]:
    order: list[str] = []
    for seg in segments:
        if seg.speaker and seg.speaker.startswith("SPEAKER_") and seg.speaker not in order:
            order.append(seg.speaker)
    return order


def speaker_display(speaker: str | None, order: list[str], wikilink: bool) -> str | None:
    if speaker is None:
        return None
    if speaker.startswith("SPEAKER_"):
        idx = order.index(speaker) + 1
        return f"Speaker {idx}"
    return f"[[{speaker}]]" if wikilink else speaker


def _render_frontmatter(title: str, doc: RawDoc, day_str: str, duration_str: str, tags: list[str]) -> str:
    lines = ["---"]
    lines.append(f"Title: {yaml_escape(title)}")
    lines.append(f"Date: {day_str}")
    lines.append(f"Language: {doc.language.upper()}")
    lines.append(f"Speakers: {doc.num_speakers}")
    lines.append(f"Duration: {yaml_escape(duration_str)}")
    lines.append(f"Source file: {yaml_escape(doc.source_name)}")
    if tags:
        # `tags` stays lowercase: Obsidian only treats the lowercase key as real tags.
        lines.append(f"tags: [{', '.join(tags)}]")
    lines.append("---")
    return "\n".join(lines)


def render_markdown(
    doc: RawDoc,
    day_str: str,
    title: str,
    *,
    frontmatter: bool = True,
    wikilink_speakers: bool = False,
    long_form_from_min: float = 45,
    transcript_override: str | None = None,
) -> str:
    use_hours = doc.duration_sec >= 3600
    duration_str = format_timecode(doc.duration_sec, use_hours)
    order = speaker_order_of(doc.segments)
    tags = [t for t in (slugify_tag(h) for h in (doc.summary.hashtags if doc.summary else [])) if t]

    parts: list[str] = []
    if frontmatter:
        parts.append(_render_frontmatter(title, doc, day_str, duration_str, tags))
        parts.append("")

    parts.append(f"# {title}")
    parts.append("")
    if not frontmatter:
        # Only show metadata in the body when there's no frontmatter to hold it,
        # so the two never duplicate each other.
        parts.append(
            f"**Date:** {day_str}  ·  **Language:** {doc.language.upper()}  ·  "
            f"**Speakers:** {doc.num_speakers}  ·  **Duration:** {duration_str}"
        )
        parts.append(f"**Source file:** `{doc.source_name}`")
        parts.append("")

    if doc.summary:
        parts.append("### Summary")
        parts.append(to_obsidian_math(doc.summary.text))
        parts.append("")

        if doc.summary.topics:
            parts.append("**Topics:**")
            for t in doc.summary.topics:
                parts.append(f"- [{format_timecode(t.ts, use_hours)}] {to_obsidian_math(t.term)}")
            parts.append("")

        if doc.summary.hashtags:
            # values may already carry a leading '#'; strip it so we never emit '##'
            hashtags_str = " ".join(f"#{h.lstrip('#')}" for h in doc.summary.hashtags)
            parts.append(f"**Hashtags:** {hashtags_str}")
            parts.append("")

        if (doc.duration_sec / 60) >= long_form_from_min:
            if doc.summary.key_topics:
                parts.append("### Key Topics")
                for kt in doc.summary.key_topics:
                    note = to_obsidian_math(kt.note)
                    parts.append(f"- **{to_obsidian_math(kt.topic)}** ({format_timecode(kt.ts, use_hours)}) — {note}")
                parts.append("")
            if doc.summary.decisions:
                parts.append("### Decisions")
                for d in doc.summary.decisions:
                    parts.append(f"- {to_obsidian_math(d.text)} ({format_timecode(d.ts, use_hours)})")
                parts.append("")

    parts.append("---")
    parts.append("")
    parts.append("### Transcript")
    if transcript_override is not None:
        # Pretty mode: the readable, LLM-rewritten transcript replaces the
        # verbatim segment dump. It already carries its own [HH:MM:SS] headings.
        parts.append(to_obsidian_math(transcript_override))
    else:
        for seg in doc.segments:
            ts = format_timecode(seg.start, use_hours)
            label = speaker_display(seg.speaker, order, wikilink_speakers)
            if label is None:
                parts.append(f"**[{ts}]** {seg.text}")
            else:
                parts.append(f"**[{ts}] {label}:** {seg.text}")

    return "\n".join(parts) + "\n"
