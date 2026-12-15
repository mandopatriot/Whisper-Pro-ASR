"""Re-decode the spans where INTEL-WHISPER's decoder failed (prototype; every switch off by default).

Three failures the A380 measurements traced to the decoder itself (``lowercase-investigation.md``):

- **Loops** (``INTEL_LOOP_REDECODE``): the decoder repeats one short line, one segment a second,
  over real dialogue (Cars 10:58-11:20, "The bull!" 23 times over Tex and the King). The repeat
  filter later keeps one copy, so the dialogue under the loop is lost.
- **Lowercase streams** (``INTEL_FLAT_REDECODE``): a 30 s window that starts in the middle of a
  sentence comes out lowercase with no punctuation and lines run together (Cars 53:15).
- **Skipped windows** (``INTEL_HOLE_REDECODE``): a window closes no timestamp pair and GenAI
  jumps to its end, leaving a window-long hole in the output over speech (Cars 28:01-28:33).

OpenVINO GenAI decodes every 30 s window from a fresh state and returns no window boundaries, so
each is found in the chunk's output and that span is decoded again as its own clip, prompted by
a short punctuated style text (``hotwords``, which GenAI passes to every window). A re-decode is
kept only when it passes the span's own test and repeats no three words in a row of the style
text that the original did not have (Whisper can echo its prompt); otherwise the original stays.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Callable, List, Optional

import numpy as np

from modules.core import config_intel
from modules.inference.engines import intel_beam

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000
#: The style text given as hotwords. Short, punctuated, mixed case, no names.
STYLE_TEXT = "Yes. What's that? I don't know, sir!"
_WORD = re.compile(r"[a-z0-9']+")
_SENTENCE = re.compile(r"[.,!?;:]")

LOOP_MIN_SEGMENTS = 6  # identical short segments in a row ("Customers." x4 is real shouting)
LOOP_MAX_SEGMENT_SEC = 2.0
FLAT_MIN_SEGMENTS = 3
FLAT_MIN_WORDS = 3
FLAT_MAX_SPAN_SEC = 45.0
FLAT_MIN_OVERLAP = 0.8
HOLE_MIN_SEC = 20.0  # a skipped window leaves most of 30 s empty
HOLE_MIN_SPEECH_SEC = 8.0  # ... over audio the VAD kept as speech
HOLE_MIN_WORDS = 3
LONG_MIN_SEC = 15.0  # a run-on: one segment this long on the decode timeline ...
LONG_MAX_WORDS_PER_SEC = 0.4  # ... with this few words (Cars 46:54: 'I say now!' over 31 s of dialogue)
ECHO_RUN = 3  # words in a row of the style text that count as an echo
_FRAME_SEC = 0.5
_SILENT_RMS = 1e-4  # VAD-masked audio is exact zeros; compact audio holds speech regions only


@dataclass(frozen=True)
class Span:
    """``chunks[first:stop]`` (empty for a hole), decoded again over ``start``-``end`` seconds."""

    kind: str
    first: int
    stop: int
    start: float
    end: float


def _words(text: Any) -> List[str]:
    return _WORD.findall(str(text or "").lower())


def _start(item: Any) -> float:
    return float(item.start_ts)


def _end(item: Any) -> float:
    end = float(item.end_ts)
    return end if end >= 0 else _start(item)


def _text(items: List[Any]) -> str:
    return " ".join(str(item.text) for item in items)


def _is_flat(item: Any) -> bool:
    text = str(item.text or "")
    return (
        bool(re.search(r"[a-z]", text))
        and not re.search(r"[A-Z]", text)
        and not _SENTENCE.search(text)
        and len(_words(text)) >= FLAT_MIN_WORDS
    )


def _is_loop_step(chunks: List[Any], first: int, index: int) -> bool:
    words = _words(chunks[first].text)
    return bool(words) and _words(chunks[index].text) == words and _end(chunks[index]) - _start(chunks[index]) <= LOOP_MAX_SEGMENT_SEC


def loop_spans(chunks: List[Any]) -> List[Span]:
    """Runs of LOOP_MIN_SEGMENTS or more identical short segments."""
    spans, first = [], 0
    for index in range(1, len(chunks) + 1):
        if index < len(chunks) and _is_loop_step(chunks, first, index):
            continue
        if index - first >= LOOP_MIN_SEGMENTS:
            spans.append(Span("loop", first, index, _start(chunks[first]), _end(chunks[index - 1])))
        first = index
    return spans


def flat_spans(chunks: List[Any]) -> List[Span]:
    """FLAT_MIN_SEGMENTS or more lowercase, unpunctuated segments in a row, from the segment before them."""
    spans, first = [], None
    for index, item in enumerate(list(chunks) + [None]):
        if item is not None and _is_flat(item):
            first = index if first is None else first
            continue
        if (
            first is not None
            and index - first >= FLAT_MIN_SEGMENTS
            and _end(chunks[index - 1]) - _start(chunks[first]) <= FLAT_MAX_SPAN_SEC
        ):
            begin = max(0, first - 1)  # start on the sentence the stream continues
            spans.append(Span("flat", begin, index, _start(chunks[begin]), _end(chunks[index - 1])))
        first = None
    return spans


def _speech_seconds(audio: Any, start: float, end: float) -> float:
    clip = np.asarray(audio[int(start * SAMPLE_RATE) : int(end * SAMPLE_RATE)], dtype=np.float32)
    step = int(_FRAME_SEC * SAMPLE_RATE)
    frames = clip[: len(clip) // step * step].reshape(-1, step) if len(clip) >= step else clip.reshape(0, step)
    return float(np.count_nonzero(np.sqrt(np.mean(frames**2, axis=1)) > _SILENT_RMS)) * _FRAME_SEC


def hole_spans(chunks: List[Any], audio: Any) -> List[Span]:
    """Gaps of HOLE_MIN_SEC or more in the output over HOLE_MIN_SPEECH_SEC or more of kept audio.

    Only on VAD-masked or compact audio, where silence is zeros or absent; unmasked audio holds
    music and noise a gap may rightly cover.
    """
    if config_intel.INTEL_VAD_MODE not in ("mask", "compact"):
        return []
    edges = [0.0] + [t for item in chunks for t in (_start(item), _end(item))] + [len(audio) / SAMPLE_RATE]
    spans = []
    for index in range(len(chunks) + 1):
        start, end = edges[2 * index], edges[2 * index + 1]
        if end - start >= HOLE_MIN_SEC and _speech_seconds(audio, start, end) >= HOLE_MIN_SPEECH_SEC:
            spans.append(Span("hole", index, index, start, end))
    return spans


def long_spans(chunks: List[Any], audio: Any) -> List[Span]:
    """Single segments of LONG_MIN_SEC or more with fewer than LONG_MAX_WORDS_PER_SEC words a second, over speech."""
    spans = []
    for index, item in enumerate(chunks):
        start, end = _start(item), _end(item)
        length = end - start
        if length < LONG_MIN_SEC or len(_words(item.text)) >= LONG_MAX_WORDS_PER_SEC * length:
            continue
        speech = _speech_seconds(audio, start, end)
        logger.info(
            "[Intel] Run-on candidate at %.1f-%.1f s: %d words, %.1f s of speech: %r.",
            start,
            end,
            len(_words(item.text)),
            speech,
            str(item.text)[:60],
        )
        if speech >= HOLE_MIN_SPEECH_SEC:
            spans.append(Span("long", index, index + 1, start, end))
    return spans


def echoes_style(new_text: str, old_text: str) -> bool:
    """Whether the re-decode repeats ECHO_RUN words in a row of the style text that the original didn't."""
    style = _words(STYLE_TEXT)
    runs = {" ".join(style[i : i + ECHO_RUN]) for i in range(len(style) - ECHO_RUN + 1)}
    new, old = " ".join(_words(new_text)), " ".join(_words(old_text))
    return any(run in new and run not in old for run in runs)


def _overlap(new_text: str, old_text: str) -> float:
    old, new = _words(old_text), set(_words(new_text))
    return sum(1 for word in old if word in new) / len(old) if old else 0.0


def _most_repeats(items: List[Any]) -> int:
    counts: dict = {}
    for item in items:
        key = " ".join(_words(item.text))
        counts[key] = counts.get(key, 0) + 1
    return max(counts.values(), default=0)


def _distinct(items: List[Any]) -> int:
    return len({word for item in items for word in _words(item.text)})


def _loop_better(new: List[Any], old: List[Any]) -> bool:
    """More distinct words than the loop, and not a loop of its own: no line more than 3 times, fewer for short loops.

    Halving the loop's repeats wasn't enough: on S01E05 a 28-segment loop was replaced by a pair of
    lines repeated 7 times, which the repeat filter then collapsed.
    """
    no_loop = _most_repeats(new) < min(len(old) // 2, LOOP_MIN_SEGMENTS // 2 + 1)
    return bool(new) and no_loop and _distinct(new) > _distinct(old)


def _flat_better(new: List[Any], old: List[Any]) -> bool:
    """Capitals and sentence punctuation back, with nearly the same words."""
    text = _text(new)
    return bool(re.search(r"[A-Z]", text)) and bool(_SENTENCE.search(text)) and _overlap(text, _text(old)) >= FLAT_MIN_OVERLAP


def _long_better(new: List[Any], old: List[Any]) -> bool:
    """At least twice the words (and three more), and not a loop of its own."""
    count, before = len(_words(_text(new))), len(_words(_text(old)))
    return count >= max(2 * before, before + 3) and _most_repeats(new) < LOOP_MIN_SEGMENTS // 2 + 1


def _hole_better(new: List[Any], old: List[Any]) -> bool:
    """Some words where there were none, and not a loop of its own."""
    del old
    return len(_words(_text(new))) >= HOLE_MIN_WORDS and _most_repeats(new) < LOOP_MIN_SEGMENTS // 2 + 1


_TESTS: dict[str, Callable[[List[Any], List[Any]], bool]] = {
    "loop": _loop_better,
    "flat": _flat_better,
    "hole": _hole_better,
    "long": _long_better,
}


def _shifted(items: Optional[List[Any]], offset: float) -> List[Any]:
    out = []
    for item in items or []:
        fields = {name: getattr(item, name) for name in ("text", "word", "token_ids") if hasattr(item, name)}
        end = float(item.end_ts)
        out.append(SimpleNamespace(**fields, start_ts=float(item.start_ts) + offset, end_ts=end + offset if end >= 0 else end))
    return out


def _decode(engine: Any, audio: Any, gen_config: Any, span: Span) -> Any:
    clip = audio[int(span.start * SAMPLE_RATE) : int(span.end * SAMPLE_RATE)]
    previous = getattr(gen_config, "hotwords", None)
    try:
        gen_config.hotwords = STYLE_TEXT
        return intel_beam.generate(engine, clip, gen_config)
    finally:
        gen_config.hotwords = previous


def find_spans(chunks: List[Any], audio: Any) -> List[Span]:
    """Every switched-on failure, latest first, none overlapping an earlier-found one (loops first)."""
    found = loop_spans(chunks) if config_intel.INTEL_LOOP_REDECODE else []
    found += flat_spans(chunks) if config_intel.INTEL_FLAT_REDECODE else []
    found += hole_spans(chunks, audio) if config_intel.INTEL_HOLE_REDECODE else []
    found += long_spans(chunks, audio) if config_intel.INTEL_LONG_REDECODE else []
    kept: List[Span] = []
    for span in found:
        if all(span.end <= other.start or span.start >= other.end for other in kept):
            kept.append(span)
    return sorted(kept, key=lambda span: (span.first, span.stop), reverse=True)


def _accepted(span: Span, new: List[Any], old: List[Any]) -> bool:
    passed = _TESTS[span.kind](new, old)
    echoed = passed and echoes_style(_text(new), _text(old))
    if passed and not echoed:
        logger.info(
            "[Intel] Re-decoded a %s at %.1f-%.1f s: %d segments -> %d: %r -> %r.",
            span.kind,
            span.start,
            span.end,
            len(old),
            len(new),
            _text(old)[:120],
            _text(new)[:160],
        )
        return True
    reason = "echoed the style text" if echoed else "was not better"
    logger.info("[Intel] Kept the original %s at %.1f-%.1f s (re-decode %s).", span.kind, span.start, span.end, reason)
    return False


def repair(engine: Any, audio: Any, gen_config: Any, result: Any) -> Any:
    """``result`` with each failed span decoded again where the re-decode is accepted; unchanged otherwise."""
    chunks = list(getattr(result, "chunks", None) or [])
    spans = find_spans(chunks, audio)
    if not spans:
        return result
    had_words = getattr(result, "words", None) is not None
    words = list(getattr(result, "words", None) or [])
    for span in spans:
        new_result = _decode(engine, audio, gen_config, span)
        new = _shifted(getattr(new_result, "chunks", None), span.start)
        if not _accepted(span, new, chunks[span.first : span.stop]):
            continue
        chunks[span.first : span.stop] = new
        words = [w for w in words if not span.start <= _start(w) < span.end] + _shifted(getattr(new_result, "words", None), span.start)
        words.sort(key=_start)
    return SimpleNamespace(chunks=chunks, words=words if had_words else None, language=getattr(result, "language", None))
