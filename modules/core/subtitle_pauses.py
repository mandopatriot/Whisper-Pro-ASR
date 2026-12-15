"""Split a word-timed segment where the speaker pauses after a sentence (prototype, off by default).

A decoder segment can hold two speakers' lines, or two sentences said seconds apart, and the
layout then times them as one cue that spans both. With word times the pause is visible: a word
that ends a sentence (``.``, ``?`` or ``!``) followed by a gap of SUBTITLE_SPLIT_SENTENCE_GAP
seconds, or any gap of SUBTITLE_SPLIT_ANY_GAP seconds, starts a new segment. Segments without
word times are returned unchanged. ``SUBTITLE_SPLIT_AT_PAUSES`` turns it on.
"""

import re

from modules.core import config_subtitles

_SENTENCE_END = re.compile(r"[.?!][\"')\]]*$")


def _breaks(words: list[dict]) -> list[int]:
    """Indexes of the words that start a new piece."""
    sentence_gap = config_subtitles.SUBTITLE_SPLIT_SENTENCE_GAP
    any_gap = config_subtitles.SUBTITLE_SPLIT_ANY_GAP
    out = []
    for index in range(1, len(words)):
        gap = float(words[index]["start"]) - float(words[index - 1]["end"])
        if gap >= any_gap or (gap >= sentence_gap and _SENTENCE_END.search(str(words[index - 1]["word"]).strip())):
            out.append(index)
    return out


def _piece(segment: dict, words: list[dict], first: bool, last: bool) -> dict:
    return {
        **segment,
        "start": segment["start"] if first else float(words[0]["start"]),
        "end": segment["end"] if last else float(words[-1]["end"]),
        "words": words,
        "text": "".join(str(word["word"]) for word in words).strip(),
    }


def _spoken(segment: dict) -> list[dict]:
    """The segment's words that have text."""
    return [word for word in segment.get("words") or [] if str(word.get("word") or "").strip()]


def _cuts(words: list[dict]) -> list[int]:
    """:func:`_breaks`, or none when a word has no usable time."""
    try:
        return _breaks(words)
    except (KeyError, TypeError, ValueError):
        return []


def split(segment: dict) -> list[dict]:
    """The segment, cut at its pauses; unchanged when it has no word times or no pause."""
    words = _spoken(segment)
    cuts = _cuts(words)
    if not cuts:
        return [segment]
    bounds = list(zip([0] + cuts, cuts + [len(words)]))
    last = len(bounds) - 1
    return [_piece(segment, words[a:b], i == 0, i == last) for i, (a, b) in enumerate(bounds)]
