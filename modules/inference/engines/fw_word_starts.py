"""Cue starts from first words on FASTER-WHISPER's CPU path (``FW_WORD_STARTS``, off by default).

faster-whisper starts and ends a segment at its first and last word when it returns words, and
otherwise at its timestamp tokens, which run early when the VAD pads the speech it hands the
decoder. With ``FW_WORD_STARTS`` on, a request on the CPU that didn't ask for words gets them
internally, so its segments start at their first word, and the words are taken off again
before the segments go on: the response has the shape the request asked for.

Measured on the five CPU titles (docs/TUNING.md, "Cue starts from first words"): with
``VAD_SPEECH_PAD_MS=1200`` it brings starts within 0.2 s from 41.8% back to 48.1% (50.0% at
the default pad), keeps 30 more spoken lines and halves the lines in silence. Off on GPUs,
whose engines time their words differently; a request that asked for words is left as it is.
"""

from __future__ import annotations

import dataclasses
import os
from typing import Any, Iterable, Iterator

#: Ask for words internally on the CPU, for cue starts at the first word (``true``). Off by default.
FW_WORD_STARTS = os.environ.get("FW_WORD_STARTS", "false").strip().lower() in ("1", "true", "yes", "on")


def request_words(device: Any, params: dict) -> bool:
    """Turn word timestamps on in ``params`` when this applies; whether it did (the words then go)."""
    if not FW_WORD_STARTS or params.get("word_timestamps") or str(device).lower() != "cpu":
        return False
    params["word_timestamps"] = True
    return True


def without_words(result: tuple) -> tuple:
    """The engine's ``(segments, info)`` with each segment's words taken off, streamed."""
    segments, info = result
    return _stripped(segments), info


def _stripped(segments: Iterable[Any]) -> Iterator[Any]:
    for segment in segments:
        yield dataclasses.replace(segment, words=None)
