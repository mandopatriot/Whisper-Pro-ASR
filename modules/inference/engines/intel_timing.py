"""Segment timing on INTEL-WHISPER: the VAD mask the model hears, and timestamp correction.

The engine silences audio outside VAD speech before decoding. With a hard zero mask and a
500 ms pad, the step from digital silence to sound at the pad edge is heard as speech
starting, so a segment after a pause starts about 0.5 s early.

VAD runs once, unpadded, and the pad is applied here with faster-whisper's own rule (a gap
shorter than twice the pad is split at its midpoint). Checked on a full film: the regions,
and therefore the mask, are identical to asking Silero for the padded regions directly, so
keeping the unpadded edges costs nothing and changes no decode.
"""

import dataclasses
import json
import logging
import math
import os
import time
from typing import Any, Iterable, Iterator, List

import numpy as np

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000


def pad_regions(unpadded: List[dict], pad_ms: float, audio_sec: float) -> List[dict]:
    """faster-whisper's padding loop, applied to unpadded regions (seconds in, seconds out)."""
    pad = SAMPLE_RATE * pad_ms / 1000
    total = int(round(audio_sec * SAMPLE_RATE))
    spans = [{"start": int(round(r["start"] * SAMPLE_RATE)), "end": int(round(r["end"] * SAMPLE_RATE))} for r in unpadded]
    for i, span in enumerate(spans):
        if i == 0:
            span["start"] = int(max(0, span["start"] - pad))
        if i == len(spans) - 1:
            span["end"] = int(min(total, span["end"] + pad))
            continue
        _pad_pair(span, spans[i + 1], pad, total)
    return [{"start": round(s["start"] / SAMPLE_RATE, 3), "end": round(s["end"] / SAMPLE_RATE, 3)} for s in spans]


def _pad_pair(span: dict, following: dict, pad: float, total: int) -> None:
    gap = following["start"] - span["end"]
    if gap < 2 * pad:
        span["end"] += int(gap // 2)
        following["start"] = int(max(0, following["start"] - gap // 2))
        return
    span["end"] = int(min(total, span["end"] + pad))
    following["start"] = int(max(0, following["start"] - pad))


def _samples(seconds: float) -> int:
    return int(seconds * SAMPLE_RATE)


def build_gain(length: int, unpadded: List[dict], padded: List[dict], *, mode: str, fade_ms: float, floor_db: float) -> np.ndarray:
    """Per-sample gain: 1 in speech, 0 (or a floor) outside, with the edge shape ``mode`` asks for."""
    floor = 10 ** (floor_db / 20) if mode == "attenuate" else 0.0
    gain = np.full(length, floor, dtype=np.float32)
    for region in padded:
        gain[_samples(region["start"]) : _samples(region["end"])] = 1.0
    if mode == "fade":
        _fade_pad_zones(gain, unpadded, padded)
    elif mode == "attenuate":
        _ramp_outside(gain, padded, floor, _samples(fade_ms / 1000))
    return gain


def _cosine(n: int) -> np.ndarray:
    return (0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, n, endpoint=False))).astype(np.float32)


def _fade_pad_zones(gain: np.ndarray, unpadded: List[dict], padded: List[dict]) -> None:
    """Raised cosine across each pad zone: 0 at the padded edge, 1 at the detector's edge."""
    for raw, pad in zip(unpadded, padded):
        lead = slice(_samples(pad["start"]), _samples(raw["start"]))
        tail = slice(_samples(raw["end"]), _samples(pad["end"]))
        n_lead, n_tail = lead.stop - lead.start, tail.stop - tail.start
        if n_lead > 0:
            gain[lead] *= _cosine(n_lead)
        if n_tail > 0:
            gain[tail] *= _cosine(n_tail)[::-1]


def _ramp_outside(gain: np.ndarray, padded: List[dict], floor: float, n: int) -> None:
    """Ramp from the floor to 1 over ``n`` samples just outside each padded edge."""
    if n <= 0:
        return
    ramp = floor + (1.0 - floor) * _cosine(n)
    for region in padded:
        start, end = _samples(region["start"]), _samples(region["end"])
        lo = max(0, start - n)
        gain[lo:start] = np.maximum(gain[lo:start], ramp[n - (start - lo) :])
        hi = min(len(gain), end + n)
        gain[end:hi] = np.maximum(gain[end:hi], ramp[::-1][: hi - end])


def chunk_has_speech(padded: List[dict], start: float, end: float) -> bool:
    """Whether any padded speech overlaps [start, end): the skip test, independent of the mask shape."""
    return any(r["end"] > start and r["start"] < end for r in padded)


def correct_segments(segments: Iterable[Any], unpadded: List[dict], padded: List[dict], lead_sec: float, *, scope: str = "pad", ends: bool = True) -> Iterator[Any]:
    """Move edges that sit in a pad zone onto the detector's own speech edge, less ``lead_sec``.

    A start inside a leading pad zone, earlier than the detector's speech start minus the lead,
    moves to that point; an end inside a trailing pad zone, later than the speech end plus the
    lead, moves back to it. An edge in speech or in silence is left alone, and a correction that
    would leave the segment shorter than 0.1 s is skipped.
    """
    zones = list(zip(unpadded, padded))
    for segment in segments:
        yield _corrected(segment, zones, lead_sec, scope, ends)


def _corrected(segment: Any, zones: list, lead_sec: float, scope: str = "pad", ends: bool = True) -> Any:
    start, end = float(segment.start), float(segment.end)
    if scope == "silence":
        new_start = _start_out_of_speech(start, end, zones, lead_sec)
        new_end = _end_out_of_speech(end, new_start, zones, lead_sec) if ends else end
    else:
        new_start = _start_in_lead_zone(start, zones, lead_sec)
        new_end = _end_in_tail_zone(end, zones, lead_sec) if ends else end
    if new_end - new_start < 0.1:
        return segment
    if new_start == start and new_end == end:
        return segment
    words = _edge_words(getattr(segment, "words", None), new_start, new_end)
    return _replace(segment, start=round(new_start, 3), end=round(new_end, 3), words=words)


def _start_in_lead_zone(start: float, zones: list, lead_sec: float) -> float:
    for raw, pad in zones:
        target = raw["start"] - lead_sec
        if pad["start"] - 0.02 <= start < target:
            return target
    return start


def _end_in_tail_zone(end: float, zones: list, lead_sec: float) -> float:
    for raw, pad in zones:
        target = raw["end"] + lead_sec
        if target < end <= pad["end"] + 0.02:
            return target
    return end


def _start_out_of_speech(start: float, end: float, zones: list, lead_sec: float) -> float:
    """EXPERIMENT (TS): a start anywhere the detector heard no speech moves to the next speech start."""
    for raw, _ in zones:
        if raw["start"] <= start < raw["end"]:
            return start
        if raw["start"] > start:
            target = max(start, raw["start"] - lead_sec)
            return target if target < end - 0.1 else start
    return start


def _end_out_of_speech(end: float, start: float, zones: list, lead_sec: float) -> float:
    """EXPERIMENT (TS): an end anywhere the detector heard no speech moves back to the last speech end."""
    previous = None
    for raw, _ in zones:
        if raw["start"] < end <= raw["end"]:
            return end
        if raw["start"] >= end:
            break
        previous = raw
    if previous is None:
        return end
    target = min(end, previous["end"] + lead_sec)
    return target if target > start + 0.1 else end


def _edge_words(words: Any, start: float, end: float) -> Any:
    """Keep the first and last words inside a corrected segment (clamped, never reordered)."""
    if not words:
        return words
    out = list(words)
    first, last = out[0], out[-1]
    if first.start < start < first.end:
        out[0] = _replace(first, start=round(start, 3))
    if last.start < end < last.end:
        out[-1] = _replace(out[-1], end=round(end, 3))
    return out


def _replace(obj: Any, **changes: Any) -> Any:
    if dataclasses.is_dataclass(obj):
        fields = {f.name for f in dataclasses.fields(obj)}
        return dataclasses.replace(obj, **{k: v for k, v in changes.items() if k in fields})
    clone = type(obj)(**vars(obj)) if hasattr(obj, "__dict__") else obj
    for key, value in changes.items():
        if key != "words" or hasattr(clone, "words"):
            setattr(clone, key, value)
    return clone


def dump_regions(directory: str, unpadded: List[dict], padded: List[dict]) -> None:
    """EXPERIMENT ONLY: write a request's VAD regions so timing can be replayed offline."""
    if not directory:
        return
    try:
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, f"vad-{time.strftime('%Y%m%dT%H%M%S')}-{len(unpadded)}.json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump({"pad0": unpadded, "padded": padded}, handle)
    except OSError as e:
        logger.warning("[Intel] Could not dump VAD regions: %s", e)
