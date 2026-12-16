"""fw_word_starts: words asked for internally on the CPU for first-word segment starts, then taken off."""

from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import List, Optional

import pytest

from modules.inference.engines import fw_word_starts
from modules.inference.engines.faster_whisper_engine import FasterWhisperEngine


@dataclass
class Segment:
    """A faster-whisper segment."""

    start: float
    end: float
    text: str
    words: Optional[List[object]] = field(default=None)


@pytest.fixture(name="on")
def _on(monkeypatch):
    """FW_WORD_STARTS on."""
    monkeypatch.setattr(fw_word_starts, "FW_WORD_STARTS", True)


@pytest.mark.parametrize(
    ("enabled", "device", "asked", "turned_on"),
    [
        (False, "cpu", False, False),  # off by default: nothing changes
        (True, "cpu", False, True),  # the case it's for
        (True, "cuda", False, False),  # not on a GPU
        (True, "cpu", True, False),  # the request asked for words: they stay
    ],
)
def test_when_words_are_asked_for_internally(monkeypatch, enabled, device, asked, turned_on):
    """Only on the CPU, only when on, and only for a request that didn't ask for words itself."""
    monkeypatch.setattr(fw_word_starts, "FW_WORD_STARTS", enabled)
    params = {"word_timestamps": asked}
    assert fw_word_starts.request_words(device, params) is turned_on
    assert params["word_timestamps"] is (asked or turned_on)


def test_the_words_are_taken_off_and_the_times_kept():
    """Segments keep their (first-word) times; their words are gone."""
    info = SimpleNamespace(language="en")
    segments, out_info = fw_word_starts.without_words((iter([Segment(1.2, 2.0, "Hi.", ["w"])]), info))
    assert list(segments) == [Segment(1.2, 2.0, "Hi.", None)] and out_info is info


def test_the_engine_asks_for_words_on_the_cpu_and_returns_none(on):
    """Through FasterWhisperEngine.transcribe: faster-whisper is asked for words, the response has none."""
    seen = {}

    class Model:
        """Records the call; returns a segment with words."""

        def transcribe(self, audio, **params):
            """One segment that starts at its first word."""
            seen.update(params)
            return iter([Segment(1.2, 2.0, " Hi.", ["word"])]), SimpleNamespace(language="en", language_probability=0.99)

    engine = FasterWhisperEngine.__new__(FasterWhisperEngine)
    engine.model, engine.device = Model(), "cpu"
    segments, _ = engine.transcribe("/a.wav", language="en")
    assert seen["word_timestamps"] is True and [s.words for s in segments] == [None]


def test_a_request_for_words_still_gets_them(on):
    """word_timestamps=true from the caller: the words come back."""

    class Model:
        """Returns a segment with words."""

        def transcribe(self, audio, **params):
            """One segment with words."""
            return iter([Segment(1.2, 2.0, " Hi.", ["word"])]), SimpleNamespace(language="en", language_probability=0.99)

    engine = FasterWhisperEngine.__new__(FasterWhisperEngine)
    engine.model, engine.device = Model(), "cpu"
    segments, _ = engine.transcribe("/a.wav", language="en", word_timestamps=True)
    assert [s.words for s in segments] == [["word"]]
