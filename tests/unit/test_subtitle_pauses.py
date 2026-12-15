"""modules/core/subtitle_pauses.py: word-timed segments split at pauses (prototype switch)."""

import pytest

from modules.core import config_subtitles, subtitle_layout, subtitle_pauses


def _word(word, start, end):
    return {"word": word, "start": start, "end": end}


SEGMENT = {
    "start": 10.0,
    "end": 16.0,
    "text": "Where are you? Shoot! Radiator Springs.",
    "words": [
        _word(" Where", 10.0, 10.3),
        _word(" are", 10.3, 10.5),
        _word(" you?", 10.5, 10.9),
        _word(" Shoot!", 11.4, 11.8),
        _word(" Radiator", 13.0, 13.5),
        _word(" Springs.", 13.5, 14.0),
    ],
}


@pytest.fixture(autouse=True)
def _gaps(monkeypatch):
    monkeypatch.setattr(config_subtitles, "SUBTITLE_SPLIT_SENTENCE_GAP", 0.3)
    monkeypatch.setattr(config_subtitles, "SUBTITLE_SPLIT_ANY_GAP", 1.0)


def test_splits_after_a_sentence_end_with_a_pause_and_at_a_long_pause():
    """A sentence end followed by 0.3 s, and any 1 s gap, start a new piece; the ends keep the segment's times."""
    pieces = subtitle_pauses.split(SEGMENT)
    assert [p["text"] for p in pieces] == ["Where are you?", "Shoot!", "Radiator Springs."]
    assert (pieces[0]["start"], pieces[-1]["end"]) == (10.0, 16.0)
    assert (pieces[1]["start"], pieces[1]["end"]) == (11.4, 11.8)


def test_no_pause_or_no_words_leaves_the_segment_alone():
    """A segment without word times, or without a qualifying pause, comes back as it was."""
    no_words = {"start": 0.0, "end": 2.0, "text": "Hello. There."}
    assert subtitle_pauses.split(no_words) == [no_words]
    tight = {**SEGMENT, "words": [_word(" Hi.", 0.0, 0.2), _word(" There", 0.25, 0.5)]}
    assert subtitle_pauses.split(tight) == [tight]


def test_bad_word_times_leave_the_segment_alone():
    """Words without usable times don't raise; the segment stays whole."""
    bad = {**SEGMENT, "words": [_word(" Hi.", 0.0, None), {"word": " there"}]}
    assert subtitle_pauses.split(bad) == [bad]


def test_layout_splits_only_when_switched_on(monkeypatch):
    """The layout applies the split only with SUBTITLE_SPLIT_AT_PAUSES on."""
    monkeypatch.setattr(config_subtitles, "SUBTITLE_SPLIT_AT_PAUSES", False)
    assert len(subtitle_layout.lay_out([dict(SEGMENT)], max_line_width=42, max_lines=2)) == 1
    monkeypatch.setattr(config_subtitles, "SUBTITLE_SPLIT_AT_PAUSES", True)
    cues = subtitle_layout.lay_out([dict(SEGMENT)], max_line_width=42, max_lines=2)
    assert [c["text"] for c in cues][-1] == "Radiator Springs."
