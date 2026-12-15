"""intel_redecode._loop_better: a loop re-decode that loops again is rejected (S01E05 at the defaults, dev01 CPU)."""

from types import SimpleNamespace

import pytest

from modules.inference.engines import intel_redecode

SORRY = SimpleNamespace(text=" I'm sorry.")
HOLD = SimpleNamespace(text=" I was just trying to get a hold of you.")


@pytest.mark.parametrize(("times", "accepted"), [(7, False), (4, False), (3, True)])
def test_a_28_segment_loop_replaced_by_a_repeated_pair(times, accepted):
    """The S01E05 shape: 28 x "I'm sorry." became the pair x 7, which passed the old halving test and was collapsed."""
    assert intel_redecode._loop_better([SORRY, HOLD] * times, [SORRY] * 28) is accepted


def test_a_short_loop_allows_fewer_repeats():
    """A 6-segment loop: at most 2 repeats of one line (6 // 2), below the cap of 3."""
    assert intel_redecode._loop_better([SORRY, HOLD] * 2, [SORRY] * 6) is True
    assert intel_redecode._loop_better([SORRY, HOLD] * 3, [SORRY] * 6) is False
