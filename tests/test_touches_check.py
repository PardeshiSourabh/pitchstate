"""The rule that decides whether the labels agree with a touch. The labels have gaps, and a gap must not count as a mistake or as a success."""
import pytest
from eval.touches_check import verdict
A, B, C = 0, 1, 2; who = lambda p: dict(a=A, b=B, c=C).get(p, -1)
PLAY = [[100, "a", {"play"}], [130, "b", {"receive"}], [160, "b", {"play"}], [190, "c", {"receive"}], [700, "a", {"play"}], [720, "x", {"receive"}]]
@pytest.mark.parametrize("frame, body, says", [
    (131, B, True), (131, C, False),                       # the labels name somebody at that moment
    (145, B, True), (145, A, False),                       # between two moments of one player, who must have had it all along
    (110, B, True), (110, C, False),                       # a reception labelled a little late
    (400, C, None), (50, A, None), (900, A, None),         # nothing labelled for a long time, or nothing before or after
    (715, C, None)])                                       # they name somebody who could not be found in the picture
def test_what_the_labels_say(frame, body, says): assert verdict(frame, body, PLAY, who) is says
def test_a_reception_that_was_never_labelled():
    """The player's own pass comes next, but no reception. They must have received it. If a reception is labelled that much later, the ball was not theirs yet."""
    assert verdict(115, B, [[100, "a", {"play"}], [190, "b", {"play"}]], who) is True and verdict(115, B, [[100, "a", {"play"}], [190, "b", {"receive"}]], who) is False
