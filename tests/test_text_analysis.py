import pytest

from storyboard.analysis.text import analyze_concept, parse_seconds
from storyboard.concept import Concept, Frame, load_concept

EXAMPLE = "examples/concepts.json"


def concept(*frames):
    return Concept(name="Test", explanation="", frames=frames)


def test_example_story():
    result = analyze_concept(load_concept(EXAMPLE))
    assert result.total_seconds == 20
    assert [f.gesture for f in result.frames] == ["Tap", "Swipe", "Tap"]
    assert result.frames[2].copy_text == ["Play Now"]
    assert result.issues == []


def test_finds_button_text_that_does_not_match():
    issues = analyze_concept(load_concept(EXAMPLE, index=1)).issues
    assert len(issues) == 2
    assert "'Start Tour'" in issues[0] and "'Join the City'" in issues[1]


def test_reports_missing_assets_and_call_to_action():
    result = analyze_concept(concept(
        Frame(name="a", description="x", duration="5 seconds"),
        Frame(name="b", description="x", assets={"Logo": "A logo"}),
    ))
    assert result.issues == ["a: no suggested assets.", "b: the ad ends without a call to action."]
    assert result.total_seconds is None


@pytest.mark.parametrize("text, seconds", [
    ("5 seconds", 5), ("1 second", 1), ("2.5s", 2.5), ("5-7 seconds", 7), ("Until tapped", None), (None, None),
])
def test_parse_seconds(text, seconds):
    assert parse_seconds(text) == seconds
