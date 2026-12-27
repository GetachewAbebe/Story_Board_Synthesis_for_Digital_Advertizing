import json
from pathlib import Path

import pytest
from PIL import Image

from storyboard.assets import find_image, role_of
from storyboard.concept import ConceptError, load_concept, quoted_text
from storyboard.render import build_layers, render_html, render_storyboard

EXAMPLE = Path(__file__).parent.parent / "examples" / "concepts.json"


@pytest.fixture
def write(tmp_path):
    def _write(frames, **extra):
        path = tmp_path / "concepts.json"
        path.write_text(json.dumps([{"concept": "Test", "implementation": frames, **extra}]))
        return path
    return _write


def frame(next_frame=None, **extra):
    return {"description": "A frame", "next_frame": next_frame, **extra}


def test_example_loads_with_its_assets():
    concept = load_concept(EXAMPLE)
    assert [f.name for f in concept.frames] == ["frame_1", "frame_2", "frame_3"]
    assert "Countdown Timer" in concept.frames[0].assets


def test_frames_follow_links_not_file_order(write):
    path = write({"a": frame("c"), "b": frame("end-of-advertisement"), "c": frame("b")})
    assert [f.name for f in load_concept(path).frames] == ["a", "c", "b"]


@pytest.mark.parametrize("frames, message", [
    ({"a": frame("b"), "b": frame("a")}, "loop back"),
    ({"a": frame("missing")}, "does not exist"),
    ({"a": frame(), "b": frame()}, "No frame links to b"),
    ({}, "no frames"),
    ({"a": {"next_frame": None}}, "malformed"),
])
def test_bad_concepts_are_explained(write, frames, message):
    with pytest.raises(ConceptError, match=message):
        load_concept(write(frames))


@pytest.mark.parametrize("kwargs", [{"index": 9}, {"index": -1}, {"variant": 9}])
def test_out_of_range_choices(kwargs):
    with pytest.raises(ConceptError, match="does not exist"):
        load_concept(EXAMPLE, **kwargs)


@pytest.mark.parametrize("value", [None, "None"])
def test_missing_interaction_plays_on(write, value):
    assert load_concept(write({"a": frame(interaction_type=value)})).frames[0].interaction is None


@pytest.mark.parametrize("text, expected", [
    ("A 'Play Now' button", "Play Now"),
    ("The viewer's eye goes to 'Don't miss out' first", "Don't miss out"),
    ("The viewer's choice and the brand's logo", None),
])
def test_quoted_text(text, expected):
    assert quoted_text(text) == expected


@pytest.mark.parametrize("category, role", [
    ("Background Animation", "background"), ("Brand Logo", "logo"), ("CTA Text", "cta"),
    ("Swipe Indicator", "interaction"), ("Engagement Visual", "visual"), ("Tagline", "headline"),
    ("Product Image", "visual"), ("Voiceover", "audio"), ("Countdown Timer", "timer"),
])
def test_roles(category, role):
    assert role_of(category) == role


def test_frame_image_wins_over_shared_image(tmp_path):
    (tmp_path / "frame_1").mkdir()
    for path in (tmp_path / "logo.png", tmp_path / "frame_1" / "brand-logo.png"):
        path.touch()
    assert find_image(tmp_path, "frame_1", "Brand Logo").parent.name == "frame_1"
    assert find_image(tmp_path, "frame_2", "Brand Logo") == tmp_path / "logo.png"
    assert find_image(tmp_path, "frame_1", "CTA") is None


def test_one_button_per_frame(write):
    path = write({"a": frame()}, asset_suggestions=[{"a": {"CTA Text": "Says 'Buy'", "CTA Button": "A button"}}])
    assert [layer.text for layer in build_layers(load_concept(path).frames[0], None)] == ["Buy"]


def test_concept_text_is_escaped(write):
    assert "<script>" not in render_html(load_concept(write({"a": frame(duration="<script>")})))


@pytest.mark.parametrize("ad_format, size", [("FS", (640, 960)), ("MPU", (600, 500))])
def test_renders_frames_at_ad_size(tmp_path, ad_format, size):
    Image.new("RGB", (400, 300), (0, 128, 0)).save(tmp_path / "background.png")
    paths = render_storyboard(load_concept(EXAMPLE), tmp_path / "out", ad_format, assets=tmp_path)
    assert [p.name for p in paths] == ["storyboard.png", "frame_1.png", "frame_2.png", "frame_3.png"]
    first = Image.open(paths[1]).convert("RGB")
    assert first.size == size
    assert first.getpixel((10, size[1] // 2)) == (0, 128, 0)
