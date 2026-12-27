import pytest
from PIL import Image, ImageChops

from storyboard import editing


def test_resize_keeps_proportions(make, tmp_path):
    out = str(tmp_path / "out.png")
    assert editing.resize_image(make("a.png", (200, 100), "red"), 50, 50, out) == out
    assert Image.open(out).size == (50, 25)


def test_resize_rejects_non_positive_size(make, tmp_path):
    with pytest.raises(ValueError):
        editing.resize_image(make("a.png", (10, 10), "red"), 0, 50, str(tmp_path / "out.png"))


@pytest.mark.parametrize("extension", ["png", "jpg"])
def test_add_text_with_default_font(make, extension):
    path = make(f"a.{extension}", (200, 60), "black")
    editing.add_text_to_image(path, "Play Now")
    assert Image.open(path).convert("L").getextrema()[1] > 200


def test_bold_text_differs_from_normal(make):
    normal, bold = make("n.png", (200, 60), "black"), make("b.png", (200, 60), "black")
    editing.add_text_to_image(normal, "Play")
    editing.add_text_to_image(bold, "Play", font_weight="bold")
    assert ImageChops.difference(Image.open(normal).convert("RGB"), Image.open(bold).convert("RGB")).getbbox()
