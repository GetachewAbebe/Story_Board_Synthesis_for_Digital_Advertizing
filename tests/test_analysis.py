import shutil

import pytest
from PIL import Image

from storyboard import editing
from storyboard.analysis import colors, dimensions, ocr


def test_dimensions(make):
    assert dimensions.get_image_dimensions(make("a.png", (320, 480), "red")) == (320, 480)


def test_dominant_colors_reports_real_colors(tmp_path):
    image = Image.new("RGB", (300, 300), (255, 0, 0))
    image.paste((0, 0, 255), (0, 0, 75, 300))
    image.save(tmp_path / "a.png")
    result = colors.extract_dominant_colors(str(tmp_path / "a.png"))
    assert dict(result) == pytest.approx({(255, 0, 0): 0.75, (0, 0, 255): 0.25})


def test_plot_dominant_colors_draws_real_colors(make, monkeypatch):
    plt = colors.plt
    plt.switch_backend("Agg")
    monkeypatch.setattr(plt, "show", lambda: None)
    colors.plot_dominant_colors(colors.extract_dominant_colors(make("a.png", (10, 10), "red")))
    assert plt.gca().patches[0].get_facecolor() == (1, 0, 0, 1)
    plt.close("all")


@pytest.mark.skipif(shutil.which("tesseract") is None, reason="tesseract is not installed")
def test_ocr_reads_text(make):
    path = make("a.png", (400, 100), "white")
    editing.add_text_to_image(path, "PLAY NOW", text_color=(0, 0, 0), font_size=48, position=(40, 20))
    assert "PLAY NOW" in " ".join(ocr.extract_text_on_image(path))
