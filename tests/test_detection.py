import numpy as np
import pytest
from PIL import Image

from storyboard.analysis import detection, image
from storyboard.analysis.detection import decode, describe_position, flatten


def raw_output(*detections):
    """Build model output from (class id, logit, normalised centre box) tuples."""
    logits = np.full((len(detections), 91), -10.0)
    for row, (label, score, _) in enumerate(detections):
        logits[row, label] = score
    return logits, np.array([box for _, _, box in detections])


def test_decode_scales_sorts_and_filters():
    output = raw_output(
        (3, 1.0, (0.25, 0.5, 0.5, 1.0)),
        (1, 3.0, (0.75, 0.5, 0.2, 0.4)),
        (44, -1.0, (0.5, 0.5, 0.1, 0.1)),  # below the threshold
        (12, 5.0, (0.5, 0.5, 0.1, 0.1)),  # id 12 is unused in COCO
    )
    person, car = decode(*output, size=(200, 100), threshold=0.5)
    assert (person.label, person.box, person.position) == ("person", (130, 30, 170, 70), "right")
    assert (car.label, car.box) == ("car", (0, 0, 100, 100))


@pytest.mark.parametrize("box, expected", [
    ((0, 0, 10, 10), "top left"), ((45, 45, 55, 55), "center"),
    ((45, 90, 55, 100), "bottom"), ((90, 45, 100, 55), "right"),
])
def test_position(box, expected):
    assert describe_position(box, (100, 100)) == expected


def test_transparent_areas_become_white():
    assert flatten(Image.new("RGBA", (2, 2), (0, 0, 0, 0))).getpixel((0, 0)) == (255, 255, 255)


def test_image_summary(make, monkeypatch):
    monkeypatch.setattr(image, "detect_objects", lambda path: [])
    result = image.analyze_image(make("a.png", (320, 480), "red"))
    assert (result.width, result.height, result.colors) == (320, 480, {"#ff0000": 1.0})


def test_unreadable_image_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="Cannot read"):
        image.analyze_image(tmp_path / "missing.png")


@pytest.mark.model
def test_model_finds_the_car():
    """Runs the real model on the car in the sample screenshot (downloads 29 MB once)."""
    objects = detection.detect_objects("screenshots/composed_image_alignment.png")
    cars = [found for found in objects if found.label == "car"]
    assert any(abs(car.box[0] - 350) < 15 and abs(car.box[2] - 448) < 15 for car in cars)
