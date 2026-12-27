"""Everything known about one image, in a form agents can read as JSON."""
from pathlib import Path

from pydantic import BaseModel

from storyboard.analysis.colors import extract_dominant_colors
from storyboard.analysis.detection import DetectedObject, detect_objects
from storyboard.analysis.dimensions import get_image_dimensions
from storyboard.analysis.ocr import extract_text_on_image


class ImageAnalysis(BaseModel):
    width: int
    height: int
    colors: dict[str, float]  # hex colour to share of the image
    text: list[str]
    objects: list[DetectedObject]


def analyze_image(path: str | Path) -> ImageAnalysis:
    path = str(path)
    width, height = get_image_dimensions(path)
    if width is None:
        raise ValueError(f"Cannot read image {path}")
    colors = extract_dominant_colors(path)
    return ImageAnalysis(
        width=width, height=height,
        colors={"#%02x%02x%02x" % rgb: round(float(share), 3) for rgb, share in colors.items()},
        text=extract_text_on_image(path),
        objects=detect_objects(path),
    )
