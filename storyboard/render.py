"""Render ad frames and the storyboard sheet from HTML templates."""
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from jinja2 import Environment, PackageLoader, StrictUndefined
from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import sync_playwright

from storyboard.assets import find_image, role_of
from storyboard.concept import Concept, Frame, quoted_text

# Ad formats named in the challenge brief, in CSS pixels
FORMATS = {"FS": (320, 480), "MPU": (300, 250)}
SCALE = 2  # Output pixels per CSS pixel, for sharp text


@dataclass
class Layer:
    role: str
    category: str
    description: str
    text: str | None
    image: str | None


def build_layers(frame: Frame, assets: Path | None) -> list[Layer]:
    """Turn a frame's suggested assets into layers for the template."""
    layers = []
    for category, description in frame.assets.items():
        image = find_image(assets, frame.name, category)
        layers.append(Layer(
            role=role_of(category),
            category=category,
            description=description,
            text=quoted_text(description),
            image=image.resolve().as_uri() if image else None,
        ))
    # "CTA Text" and "CTA Button" describe one button, so keep the most complete one
    ctas = [layer for layer in layers if layer.role == "cta"]
    if ctas:
        best = max(ctas, key=lambda layer: (layer.image is not None, layer.text is not None))
        layers = [layer for layer in layers if layer.role != "cta" or layer is best]
    return layers


@contextmanager
def _browser():
    """Open installed Chrome, or Playwright's own Chromium when Chrome is missing."""
    with sync_playwright() as playwright:
        try:
            browser = playwright.chromium.launch(channel="chrome")
        except PlaywrightError:
            browser = playwright.chromium.launch()
        try:
            yield browser
        finally:
            browser.close()


def render_html(concept: Concept, ad_format: str = "FS", assets: Path | None = None, brand: str = "#2446c8") -> str:
    env = Environment(
        loader=PackageLoader("storyboard"), autoescape=True, undefined=StrictUndefined,
        trim_blocks=True, lstrip_blocks=True,
    )
    width, height = FORMATS[ad_format]
    return env.get_template("storyboard.html").render(
        concept=concept,
        frames=[(frame, build_layers(frame, assets)) for frame in concept.frames],
        ad_format=ad_format, width=width, height=height, brand=brand,
    )


def render_storyboard(concept: Concept, output: Path, ad_format: str = "FS",
                      assets: Path | None = None, brand: str = "#2446c8") -> list[Path]:
    """Write storyboard.html, storyboard.png and one PNG per frame. Returns the PNG paths."""
    output.mkdir(parents=True, exist_ok=True)
    page_file = output / "storyboard.html"
    page_file.write_text(render_html(concept, ad_format, assets, brand), encoding="utf-8")

    images = [output / "storyboard.png"]
    with _browser() as browser:
        page = browser.new_page(device_scale_factor=SCALE)
        page.goto(page_file.resolve().as_uri())
        page.locator(".sheet").screenshot(path=images[0])
        for frame, ad in zip(concept.frames, page.locator(".ad").all()):
            images.append(output / f"{frame.name}.png")
            ad.screenshot(path=images[-1])
    return images
