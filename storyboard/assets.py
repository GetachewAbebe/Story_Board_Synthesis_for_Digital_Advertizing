"""Decide what each suggested asset is for, and find its image file."""
import re
from pathlib import Path

IMAGE_TYPES = (".png", ".jpg", ".jpeg", ".webp")

# Checked in order: the first matching keyword decides the role.
# Categories come from the dataset, e.g. "CTA Text", "Brand Logo", "Swipe Indicator".
ROLE_KEYWORDS = [
    ("audio", ("voiceover", "sound", "music", "audio")),
    ("cta", ("cta", "call to action", "call-to-action")),
    ("logo", ("logo",)),
    ("timer", ("timer", "countdown")),
    ("background", ("background", "video", "scene", "animation")),
    ("visual", ("visual", "product", "character")),
    ("interaction", ("interact", "indicator", "swipe", "tap", "prompt", "button", "engagement")),
    ("headline", ("text", "tagline", "headline", "copy", "title", "offer")),
]


def role_of(category: str) -> str:
    """Map a free-form asset category to a role in the layout."""
    category = category.lower()
    for role, keywords in ROLE_KEYWORDS:
        if any(re.search(rf"\b{re.escape(keyword)}", category) for keyword in keywords):
            return role
    return "visual"


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def find_image(folder: Path | None, frame: str, category: str) -> Path | None:
    """Find the image for an asset, preferring one made for this frame.

    Looks for <folder>/<frame>/<category>.*, then <folder>/<category>.*, then the
    same two places by role, so one logo.png can serve every frame.
    """
    if folder is None:
        return None
    for name in (slug(category), role_of(category)):
        for place in (folder / frame, folder):
            for extension in IMAGE_TYPES:
                path = place / f"{name}{extension}"
                if path.is_file():
                    return path
    return None
