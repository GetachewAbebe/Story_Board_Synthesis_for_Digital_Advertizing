"""Read ad concepts from the challenge JSON and put their frames in story order."""
import json
import re
from pathlib import Path

from pydantic import BaseModel, ValidationError

END = "end-of-advertisement"

# Text in single quotes, allowing apostrophes inside words ('Don't miss out')
QUOTED = re.compile(r"(?<!\w)'((?:[^']|(?<=\w)'(?=\w))+)'(?!\w)")


class ConceptError(ValueError):
    """The concept data cannot be turned into a storyboard."""


class Frame(BaseModel):
    description: str
    interaction_type: str | None = None
    next_frame: str | None = None
    duration: str | None = None
    name: str = ""
    assets: dict[str, str] = {}

    @property
    def interaction(self) -> str | None:
        """The user's gesture, or None when the frame advances by itself."""
        if not self.interaction_type or self.interaction_type.lower() == "none":
            return None
        return self.interaction_type


class Concept(BaseModel):
    name: str
    explanation: str
    frames: list[Frame]


def all_quoted_text(description: str) -> list[str]:
    """Return every piece of ad copy quoted in a description."""
    return [text.strip() for text in QUOTED.findall(description)]


def quoted_text(description: str) -> str | None:
    """Return the first piece of ad copy quoted in a description."""
    return next(iter(all_quoted_text(description)), None)


def _story_order(frames: dict[str, Frame]) -> list[Frame]:
    """Follow next_frame links from the first frame."""
    name, ordered = next(iter(frames)), []
    while name and name != END:
        if name not in frames:
            raise ConceptError(f"{ordered[-1].name} links to {name}, which does not exist.")
        if frames[name] in ordered:
            raise ConceptError(f"The frames loop back to {name}.")
        ordered.append(frames[name])
        name = frames[name].next_frame
    unreachable = [name for name, frame in frames.items() if frame not in ordered]
    if unreachable:
        raise ConceptError(f"No frame links to {', '.join(unreachable)}.")
    return ordered


def load_concept(path: Path, index: int = 0, variant: int = 0) -> Concept:
    """Load one concept, with one of its sets of suggested assets.

    Only the chosen concept is checked, so a malformed entry does not block the others.
    """
    concepts = json.loads(Path(path).read_text(encoding="utf-8"))
    if not 0 <= index < len(concepts):
        raise ConceptError(f"Concept {index} does not exist; the file has {len(concepts)}, numbered from 0.")
    raw = concepts[index]
    suggestions = raw.get("asset_suggestions") or [{}]
    if not 0 <= variant < len(suggestions):
        raise ConceptError(f"Variant {variant} does not exist; this concept has {len(suggestions)}, numbered from 0.")

    try:
        frames = {}
        for name, data in raw["implementation"].items():
            assets = suggestions[variant].get(name)
            frames[name] = Frame.model_validate(
                {**data, "name": name, "assets": assets if isinstance(assets, dict) else {}}
            )
        if not frames:
            raise ConceptError(f"Concept {index} has no frames.")
        return Concept(name=raw["concept"], explanation=raw.get("explanation") or "", frames=_story_order(frames))
    except KeyError as error:
        raise ConceptError(f"Concept {index} has no {error} field.") from error
    except ValidationError as error:
        raise ConceptError(f"Concept {index} is malformed: {error}") from error
