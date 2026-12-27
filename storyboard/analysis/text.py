"""Read a concept's story: its ad copy, timing, gestures and inconsistencies.

These are facts taken directly from the concept data, with no language model.
"""
import re

from pydantic import BaseModel

from storyboard.assets import role_of
from storyboard.concept import Concept, Frame, all_quoted_text


class FrameStory(BaseModel):
    name: str
    copy_text: list[str]  # quoted ad copy, from the description and the assets
    gesture: str | None
    seconds: float | None


class ConceptAnalysis(BaseModel):
    frames: list[FrameStory]
    total_seconds: float | None  # None when any frame has no readable duration
    issues: list[str]


def parse_seconds(duration: str | None) -> float | None:
    """Read durations such as "5 seconds". A range such as "5-7 seconds" gives the longer time."""
    match = re.search(r"(\d+(?:\.\d+)?)\s*(?:s\b|secs?\b|seconds?\b)", duration or "", re.IGNORECASE)
    return float(match.group(1)) if match else None


def _frame_copy(frame: Frame) -> tuple[list[str], list[str]]:
    in_assets = [text for description in frame.assets.values() for text in all_quoted_text(description)]
    return all_quoted_text(frame.description), in_assets


def find_issues(concept: Concept) -> list[str]:
    """List places where the concept contradicts itself or leaves the user stuck."""
    issues = []
    for frame in concept.frames:
        in_description, in_assets = _frame_copy(frame)
        known = {text.casefold() for text in in_assets}
        for text in in_description:
            if frame.assets and text.casefold() not in known:
                issues.append(f"{frame.name}: the description says '{text}' but no suggested asset does.")
        if not frame.assets:
            issues.append(f"{frame.name}: no suggested assets.")
    last = concept.frames[-1]
    if last.assets and not any(role_of(category) == "cta" for category in last.assets):
        issues.append(f"{last.name}: the ad ends without a call to action.")
    return issues


def analyze_concept(concept: Concept) -> ConceptAnalysis:
    frames = []
    for frame in concept.frames:
        in_description, in_assets = _frame_copy(frame)
        frames.append(FrameStory(
            name=frame.name,
            copy_text=list(dict.fromkeys(in_description + in_assets)),
            gesture=frame.interaction,
            seconds=parse_seconds(frame.duration),
        ))
    seconds = [frame.seconds for frame in frames]
    return ConceptAnalysis(
        frames=frames,
        total_seconds=None if None in seconds else sum(seconds),
        issues=find_issues(concept),
    )
