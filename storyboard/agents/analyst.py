"""Analyst agent: summarises a concept's message, tone and story.

Usage: python -m storyboard.agents.analyst examples/concepts.json --concept 1
"""
import argparse
import asyncio
import sys
from pathlib import Path

from agent_framework import Agent
from agent_framework.exceptions import ChatClientException
from agent_framework_ollama import OllamaChatClient
from pydantic import BaseModel, Field, ValidationError

from storyboard.agents.client import create_client
from storyboard.concept import Concept, ConceptError, load_concept

INSTRUCTIONS = """You are a creative strategist reviewing concepts for interactive mobile ads.
Use only what the concept says. Do not invent products, offers or claims.
Write plainly, in short sentences."""


class ConceptSummary(BaseModel):
    summary: str = Field(description="What the ad shows and asks the user to do, in at most three sentences")
    narrative: str = Field(description="How the story develops from the first frame to the last, in one or two sentences")
    tone: str = Field(description="The tone of the ad, in one to three words")
    key_phrases: list[str] = Field(description="Three to six phrases copied word for word from the concept")


def build_prompt(concept: Concept) -> str:
    lines = [f"Concept: {concept.name}", f"Purpose: {concept.explanation}"]
    for number, frame in enumerate(concept.frames, 1):
        lines.append(f"\nFrame {number} ({frame.duration or 'no set length'}): {frame.description}")
        lines += [f"- {category}: {description}" for category, description in frame.assets.items()]
        lines.append(f"- User action: {frame.interaction or 'none, plays on'}")
    return "\n".join(lines)


async def summarize_concept(concept: Concept, client: OllamaChatClient) -> ConceptSummary:
    """Ask the model for a summary, dropping any key phrase it did not take from the concept."""
    prompt = build_prompt(concept)
    agent = Agent(client, INSTRUCTIONS, name="analyst")
    response = await agent.run(
        prompt, options={"response_format": ConceptSummary, "temperature": 0.2, "num_ctx": 8192}
    )
    summary = response.value
    source = prompt.casefold()
    summary.key_phrases = [phrase for phrase in summary.key_phrases if phrase.casefold() in source]
    return summary


async def _run(concept: Concept, model: str | None) -> ConceptSummary:
    async with create_client(model) as client:
        return await summarize_concept(concept, client)


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarise an ad concept with a local model.")
    parser.add_argument("concepts", type=Path, help="concepts JSON file")
    parser.add_argument("--concept", type=int, default=0, help="which concept, counting from 0")
    parser.add_argument("--variant", type=int, default=0, help="which set of suggested assets, counting from 0")
    parser.add_argument("--model", help="Ollama model name")
    args = parser.parse_args()
    try:
        concept = load_concept(args.concepts, args.concept, args.variant)
    except (ConceptError, OSError, ValueError) as error:
        parser.error(str(error))
    try:
        print(asyncio.run(_run(concept, args.model)).model_dump_json(indent=2))
    except ChatClientException as error:
        sys.exit(f"{error}\nCheck that Ollama is running and the model is downloaded (see the README).")
    except ValidationError as error:
        sys.exit(f"The model's answer did not have the expected form: {error}")


if __name__ == "__main__":
    main()
