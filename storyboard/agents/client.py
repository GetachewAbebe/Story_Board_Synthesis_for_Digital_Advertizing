"""Connection to the local Ollama server."""
import os

from agent_framework_ollama import OllamaChatClient

# Reads images as well as text, and answers without a slow "thinking" phase
DEFAULT_MODEL = "qwen3-vl:4b-instruct"


def create_client(model: str | None = None) -> OllamaChatClient:
    """Connect to Ollama. OLLAMA_MODEL and OLLAMA_HOST override the defaults."""
    return OllamaChatClient(model=model or os.environ.get("OLLAMA_MODEL") or DEFAULT_MODEL)
