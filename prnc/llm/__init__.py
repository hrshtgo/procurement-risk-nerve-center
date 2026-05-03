"""
LLM client factory and exports.
"""

from typing import Optional
from .base import LLMClient
from .gemini_client import GeminiClient


def create_client(api_key: str, model: Optional[str] = None) -> LLMClient:
    """
    Create a Gemini LLM client.

    Parameters
    ----------
    api_key : str
        Gemini API key.
    model : str, optional
        Override the default model name.

    Returns
    -------
    LLMClient
        A configured Gemini client ready to call ``generate()``.
    """
    return GeminiClient(api_key=api_key, model=model)


__all__ = [
    "LLMClient",
    "create_client",
    "GeminiClient",
]
