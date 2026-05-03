"""
Abstract base class for LLM providers.
"""

from abc import ABC, abstractmethod
from typing import Optional


class LLMClient(ABC):
    """Unified interface for calling LLM APIs."""

    def __init__(self, api_key: str, model: Optional[str] = None):
        self.api_key = api_key
        self.model = model

    @abstractmethod
    def generate(self, prompt: str, system_prompt: str = "") -> str:
        """Send a prompt to the LLM and return the text response."""
        ...

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Human-readable provider name."""
        ...
