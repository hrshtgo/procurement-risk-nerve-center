"""
Google (Gemini) LLM client.
"""

import time
from typing import Any, Dict, Optional

import requests
from .base import LLMClient


class GeminiClient(LLMClient):
    """Client for Google's Gemini API."""

    API_URL_TEMPLATE = (
        "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    )
    DEFAULT_MODEL = "gemini-3-flash-preview"

    # Gemini free tier has strict rate limits — wait between calls
    _CALL_DELAY = 5  # seconds between successive calls
    _MAX_RETRIES = 8
    _INITIAL_BACKOFF = 10  # seconds

    def __init__(self, api_key: str, model: Optional[str] = None):
        super().__init__(api_key, model or self.DEFAULT_MODEL)
        self._last_call_time = 0.0

    @property
    def provider_name(self) -> str:
        return "Google (Gemini)"

    @staticmethod
    def _extract_text(data: Dict[str, Any]) -> str:
        """Extract the generated text from a Gemini API response, with validation."""
        try:
            return data["candidates"][0]["content"]["parts"][0]["text"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError(
                f"Unexpected Gemini API response structure: {str(data)[:300]}"
            ) from exc

    def _post(self, url: str, headers: Dict[str, str],
              params: Dict[str, str], payload: Dict[str, Any]) -> str:
        """Send a single POST request and return the generated text."""
        resp = requests.post(url, headers=headers, params=params, json=payload, timeout=120)
        resp.raise_for_status()
        self._last_call_time = time.time()
        return self._extract_text(resp.json())

    def generate(self, prompt: str, system_prompt: str = "") -> str:
        # Pace calls to avoid hitting rate limits
        elapsed = time.time() - self._last_call_time
        if elapsed < self._CALL_DELAY:
            wait = self._CALL_DELAY - elapsed
            print(f"    ⏳ Pacing Gemini API calls — waiting {wait:.0f}s...")
            time.sleep(wait)

        url = self.API_URL_TEMPLATE.format(model=self.model)
        headers = {"Content-Type": "application/json"}
        params = {"key": self.api_key}

        payload: Dict[str, Any] = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.7,
                "maxOutputTokens": 4096,
            },
        }
        if system_prompt:
            payload["systemInstruction"] = {
                "parts": [{"text": system_prompt}]
            }

        # Retry loop with longer backoff for Gemini's strict rate limits
        for attempt in range(self._MAX_RETRIES):
            resp = requests.post(url, headers=headers, params=params, json=payload, timeout=120)

            if resp.status_code != 429:
                resp.raise_for_status()
                self._last_call_time = time.time()
                return self._extract_text(resp.json())

            # Rate limited — exponential backoff
            wait = self._INITIAL_BACKOFF * (2 ** attempt)
            retry_after = resp.headers.get("Retry-After")
            if retry_after:
                try:
                    wait = max(wait, int(retry_after))
                except ValueError:
                    pass

            print(f"    ⏳ Gemini rate limited (429). Waiting {wait}s... "
                  f"(attempt {attempt + 1}/{self._MAX_RETRIES})")
            time.sleep(wait)

        # Final attempt
        return self._post(url, headers, params, payload)
