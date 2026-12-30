"""Provider-agnostic LLM adapters for offline mock, Google GenAI, and watsonx.ai."""

from __future__ import annotations

import json
import os
import re
import time
from collections import deque
from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

DEFAULT_WATSONX_MODEL = "ibm/granite-4-h-small"
DEFAULT_WATSONX_URL = "https://us-south.ml.cloud.ibm.com"
DEFAULT_WATSONX_PROJECT_ID = "skills-network"

_TRUTHY_ENV = frozenset({"1", "true", "yes", "on"})
_SOURCE_BLOCK_RE = re.compile(
    r"(?:Source restaurant paragraph|Restaurant description):\s*\n(.*?)"
    r"(?:\n\s*\n(?:Example:|Candidate JSON|Validation error|Return only)|\Z)",
    re.DOTALL,
)
_HEADER_RE = re.compile(
    r"^(?P<name>.+?)\s+is\s+(?:a|an)\s+(?P<type>.+?)\s+in\s+(?P<location>.+?)"
    r"\s+serving\s+(?P<food_style>.+?)\.",
    re.IGNORECASE,
)
_RATING_RE = re.compile(r"(\d(?:\.\d+)?)\s*(?:out of\s*5|/\s*5|stars?)", re.IGNORECASE)
_PRICE_RE = re.compile(r"(\$+|price(?:\s+range)?\s*(?:of|:)?\s*([1-4]))", re.IGNORECASE)
_SIGNATURES_RE = re.compile(r"Signature dishes include\s+(.+?)\.", re.IGNORECASE)
_VIBE_RE = re.compile(
    r"The vibe is\s+(.+?)(?:,\s*set\s+(?:inside|in|near)\s+(.+?))?\.",
    re.IGNORECASE,
)
_ENV_RE = re.compile(r"Environment:\s*(.+?)\.", re.IGNORECASE)
_SHORTCOMINGS_RE = re.compile(r"Shortcomings:\s*(.+?)(?:\.|\Z)", re.IGNORECASE)


@runtime_checkable
class LLMProvider(Protocol):
    """Contract implemented by every text-generation backend adapter."""

    def generate(
        self,
        system_msg: str,
        prompt_txt: str,
        *,
        json_schema: dict[str, Any] | None = None,
    ) -> str:
        """Return raw text generated for the given system and user messages."""


def _split_list_phrase(raw_phrase: str) -> list[str]:
    """Split a natural-language comma/and list into clean string items."""
    cleaned = raw_phrase.strip().rstrip(".")
    if not cleaned or cleaned.lower() in {"none", "none noted", "no major drawbacks"}:
        return []
    normalized = re.sub(r",\s+and\s+", ", ", cleaned)
    normalized = re.sub(r"\s+and\s+", ", ", normalized)
    return [part.strip() for part in normalized.split(",") if part.strip()]


def _parse_paragraph_deterministically(paragraph: str) -> dict[str, Any]:
    """Parse a structured culinary-map paragraph without external API calls."""
    text = " ".join(paragraph.strip().split())
    first_sentence_end = text.find(".")
    first_sentence = text[: first_sentence_end + 1] if first_sentence_end != -1 else text

    header_match = _HEADER_RE.search(first_sentence)
    if header_match:
        name = header_match.group("name").strip()
        venue_type = header_match.group("type").strip()
        location = header_match.group("location").strip()
        food_style = header_match.group("food_style").strip()
    else:
        fallback_name = text.split(",", 1)[0].split(" is ", 1)[0].strip()
        name = fallback_name or "Unknown Restaurant"
        venue_type = "restaurant"
        location = "California"
        food_style = "regional cuisine"

    rating_match = _RATING_RE.search(text)
    rating = float(rating_match.group(1)) if rating_match else None

    price_match = _PRICE_RE.search(text)
    price_range: int | None = None
    if price_match:
        if price_match.group(1).startswith("$"):
            price_range = len(price_match.group(1))
        elif price_match.group(2):
            price_range = int(price_match.group(2))

    sig_match = _SIGNATURES_RE.search(text)
    signatures = _split_list_phrase(sig_match.group(1)) if sig_match else []

    vibe_match = _VIBE_RE.search(text)
    vibe: str | None = None
    environment = "Neighborhood dining room."
    if vibe_match:
        vibe = vibe_match.group(1).strip()
        if vibe_match.group(2):
            environment = vibe_match.group(2).strip().rstrip(".") + "."
    env_match = _ENV_RE.search(text)
    if env_match:
        environment = env_match.group(1).strip().rstrip(".") + "."

    shortcomings_match = _SHORTCOMINGS_RE.search(text)
    shortcomings = (
        _split_list_phrase(shortcomings_match.group(1)) if shortcomings_match else []
    )

    return {
        "name": name,
        "location": location,
        "type": venue_type,
        "food_style": food_style,
        "rating": rating,
        "price_range": price_range,
        "signatures": signatures,
        "vibe": vibe,
        "environment": environment,
        "shortcomings": shortcomings,
    }


def _extract_source_paragraph(prompt_txt: str) -> str:
    """Locate the target restaurant paragraph inside extraction or repair prompts."""
    match = _SOURCE_BLOCK_RE.search(prompt_txt)
    if match:
        return match.group(1).strip()
    return prompt_txt.strip()


class MockProvider:
    """Deterministic offline provider supporting fault injection and smoke prompts."""

    def __init__(self, queued_responses: Sequence[str] | None = None) -> None:
        self._queued: deque[str] = deque(queued_responses or ())
        self.calls: list[dict[str, Any]] = []

    def generate(
        self,
        system_msg: str,
        prompt_txt: str,
        *,
        json_schema: dict[str, Any] | None = None,
    ) -> str:
        """Return queued fault responses first, otherwise deterministic offline output."""
        self.calls.append(
            {
                "system_msg": system_msg,
                "prompt_txt": prompt_txt,
                "has_json_schema": json_schema is not None,
            }
        )
        if self._queued:
            return self._queued.popleft()

        lowered = prompt_txt.lower()
        if json_schema is None and "hawaii" in lowered and "greenland" in lowered:
            return (
                "Hawaii is significantly warmer than Greenland in winter because Hawaii "
                "sits in the tropical Pacific while Greenland extends into the Arctic."
            )

        paragraph = _extract_source_paragraph(prompt_txt)
        parsed = _parse_paragraph_deterministically(paragraph)
        return json.dumps(parsed, indent=2)


class GoogleGenAIProvider:
    """Primary live adapter backed by the official google-genai Interactions API."""

    def __init__(
        self,
        *,
        model_id: str | None = None,
        api_key: str | None = None,
        client: Any | None = None,
    ) -> None:
        resolved_model = (
            model_id
            or os.getenv("CONNOISSEUR_GENAI_MODEL")
            or os.getenv("CONNOISSEUR_TEXT_MODEL")
        )
        if not resolved_model:
            raise ValueError(
                "Set CONNOISSEUR_GENAI_MODEL or pass model_id to use GoogleGenAIProvider."
            )
        self.model_id = resolved_model
        if client is not None:
            self.client = client
        else:
            from google import genai

            self.client = genai.Client(api_key=api_key) if api_key else genai.Client()

    def generate(
        self,
        system_msg: str,
        prompt_txt: str,
        *,
        json_schema: dict[str, Any] | None = None,
    ) -> str:
        """Invoke client.interactions.create with optional strict JSON Schema output."""
        request_kwargs: dict[str, Any] = {
            "model": self.model_id,
            "system_instruction": system_msg,
            "input": prompt_txt,
            "store": False,
        }
        if json_schema is not None:
            request_kwargs["response_format"] = {
                "type": "text",
                "mime_type": "application/json",
                "schema": json_schema,
            }
        interaction = self.client.interactions.create(**request_kwargs)
        return interaction.output_text or ""


class WatsonxProvider:
    """Secondary IBM watsonx.ai adapter with lazy SDK import."""

    def __init__(
        self,
        *,
        model_id: str | None = None,
        url: str | None = None,
        project_id: str | None = None,
        api_key: str | None = None,
        model_inference: Any | None = None,
    ) -> None:
        self.model_id = model_id or os.getenv("CONNOISSEUR_TEXT_MODEL", DEFAULT_WATSONX_MODEL)
        self.url = url or os.getenv("WATSONX_URL", DEFAULT_WATSONX_URL)
        self.project_id = project_id or os.getenv(
            "WATSONX_PROJECT_ID", DEFAULT_WATSONX_PROJECT_ID
        )
        self._api_key = api_key or os.getenv("WATSONX_APIKEY")
        self._model = model_inference

    def _get_model(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            from ibm_watsonx_ai import Credentials
            from ibm_watsonx_ai.foundation_models import ModelInference
        except ImportError as exc:
            raise ImportError(
                "Install the optional watsonx extra via `pip install -e \".[watsonx]\"`."
            ) from exc
        credentials = Credentials(url=self.url, api_key=self._api_key)
        self._model = ModelInference(
            model_id=self.model_id,
            credentials=credentials,
            project_id=self.project_id,
        )
        return self._model

    def generate(
        self,
        system_msg: str,
        prompt_txt: str,
        *,
        json_schema: dict[str, Any] | None = None,
    ) -> str:
        """Invoke watsonx.ai chat completion and return the assistant text content."""
        effective_system = system_msg
        if json_schema is not None:
            schema_text = json.dumps(json_schema)
            effective_system = (
                f"{system_msg}\nReturn strictly valid JSON conforming to: {schema_text}"
            )
        messages = [
            {"role": "system", "content": effective_system},
            {"role": "user", "content": prompt_txt},
        ]
        response = self._get_model().chat(messages=messages)
        return str(response["choices"][0]["message"]["content"])


def safe_llm_call(
    provider: LLMProvider,
    system_msg: str,
    prompt_txt: str,
    *,
    retries: int = 3,
    backoff_seconds: float = 0.0,
    json_schema: dict[str, Any] | None = None,
) -> str:
    """Invoke a provider with bounded transport retries and raise on exhaustion."""
    if retries < 1:
        raise ValueError("retries must be >= 1")
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            return provider.generate(system_msg, prompt_txt, json_schema=json_schema)
        except Exception as exc:
            last_error = exc
            if attempt < retries and backoff_seconds > 0:
                time.sleep(backoff_seconds * attempt)
    raise RuntimeError(f"LLM call failed after {retries} attempts: {last_error}") from last_error


def get_llm_provider(provider_name: str | None = None, **kwargs: Any) -> LLMProvider:
    """Build the configured LLMProvider, honoring CONNOISSEUR_MOCK_LLM offline mode."""
    mock_flag = os.getenv("CONNOISSEUR_MOCK_LLM", "").strip().lower()
    if provider_name == "mock" or (provider_name is None and mock_flag in _TRUTHY_ENV):
        return MockProvider(**kwargs)

    selected = (provider_name or os.getenv("CONNOISSEUR_LLM_PROVIDER", "google_genai")).lower()
    if selected == "mock":
        return MockProvider(**kwargs)
    if selected in {"google_genai", "genai"}:
        return GoogleGenAIProvider(**kwargs)
    if selected == "watsonx":
        return WatsonxProvider(**kwargs)
    raise ValueError(f"Unsupported LLM provider: {selected!r}")
