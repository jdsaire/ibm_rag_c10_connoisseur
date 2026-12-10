"""IBM watsonx.ai text and vision model clients with deterministic offline mock mode."""

from __future__ import annotations

import base64
import json
import os
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

TextLLMProtocol = Callable[[str, str], str]
VisionLLMProtocol = Callable[[str, str, str | Path], str]

_FORMAT_TO_MIME = {
    "JPEG": "image/jpeg",
    "JPG": "image/jpeg",
    "PNG": "image/png",
    "WEBP": "image/webp",
}


@dataclass(frozen=True)
class WatsonxConfig:
    """Configuration for IBM watsonx.ai inference or offline mock execution."""

    url: str = "https://us-south.ml.cloud.ibm.com"
    project_id: str = "skills-network"
    apikey: str | None = None
    text_model_id: str = "ibm/granite-4-h-small"
    vision_model_id: str = "meta-llama/llama-4-maverick-17b-128e-instruct-fp8"
    embedding_model_id: str = "ibm/slate-125m-english-rtrvr-v2"
    mock_mode: bool = False

    @classmethod
    def from_env(cls) -> WatsonxConfig:
        """Build configuration from environment variables."""
        raw_mock = os.environ.get("CONNOISSEUR_MOCK_LLM", "0").strip().lower()
        return cls(
            url=os.environ.get("WATSONX_URL", "https://us-south.ml.cloud.ibm.com"),
            project_id=os.environ.get("WATSONX_PROJECT_ID", "skills-network"),
            apikey=os.environ.get("WATSONX_APIKEY"),
            text_model_id=os.environ.get("CONNOISSEUR_TEXT_MODEL", "ibm/granite-4-h-small"),
            vision_model_id=os.environ.get(
                "CONNOISSEUR_VISION_MODEL",
                "meta-llama/llama-4-maverick-17b-128e-instruct-fp8",
            ),
            embedding_model_id=os.environ.get(
                "CONNOISSEUR_EMBEDDING_MODEL",
                "ibm/slate-125m-english-rtrvr-v2",
            ),
            mock_mode=raw_mock in {"1", "true", "yes"},
        )


def encode_image_base64(image_path: str | Path) -> tuple[str, str]:
    """Verify readability via Pillow and return (mime_type, base64_ascii)."""
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")

    with Image.open(path) as img:
        img_format = (img.format or "PNG").upper()
        img.verify()

    mime_type = _FORMAT_TO_MIME.get(img_format, "image/png")
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return mime_type, encoded


def _extract_target_paragraph(prompt_txt: str) -> str:
    """Pull the target restaurant paragraph from an extraction user prompt."""
    marker = "Restaurant description:"
    if marker not in prompt_txt:
        return prompt_txt.strip()
    after_marker = prompt_txt.split(marker, maxsplit=1)[1]
    if "Example:" in after_marker:
        after_marker = after_marker.split("Example:", maxsplit=1)[0]
    return after_marker.strip()


def _parse_paragraph_heuristic(paragraph: str) -> dict[str, Any]:
    """Deterministic heuristic parser backing offline mock text extraction."""
    bold_spans = re.findall(r"\*\*(.+?)\*\*", paragraph)
    loc_first = re.match(
        r"^(?:[A-Z][a-z]+\s+)?in\s+\*\*([^*]+)\*\*\s*,\s*\*\*([^*]+)\*\*",
        paragraph.strip(),
    )
    if loc_first:
        location = loc_first.group(1).strip()
        name = loc_first.group(2).strip()
    else:
        name = bold_spans[0].strip() if bold_spans else "Coastal Kitchen"
        loc_match = re.search(
            r"\b(?:in|of|to)\s+\*\*([^*]+)\*\*|\bin\s+([A-Z][a-zA-Z\s]{2,28}?)(?:,|\.)",
            paragraph,
        )
        location = "California"
        if loc_match:
            candidate_loc = (loc_match.group(1) or loc_match.group(2) or "California").strip()
            if candidate_loc != name:
                location = candidate_loc
            elif len(bold_spans) > 1:
                location = bold_spans[1].strip()

    rating_match = re.search(r"(\d(?:\.\d)?)\s*/\s*5", paragraph)
    rating = float(rating_match.group(1)) if rating_match else None

    dollar_match = re.search(r"Price range:\s*(\$+)", paragraph, re.IGNORECASE)
    if not dollar_match:
        dollar_match = re.search(r"(\${1,5})", paragraph)
    price_range = len(dollar_match.group(1)) if dollar_match else 2

    style_match = re.search(r"specializing in\s+\*\*([^*]+)\*\*", paragraph, re.IGNORECASE)
    if not style_match:
        style_match = re.search(r"prioritizes\s+\*\*([^*]+)\*\*", paragraph, re.IGNORECASE)
    food_style = style_match.group(1).strip() if style_match else "Contemporary Californian"

    type_match = re.search(r"\b(?:an?|as a)\s+\*\*([^*]+)\*\*", paragraph, re.IGNORECASE)
    rest_type = type_match.group(1).strip() if type_match else "neighborhood bistro"

    sig_match = re.search(
        r"(?:signature dishes?|signatures?|known for)\s+(?:include|like|such as|:)?\s*([^.]+)",
        paragraph,
        re.IGNORECASE,
    )
    if sig_match:
        raw_sigs = re.split(r",|\band\b", sig_match.group(1))
        signatures = [s.strip(" .") for s in raw_sigs if s.strip(" .")][:3]
    else:
        signatures = ["Chef tasting plate", "Seasonal market salad"]

    shortcoming_match = re.search(
        r"(?:shortcomings?|downsides?|note that|caveat)\s*:\s*([^.]+)",
        paragraph,
        re.IGNORECASE,
    )
    shortcomings = (
        [s.strip() for s in shortcoming_match.group(1).split(",") if s.strip()]
        if shortcoming_match
        else []
    )

    vibe = bold_spans[1].strip() if len(bold_spans) > 1 else "warm neighborhood atmosphere"
    sentences = [s.strip() for s in paragraph.split(".") if s.strip()]
    environment = sentences[0] if sentences else paragraph.strip()

    return {
        "name": name,
        "location": location,
        "type": rest_type,
        "food_style": food_style,
        "rating": rating,
        "price_range": price_range,
        "signatures": signatures,
        "vibe": vibe,
        "environment": environment,
        "shortcomings": shortcomings,
    }


def _repair_candidate_json(prompt_txt: str) -> str:
    """Repair malformed JSON candidate inside offline mock mode."""
    candidate_match = re.search(
        r"Candidate JSON output:\s*(.*?)\s*Validation error:",
        prompt_txt,
        re.DOTALL,
    )
    raw = candidate_match.group(1).strip() if candidate_match else "{}"
    cleaned = raw.strip().strip("`")
    if cleaned.startswith("json"):
        cleaned = cleaned[4:].strip()
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        parsed = {}

    if not isinstance(parsed, dict):
        parsed = {}

    repaired = {
        "name": str(parsed.get("name") or "Repaired Bistro"),
        "location": str(parsed.get("location") or "San Francisco"),
        "type": str(parsed.get("type") or "bistro"),
        "food_style": str(parsed.get("food_style") or "Californian"),
        "rating": parsed.get("rating", 4.0),
        "price_range": parsed.get("price_range", 2),
        "signatures": parsed.get("signatures")
        if isinstance(parsed.get("signatures"), list)
        else [],
        "vibe": parsed.get("vibe") or "relaxed dining room",
        "environment": str(parsed.get("environment") or "Neighborhood dining setting."),
        "shortcomings": parsed.get("shortcomings")
        if isinstance(parsed.get("shortcomings"), list)
        else [],
    }
    return json.dumps(repaired, ensure_ascii=False)


def mock_text_llm(system_msg: str, prompt_txt: str) -> str:
    """Deterministic offline text completion for tests and local mock mode."""
    del system_msg
    if "Validation error:" in prompt_txt:
        return _repair_candidate_json(prompt_txt)
    if "Restaurant description:" in prompt_txt:
        paragraph = _extract_target_paragraph(prompt_txt)
        return json.dumps(_parse_paragraph_heuristic(paragraph), ensure_ascii=False)
    return "Offline mock response generated cleanly."


def mock_vision_llm(system_msg: str, prompt_txt: str, image_path: str | Path) -> str:
    """Deterministic offline multimodal captioner for tests and local mock mode."""
    del system_msg
    path = Path(image_path)
    with Image.open(path) as img:
        width, height = img.size

    food_match = re.search(r"Dish name:\s*(.+)", prompt_txt)
    if food_match:
        dish = food_match.group(1).strip()
        return (
            f"Plated serving of {dish} ({width}x{height} image) showing cooked textures, "
            "balanced portioning, and visible fresh garnish."
        )

    review_match = re.search(r"Customer review:\s*(.+)", prompt_txt, re.DOTALL)
    if review_match:
        snippet = review_match.group(1).strip().splitlines()[0][:90]
        return (
            f"Dish photograph ({width}x{height} image) reflecting diner feedback: {snippet}"
        )

    return f"Food presentation photograph ({width}x{height} image)."


def llm_model(
    system_msg: str,
    prompt_txt: str,
    config: WatsonxConfig | None = None,
) -> str:
    """Invoke IBM watsonx.ai text foundation model or offline deterministic mock."""
    cfg = config or WatsonxConfig.from_env()
    if cfg.mock_mode:
        return mock_text_llm(system_msg, prompt_txt)

    try:
        from ibm_watsonx_ai import Credentials
        from ibm_watsonx_ai.foundation_models import ModelInference
    except ImportError as exc:
        raise RuntimeError(
            "ibm-watsonx-ai is not installed. Install with `pip install -e '.[watsonx]'` "
            "or set CONNOISSEUR_MOCK_LLM=1 for offline mode."
        ) from exc

    cred_kwargs: dict[str, Any] = {"url": cfg.url}
    if cfg.apikey:
        cred_kwargs["api_key"] = cfg.apikey

    credentials = Credentials(**cred_kwargs)
    model = ModelInference(
        model_id=cfg.text_model_id,
        credentials=credentials,
        project_id=cfg.project_id,
    )
    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": prompt_txt},
    ]
    response = model.chat(messages=messages)
    return str(response["choices"][0]["message"]["content"])


def safe_llm_call(
    system_msg: str,
    prompt_txt: str,
    retries: int = 3,
    delay_seconds: float = 2.0,
    llm_fn: TextLLMProtocol | None = None,
    raise_on_failure: bool = False,
) -> str:
    """Execute an LLM call with bounded retry handling."""
    caller = llm_fn or llm_model
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            return caller(system_msg, prompt_txt)
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt + 1 < retries and delay_seconds > 0:
                time.sleep(delay_seconds)
    if raise_on_failure and last_exc is not None:
        raise RuntimeError(f"LLM call failed after {retries} attempts") from last_exc
    return "Failed after retries"


def vision_llm(
    system_msg: str,
    prompt_txt: str,
    image_path: str | Path,
    config: WatsonxConfig | None = None,
) -> str:
    """Invoke IBM watsonx.ai vision model on a local image or offline mock."""
    cfg = config or WatsonxConfig.from_env()
    mime_type, encoded_image = encode_image_base64(image_path)
    if cfg.mock_mode:
        return mock_vision_llm(system_msg, prompt_txt, image_path)

    try:
        from ibm_watsonx_ai import Credentials
        from ibm_watsonx_ai.foundation_models import ModelInference
    except ImportError as exc:
        raise RuntimeError(
            "ibm-watsonx-ai is not installed. Install with `pip install -e '.[watsonx]'` "
            "or set CONNOISSEUR_MOCK_LLM=1 for offline mode."
        ) from exc

    cred_kwargs: dict[str, Any] = {"url": cfg.url}
    if cfg.apikey:
        cred_kwargs["api_key"] = cfg.apikey

    credentials = Credentials(**cred_kwargs)
    model = ModelInference(
        model_id=cfg.vision_model_id,
        credentials=credentials,
        project_id=cfg.project_id,
        params={"max_tokens": 300},
    )
    messages = [
        {"role": "system", "content": system_msg},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt_txt},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime_type};base64,{encoded_image}"},
                },
            ],
        },
    ]
    response = model.chat(messages=messages)
    return str(response["choices"][0]["message"]["content"])
