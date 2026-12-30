"""Connoisseur Companion package metadata and public Module 1 L1 exports."""

from connoisseur.extraction import (
    ExtractionRepairError,
    JSON_auto_repair_prompts,
    build_json_auto_repair_prompts,
    extract_restaurant_dataset,
    extract_single_restaurant,
    restaurant_data_structure_prompt_generation,
    split_restaurant_paragraphs,
    write_structured_restaurants_atomic,
)
from connoisseur.llm import (
    GoogleGenAIProvider,
    LLMProvider,
    MockProvider,
    WatsonxProvider,
    get_llm_provider,
    safe_llm_call,
)
from connoisseur.models import (
    ExtractionAttemptLog,
    ExtractionResult,
    IndexedRestaurant,
    Restaurant,
)

__version__ = "0.1.0-dev"

__all__ = [
    "ExtractionAttemptLog",
    "ExtractionRepairError",
    "ExtractionResult",
    "GoogleGenAIProvider",
    "IndexedRestaurant",
    "JSON_auto_repair_prompts",
    "LLMProvider",
    "MockProvider",
    "Restaurant",
    "WatsonxProvider",
    "__version__",
    "build_json_auto_repair_prompts",
    "extract_restaurant_dataset",
    "extract_single_restaurant",
    "get_llm_provider",
    "restaurant_data_structure_prompt_generation",
    "safe_llm_call",
    "split_restaurant_paragraphs",
    "write_structured_restaurants_atomic",
]
