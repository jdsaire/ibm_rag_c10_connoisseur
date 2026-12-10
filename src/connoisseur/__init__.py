"""Connoisseur Companion package: Module 1 and Module 2 GenAI and multimodal RAG."""

from connoisseur.embeddings import DeterministicHashEmbedder
from connoisseur.models import RecipeRecord, Restaurant, UserReviewRecord
from connoisseur.rag import (
    DocumentMetadata,
    MetadataFilter,
    MultimodalDocument,
    MultimodalVectorIndex,
    RetrievalHit,
    format_rag_context,
)

__version__ = "0.2.0"

__all__ = [
    "DeterministicHashEmbedder",
    "DocumentMetadata",
    "MetadataFilter",
    "MultimodalDocument",
    "MultimodalVectorIndex",
    "RecipeRecord",
    "Restaurant",
    "RetrievalHit",
    "UserReviewRecord",
    "__version__",
    "format_rag_context",
]
