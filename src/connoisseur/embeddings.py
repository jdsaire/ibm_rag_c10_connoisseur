"""Deterministic offline and IBM watsonx.ai embedding adapters for Module 2 RAG."""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Callable, Sequence
from typing import Any

from connoisseur.llm import WatsonxConfig

EmbeddingProtocol = Callable[[Sequence[str]], list[list[float]]]

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "by",
        "for",
        "from",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "with",
    }
)


def l2_normalize(vec: Sequence[float]) -> list[float]:
    """Return L2-normalized vector, preserving zero vectors without NaN."""
    values = [float(x) for x in vec]
    norm = math.sqrt(sum(v * v for v in values))
    if norm <= 0.0:
        return [0.0 for _ in values]
    return [v / norm for v in values]


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity between two numeric vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    return float(dot / (norm_a * norm_b))


def _tokenize_terms(text: str) -> list[tuple[str, float]]:
    """Extract normalized unigram and word-bigram weighted features."""
    raw_words = re.findall(r"[a-z0-9]+", text.lower())
    terms = [word for word in raw_words if word not in _STOPWORDS]
    if not terms:
        terms = raw_words
    features: list[tuple[str, float]] = [(term, 1.0) for term in terms]
    for first, second in zip(terms, terms[1:], strict=False):
        features.append((f"{first}_{second}", 0.75))
    return features


class DeterministicHashEmbedder:
    """Feature-hashing unigram+bigram embedder for zero-network deterministic retrieval."""

    def __init__(self, dim: int = 128) -> None:
        if dim <= 0:
            raise ValueError("Embedding dimension must be positive")
        self.dim = dim

    def embed_one(self, text: str) -> list[float]:
        """Project a single string into an L2-normalized dense feature vector."""
        vector = [0.0] * self.dim
        for feature, weight in _tokenize_terms(text):
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[bucket] += sign * weight
        return l2_normalize(vector)

    def embed_query(self, query: str) -> list[float]:
        """Embed a single retrieval query string."""
        return self.embed_one(query)

    def __call__(self, texts: Sequence[str]) -> list[list[float]]:
        """Batch-embed an ordered sequence of texts."""
        return [self.embed_one(text) for text in texts]


def watsonx_embed_texts(
    texts: Sequence[str],
    config: WatsonxConfig | None = None,
) -> list[list[float]]:
    """Generate L2-normalized embeddings via watsonx.ai or deterministic offline mock."""
    if not texts:
        return []
    cfg = config or WatsonxConfig.from_env()
    if cfg.mock_mode:
        return DeterministicHashEmbedder(dim=128)(texts)

    try:
        from ibm_watsonx_ai import Credentials
        from ibm_watsonx_ai.foundation_models import Embeddings
    except ImportError as exc:
        raise RuntimeError(
            "ibm-watsonx-ai is not installed. Install with `pip install -e '.[watsonx]'` "
            "or set CONNOISSEUR_MOCK_LLM=1 for offline mode."
        ) from exc

    cred_kwargs: dict[str, Any] = {"url": cfg.url}
    if cfg.apikey:
        cred_kwargs["api_key"] = cfg.apikey

    credentials = Credentials(**cred_kwargs)
    embedder = Embeddings(
        model_id=cfg.embedding_model_id,
        credentials=credentials,
        project_id=cfg.project_id,
    )
    vectors = embedder.embed_documents(texts=list(texts))
    return [l2_normalize(vec) for vec in vectors]
