"""Connoisseur Companion package: Modules 1-3 GenAI, multimodal RAG, and multi-role chatbot."""

from connoisseur.chatbot import ChatMessage, ConversationSession, RecommendationChatbot
from connoisseur.embeddings import DeterministicHashEmbedder
from connoisseur.models import RecipeRecord, Restaurant, UserReviewRecord
from connoisseur.orchestration import (
    AgentRoleSpec,
    AgentStepTrace,
    ConciergeAdvisorAgent,
    CritiqueAssessment,
    CulinaryCriticAgent,
    DinerPreferenceProfile,
    MultiAgentOrchestrator,
    MultimodalRetrieverAgent,
    OrchestrationResult,
    PreferenceProfilerAgent,
    list_agent_roles,
)
from connoisseur.rag import (
    DocumentMetadata,
    MetadataFilter,
    MultimodalDocument,
    MultimodalVectorIndex,
    RetrievalHit,
    format_rag_context,
)

__version__ = "0.3.0"

__all__ = [
    "AgentRoleSpec",
    "AgentStepTrace",
    "ChatMessage",
    "ConciergeAdvisorAgent",
    "ConversationSession",
    "CritiqueAssessment",
    "CulinaryCriticAgent",
    "DeterministicHashEmbedder",
    "DinerPreferenceProfile",
    "DocumentMetadata",
    "MetadataFilter",
    "MultiAgentOrchestrator",
    "MultimodalDocument",
    "MultimodalRetrieverAgent",
    "MultimodalVectorIndex",
    "OrchestrationResult",
    "PreferenceProfilerAgent",
    "RecipeRecord",
    "RecommendationChatbot",
    "Restaurant",
    "RetrievalHit",
    "UserReviewRecord",
    "__version__",
    "format_rag_context",
    "list_agent_roles",
]
