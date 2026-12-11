"""Module 3 Lesson 3: Multi-turn stateful culinary recommendation chatbot."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Literal

from pydantic import BaseModel, Field

from connoisseur.orchestration import (
    AgentStepTrace,
    DinerPreferenceProfile,
    MultiAgentOrchestrator,
)


class ChatMessage(BaseModel):
    """Single user or assistant turn stored inside a ConversationSession."""

    role: Literal["user", "assistant"]
    content: str
    citations: list[str] = Field(default_factory=list)


class ConversationSession(BaseModel):
    """Persistent preference slots, sliding message history, and last orchestration trace."""

    messages: list[ChatMessage] = Field(default_factory=list)
    preference_profile: DinerPreferenceProfile = Field(default_factory=DinerPreferenceProfile)
    last_trace: list[AgentStepTrace] = Field(default_factory=list)
    max_history_turns: int = Field(default=10, ge=1)


class RecommendationChatbot:
    """Interactive chatbot interface backed by MultiAgentOrchestrator."""

    def __init__(
        self,
        orchestrator: MultiAgentOrchestrator,
        session: ConversationSession | None = None,
        input_fn: Callable[[str], str] = input,
        output_fn: Callable[[str], None] = print,
        top_k: int = 3,
    ) -> None:
        self.orchestrator = orchestrator
        self.session = session or ConversationSession()
        self._input = input_fn
        self._output = output_fn
        self.top_k = top_k

    def handle_turn(self, user_input: str) -> str:
        """Process a slash command or natural-language recommendation turn."""
        cleaned = user_input.strip()
        if not cleaned:
            return "Please enter a dining question or type /help for commands."

        lower = cleaned.lower()
        if lower == "/help":
            return (
                "Commands: /help (show commands), /profile (inspect preference memory), "
                "/trace (inspect last role handoffs), /reset (clear session state), "
                "/quit (exit chat)."
            )

        if lower == "/profile":
            return json.dumps(self.session.preference_profile.model_dump(), indent=2)

        if lower == "/trace":
            if not self.session.last_trace:
                return "No orchestration trace recorded yet."
            return "\n".join(
                f"{step.step_index}. [{step.role_id}] {step.action}: {step.summary}"
                for step in self.session.last_trace
            )

        if lower == "/reset":
            self.session.messages = []
            self.session.preference_profile = DinerPreferenceProfile()
            self.session.last_trace = []
            return "Conversation history and preference profile reset."

        result = self.orchestrator.recommend(
            cleaned,
            session_profile=self.session.preference_profile,
            history=self.session.messages,
            top_k=self.top_k,
        )
        self.session.preference_profile = result.active_profile
        self.session.last_trace = list(result.trace)

        self.session.messages.append(ChatMessage(role="user", content=cleaned))
        self.session.messages.append(
            ChatMessage(
                role="assistant",
                content=result.response_text,
                citations=result.citations,
            )
        )
        max_messages = self.session.max_history_turns * 2
        if len(self.session.messages) > max_messages:
            self.session.messages = self.session.messages[-max_messages:]

        return result.response_text

    def run_interactive(self) -> None:
        """Run interactive multi-turn chat loop until quit command or EOF."""
        self._output("=== Connoisseur Companion Recommendation Chatbot ===")
        self._output("Type a culinary request or /help for commands (/quit to exit).")
        while True:
            try:
                raw_input = self._input("You: ")
            except (EOFError, KeyboardInterrupt):
                self._output("Chat session ended.")
                break

            cleaned = raw_input.strip()
            if not cleaned:
                continue
            if cleaned.lower() in {"/quit", "/exit", "quit", "exit", "0"}:
                self._output("Goodbye.")
                break

            reply = self.handle_turn(cleaned)
            self._output(f"Connoisseur: {reply}")
