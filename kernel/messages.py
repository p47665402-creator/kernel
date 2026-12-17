"""Types canoniques du noyau : messages, appels d'outils, réponses LLM."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field


@dataclass
class ToolCall:
    """Appel d'outil demandé par le modèle."""
    id: str
    name: str
    arguments: dict = field(default_factory=dict)


@dataclass
class Message:
    """Message canonique, indépendant du fournisseur LLM.

    role : "user" | "assistant" | "tool"
    - user/assistant : texte dans `text`, éventuellement `tool_calls`
    - tool : résultat d'exécution (tool_call_id, name, text)
    """
    role: str
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Message":
        calls = [ToolCall(**c) for c in data.get("tool_calls", [])]
        return cls(
            role=data["role"],
            text=data.get("text", ""),
            tool_calls=calls,
            tool_call_id=data.get("tool_call_id"),
            name=data.get("name"),
        )


@dataclass
class LLMResponse:
    """Réponse normalisée d'un fournisseur LLM."""
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    stop_reason: str = ""
    usage: dict = field(default_factory=dict)
