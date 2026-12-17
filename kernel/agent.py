"""L'agent : boucle raisonnement → action (outils) → observation, multi-fournisseurs."""

from __future__ import annotations

import json
from typing import Callable

from .memory import Knowledge, Memory
from .messages import LLMResponse, Message, ToolCall
from .providers import Provider
from .tools import ToolRegistry


class Agent:
    """Un agent IA autonome bâti sur le noyau.

    - `provider`   : le cerveau LLM (Claude, GPT, Mistral, Ollama, mock…)
    - `tools`      : les actions disponibles (ToolRegistry)
    - `memory`     : historique de conversation persistable
    - `knowledge`  : notes à long terme cherchables
    - `on_event`   : observateur (type, données) pour logguer/afficher chaque étape
    """

    def __init__(
        self,
        name: str = "agent",
        provider: Provider | None = None,
        system: str = "",
        tools: ToolRegistry | None = None,
        memory: Memory | None = None,
        knowledge: Knowledge | None = None,
        max_iterations: int = 8,
        on_event: Callable[[str, dict], None] | None = None,
    ):
        self.name = name
        self.provider = provider
        self.system = system
        self.tools = tools or ToolRegistry()
        self.memory = memory or Memory()
        self.knowledge = knowledge
        self.max_iterations = max_iterations
        self.on_event = on_event

    # ------------------------------------------------------------------ boucle

    def run(self, user_input: str) -> str:
        """Exécute un tour complet : ajout du message utilisateur puis boucle agent.

        Retourne le texte final de l'assistant. L'historique (y compris les
        appels d'outils et leurs résultats) reste en mémoire.
        """
        if self.provider is None:
            raise RuntimeError("Aucun fournisseur LLM configuré pour cet agent.")
        self.memory.add(Message(role="user", text=user_input))
        self._emit("user_input", {"text": user_input})

        for _ in range(self.max_iterations):
            response = self.provider.complete(
                self.memory.all(), system=self.system, tools=self.tools.all(),
            )
            self._emit("llm_response", {
                "text": response.text,
                "tool_calls": [c.name for c in response.tool_calls],
                "usage": response.usage,
            })

            if not response.tool_calls:
                self.memory.add(Message(role="assistant", text=response.text))
                self._emit("final", {"text": response.text})
                return response.text

            self.memory.add(Message(role="assistant", text=response.text,
                                    tool_calls=response.tool_calls))
            for call in response.tool_calls:
                result = self._execute_tool(call)
                self.memory.add(Message(
                    role="tool", text=result,
                    tool_call_id=call.id, name=call.name,
                ))

        self._emit("max_iterations", {})
        return "(arrêt : nombre maximum d'itérations atteint sans réponse finale)"

    # ------------------------------------------------------------------ outils

    def _execute_tool(self, call: ToolCall) -> str:
        tool_obj = self.tools.get(call.name)
        self._emit("tool_call", {"name": call.name, "arguments": call.arguments})
        if tool_obj is None:
            result = f"ERREUR: outil inconnu '{call.name}'"
        else:
            errors = tool_obj.validate(call.arguments)
            if errors:
                result = "ERREUR: " + "; ".join(errors)
            else:
                result = tool_obj.run(call.arguments)
        self._emit("tool_result", {"name": call.name, "result": result[:500]})
        return result

    # ------------------------------------------------------------------ divers

    def _emit(self, event_type: str, data: dict) -> None:
        if self.on_event:
            try:
                self.on_event(event_type, data)
            except Exception:
                pass

    def inject_system_context(self, extra: str) -> None:
        """Ajoute du contexte au prompt système (utile pour injecter les notes)."""
        self.system = (self.system + "\n\n" + extra).strip()

    def export_transcript(self) -> str:
        lines = []
        for message in self.memory.all():
            parts = [f"[{message.role}]"]
            if message.name:
                parts.append(f"({message.name})")
            if message.text:
                parts.append(message.text)
            for call in message.tool_calls:
                parts.append(f"→ {call.name}({json.dumps(call.arguments, ensure_ascii=False)})")
            lines.append(" ".join(parts))
        return "\n".join(lines)
