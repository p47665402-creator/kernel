"""Connecteurs LLM : une interface, plusieurs fournisseurs (Claude, GPT, Mistral, Ollama…)."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from typing import Callable

from .messages import LLMResponse, Message, ToolCall
from .tools import Tool


class ProviderError(RuntimeError):
    pass


class Provider(ABC):
    """Contrat commun : traduire les messages canoniques vers l'API du fournisseur."""

    name: str = "base"

    @abstractmethod
    def complete(self, messages: list[Message], system: str, tools: list[Tool]) -> LLMResponse:
        ...


def _http_json(url: str, payload: dict, headers: dict, timeout: int) -> dict:
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url, data=body, method="POST",
        headers={"Content-Type": "application/json", **headers},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise ProviderError(f"{url} → HTTP {exc.code} : {detail}") from exc
    except urllib.error.URLError as exc:
        raise ProviderError(f"{url} injoignable : {exc.reason}") from exc


class AnthropicProvider(Provider):
    """Claude (Anthropic) — https://docs.anthropic.com/en/api/messages"""

    name = "anthropic"
    API_URL = "https://api.anthropic.com/v1/messages"

    def __init__(self, model: str = "claude-sonnet-4-20250514", api_key: str | None = None,
                 max_tokens: int = 2048, timeout: int = 120):
        self.model = model
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        self.max_tokens = max_tokens
        self.timeout = timeout
        if not self.api_key:
            raise ProviderError("Clé API manquante : définis ANTHROPIC_API_KEY.")

    def _translate_messages(self, messages: list[Message]) -> list[dict]:
        out: list[dict] = []
        pending_tool_results: list[dict] = []

        def flush_results():
            if pending_tool_results:
                out.append({"role": "user", "content": list(pending_tool_results)})
                pending_tool_results.clear()

        for message in messages:
            if message.role == "tool":
                pending_tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": message.tool_call_id,
                    "content": message.text,
                })
                continue
            flush_results()
            content: list[dict] = []
            if message.text:
                content.append({"type": "text", "text": message.text})
            for call in message.tool_calls:
                content.append({
                    "type": "tool_use", "id": call.id, "name": call.name,
                    "input": call.arguments,
                })
            out.append({"role": message.role, "content": content or [{"type": "text", "text": ""}]})
        flush_results()
        return out

    def complete(self, messages: list[Message], system: str, tools: list[Tool]) -> LLMResponse:
        payload: dict = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": self._translate_messages(messages),
        }
        if system:
            payload["system"] = system
        if tools:
            payload["tools"] = [
                {
                    "name": t.name,
                    "description": t.description,
                    "input_schema": t.parameters,
                }
                for t in tools
            ]
        data = _http_json(
            self.API_URL, payload,
            headers={"x-api-key": self.api_key, "anthropic-version": "2023-06-01"},
            timeout=self.timeout,
        )
        text_parts, calls = [], []
        for block in data.get("content", []):
            if block.get("type") == "text":
                text_parts.append(block.get("text", ""))
            elif block.get("type") == "tool_use":
                calls.append(ToolCall(id=block["id"], name=block["name"],
                                      arguments=block.get("input") or {}))
        return LLMResponse(
            text="".join(text_parts), tool_calls=calls,
            stop_reason=data.get("stop_reason", ""),
            usage=data.get("usage", {}),
        )


class OpenAIProvider(Provider):
    """OpenAI et tout endpoint compatible (Mistral, Groq, OpenRouter, Ollama /v1…)."""

    name = "openai"

    def __init__(self, model: str = "gpt-4o", api_key: str | None = None,
                 base_url: str = "https://api.openai.com/v1",
                 api_key_env: str = "OPENAI_API_KEY", max_tokens: int = 2048,
                 timeout: int = 120):
        self.model = model
        self.api_key = api_key or os.environ.get(api_key_env, "")
        self.base_url = base_url.rstrip("/")
        self.max_tokens = max_tokens
        self.timeout = timeout
        if not self.api_key:
            raise ProviderError(f"Clé API manquante : définis {api_key_env}.")

    def _translate_messages(self, messages: list[Message], system: str) -> list[dict]:
        out: list[dict] = []
        if system:
            out.append({"role": "system", "content": system})
        for message in messages:
            if message.role == "tool":
                out.append({"role": "tool", "tool_call_id": message.tool_call_id,
                            "content": message.text})
            elif message.tool_calls:
                out.append({
                    "role": "assistant",
                    "content": message.text or None,
                    "tool_calls": [
                        {
                            "id": call.id, "type": "function",
                            "function": {"name": call.name,
                                         "arguments": json.dumps(call.arguments, ensure_ascii=False)},
                        }
                        for call in message.tool_calls
                    ],
                })
            else:
                out.append({"role": message.role, "content": message.text})
        return out

    def complete(self, messages: list[Message], system: str, tools: list[Tool]) -> LLMResponse:
        payload: dict = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": self._translate_messages(messages, system),
        }
        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    },
                }
                for t in tools
            ]
        data = _http_json(
            f"{self.base_url}/chat/completions", payload,
            headers={"Authorization": f"Bearer {self.api_key}"},
            timeout=self.timeout,
        )
        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        calls = []
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            try:
                arguments = json.loads(function.get("arguments") or "{}")
            except json.JSONDecodeError:
                arguments = {"_raw": function.get("arguments", "")}
            calls.append(ToolCall(id=call.get("id", ""), name=function.get("name", ""),
                                  arguments=arguments))
        return LLMResponse(
            text=message.get("content") or "",
            tool_calls=calls,
            stop_reason=choice.get("finish_reason", ""),
            usage=data.get("usage", {}),
        )


class MistralProvider(OpenAIProvider):
    """Mistral AI — API compatible OpenAI."""

    name = "mistral"

    def __init__(self, model: str = "mistral-large-latest", api_key: str | None = None,
                 **kwargs):
        super().__init__(
            model=model, api_key=api_key,
            base_url="https://api.mistral.ai/v1",
            api_key_env="MISTRAL_API_KEY", **kwargs,
        )


class OllamaProvider(OpenAIProvider):
    """Ollama en local — endpoint compatible OpenAI, pas de clé requise."""

    name = "ollama"

    def __init__(self, model: str = "llama3.1", base_url: str = "http://localhost:11434/v1",
                 **kwargs):
        kwargs.pop("api_key", None)
        super().__init__(model=model, api_key="ollama", base_url=base_url, **kwargs)


class MockProvider(Provider):
    """Fournisseur de test : rejoue un scénario de réponses prédéfinies."""

    name = "mock"

    def __init__(self, script: list[LLMResponse | Callable[[list[Message]], LLMResponse]] | None = None):
        self.script = list(script or [])
        self.calls: list[list[Message]] = []

    def complete(self, messages: list[Message], system: str, tools: list[Tool]) -> LLMResponse:
        self.calls.append([Message.from_dict(m.to_dict()) for m in messages])
        if not self.script:
            return LLMResponse(text="(mock) pas de réponse scriptée")
        item = self.script.pop(0)
        if callable(item):
            return item(messages)
        return item


PROVIDERS: dict[str, Callable[[], Provider]] = {
    "claude": lambda **kw: AnthropicProvider(**kw),
    "anthropic": lambda **kw: AnthropicProvider(**kw),
    "openai": lambda **kw: OpenAIProvider(**kw),
    "gpt": lambda **kw: OpenAIProvider(**kw),
    "mistral": lambda **kw: MistralProvider(**kw),
    "ollama": lambda **kw: OllamaProvider(**kw),
    "mock": lambda **kw: MockProvider(**kw),
}


def make_provider(name: str, model: str | None = None, **kwargs) -> Provider:
    factory = PROVIDERS.get(name.lower())
    if factory is None:
        raise ProviderError(
            f"Fournisseur inconnu : {name!r} (disponibles : {', '.join(sorted(PROVIDERS))})"
        )
    if model:
        kwargs["model"] = model
    return factory(**kwargs)
