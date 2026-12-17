"""Kernel — noyau léger pour créer des agents IA multi-fournisseurs."""

from .agent import Agent
from .memory import Knowledge, Memory
from .messages import LLMResponse, Message, ToolCall
from .providers import (
    AnthropicProvider,
    MockProvider,
    MistralProvider,
    OllamaProvider,
    OpenAIProvider,
    Provider,
    ProviderError,
    make_provider,
)
from .tools import Tool, ToolRegistry, tool

__version__ = "0.1.0"

__all__ = [
    "Agent", "Knowledge", "Memory", "Message", "ToolCall", "LLMResponse",
    "Provider", "ProviderError", "AnthropicProvider", "OpenAIProvider",
    "MistralProvider", "OllamaProvider", "MockProvider", "make_provider",
    "Tool", "ToolRegistry", "tool", "__version__",
]
