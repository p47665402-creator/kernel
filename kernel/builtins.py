"""Outils intégrés prêts à l'emploi : calculatrice, heure, notes, HTTP GET."""

from __future__ import annotations

import ast
import operator
import urllib.request
from datetime import datetime, timezone

from .memory import Knowledge
from .tools import Tool, tool

_ALLOWED_BINOPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: operator.pow,
}
_ALLOWED_UNARY = {ast.USub: operator.neg, ast.UAdd: operator.pos}


def _safe_eval(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
        return _ALLOWED_BINOPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARY:
        return _ALLOWED_UNARY[type(node.op)](_safe_eval(node.operand))
    raise ValueError("expression non autorisée")


@tool(
    name="calculator",
    description="Évalue une expression arithmétique (+ - * / // % **). Exemple : (2+3)*7",
    parameters={
        "type": "object",
        "properties": {"expression": {"type": "string"}},
        "required": ["expression"],
    },
)
def calculator(expression: str) -> str:
    return str(_safe_eval(ast.parse(expression, mode="eval").body))


@tool(
    name="current_time",
    description="Retourne la date et l'heure actuelles (UTC).",
    parameters={"type": "object", "properties": {}, "required": []},
)
def current_time() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def note_tools(knowledge: Knowledge) -> list[Tool]:
    """Fabrique les deux outils de notes attachés à une base Knowledge donnée."""
    def _save(text: str, tags: list[str] | None = None) -> str:
        entry = knowledge.add(text, tags)
        return f"note #{entry['id']} enregistrée"

    def _search(query: str) -> str:
        results = knowledge.search(query, k=5)
        if not results:
            return "aucune note trouvée"
        return "\n".join(f"[#{e['id']}] {e['text']}" for e in results)

    return [
        Tool(
            name="save_note",
            description="Enregistre une note à long terme dans la base de connaissances.",
            parameters={
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "tags": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["text"],
            },
            func=_save,
        ),
        Tool(
            name="search_notes",
            description="Recherche dans les notes enregistrées par mots-clés.",
            parameters={
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
            func=_search,
        ),
    ]


@tool(
    name="http_get",
    description="Télécharge une page web (texte brut, 4000 premiers caractères).",
    parameters={
        "type": "object",
        "properties": {"url": {"type": "string"}},
        "required": ["url"],
    },
)
def http_get(url: str) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": "Kernel-Agent/1.0"})
    with urllib.request.urlopen(request, timeout=20) as response:
        body = response.read(200000).decode("utf-8", errors="replace")
    return body[:4000]


BUILTIN_TOOLS = [calculator, current_time, http_get]
