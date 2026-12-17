"""Définition et registre des outils : le système d'actions pluggables du noyau."""

from __future__ import annotations

import inspect
import json
from dataclasses import dataclass
from typing import Callable


@dataclass
class Tool:
    """Un outil exposable au modèle : nom, description, schéma JSON des paramètres, fonction."""
    name: str
    description: str
    parameters: dict
    func: Callable

    def run(self, arguments: dict | None = None) -> str:
        try:
            result = self.func(**(arguments or {}))
        except Exception as exc:
            return f"ERREUR: {type(exc).__name__}: {exc}"
        if isinstance(result, str):
            return result
        try:
            return json.dumps(result, ensure_ascii=False, default=str)
        except TypeError:
            return str(result)

    def validate(self, arguments: dict | None = None) -> list[str]:
        """Validation légère : paramètres requis présents, inconnus rejetés."""
        arguments = arguments or {}
        errors = []
        required = self.parameters.get("required", []) if isinstance(self.parameters, dict) else []
        for key in required:
            if key not in arguments:
                errors.append(f"paramètre requis manquant: {key}")
        known = set(self.parameters.get("properties", {})) if isinstance(self.parameters, dict) else set()
        for key in arguments:
            if known and key not in known:
                errors.append(f"paramètre inconnu: {key}")
        return errors


def tool(name: str | None = None, description: str = "",
         parameters: dict | None = None) -> Callable:
    """Décorateur : transforme une fonction en Tool.

    Le schéma des paramètres peut être donné explicitement (JSON Schema) ou
    déduit des annotations de type (str, int, float, bool).
    """
    def decorator(func: Callable) -> Tool:
        tool_name = name or func.__name__
        schema = parameters
        if schema is None:
            schema = _schema_from_hints(func)
        doc = description or inspect.getdoc(func) or ""
        return Tool(name=tool_name, description=doc, parameters=schema, func=func)
    return decorator


_PRIMITIVES = {str: "string", int: "integer", float: "number", bool: "boolean"}


def _schema_from_hints(func: Callable) -> dict:
    signature = inspect.signature(func)
    properties, required = {}, []
    for param_name, param in signature.parameters.items():
        annotation = param.annotation if param.annotation is not inspect.Parameter.empty else str
        json_type = _PRIMITIVES.get(annotation, "string")
        properties[param_name] = {"type": json_type}
        if param.default is inspect.Parameter.empty:
            required.append(param_name)
    return {"type": "object", "properties": properties, "required": required}


class ToolRegistry:
    """Collection d'outils exposés à un agent."""

    def __init__(self, tools: list[Tool] | None = None):
        self._tools: dict[str, Tool] = {}
        for tool_obj in tools or []:
            self.register(tool_obj)

    def register(self, *tools: Tool) -> None:
        for tool_obj in tools:
            if tool_obj.name in self._tools:
                raise ValueError(f"Outil déjà enregistré : {tool_obj.name}")
            self._tools[tool_obj.name] = tool_obj

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def all(self) -> list[Tool]:
        return list(self._tools.values())

    def __len__(self) -> int:
        return len(self._tools)
