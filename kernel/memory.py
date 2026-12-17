"""Mémoire du noyau : historique de conversation (persistable) et notes à long terme."""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone

from .messages import Message


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


class Memory:
    """Historique de conversation, avec persistance JSON optionnelle."""

    def __init__(self, max_messages: int = 200):
        self.messages: list[Message] = []
        self.max_messages = max_messages

    def add(self, message: Message) -> None:
        self.messages.append(message)
        if self.max_messages and len(self.messages) > self.max_messages:
            del self.messages[: len(self.messages) - self.max_messages]

    def all(self) -> list[Message]:
        return list(self.messages)

    def clear(self) -> None:
        self.messages.clear()

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump([m.to_dict() for m in self.messages], fh, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str) -> "Memory":
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        memory = cls()
        memory.messages = [Message.from_dict(item) for item in data]
        return memory


class Knowledge:
    """Base de notes à long terme, recherche par recouvrement de mots-clés.

    Pas d'embeddings, pas de base externe : un fichier JSON portable et suffisant
    pour un noyau léger. Remplaçable plus tard par un vrai stockage vectoriel.
    """

    def __init__(self, path: str | None = None):
        self.path = path
        self.entries: list[dict] = []
        self._next_id = 1
        if path and os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                self.entries = json.load(fh)
            self._next_id = max((e["id"] for e in self.entries), default=0) + 1

    def add(self, text: str, tags: list[str] | None = None) -> dict:
        entry = {
            "id": self._next_id,
            "text": text,
            "tags": tags or [],
            "created_at": _now(),
        }
        self._next_id += 1
        self.entries.append(entry)
        self._flush()
        return entry

    def _tokenize(self, text: str) -> set[str]:
        return set(re.findall(r"[a-zàâäéèêëîïôöùûüç0-9]+", text.lower()))

    def search(self, query: str, k: int = 5) -> list[dict]:
        query_tokens = self._tokenize(query)
        if not query_tokens:
            return []
        scored = []
        for entry in self.entries:
            entry_tokens = self._tokenize(entry["text"] + " " + " ".join(entry["tags"]))
            score = len(query_tokens & entry_tokens)
            if score:
                scored.append((score, entry))
        scored.sort(key=lambda pair: -pair[0])
        return [entry for _, entry in scored[:k]]

    def _flush(self) -> None:
        if not self.path:
            return
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as fh:
            json.dump(self.entries, fh, ensure_ascii=False, indent=2)
