"""Tests du noyau : boucle agent avec outils, mémoire, notes, validation."""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kernel import (
    Agent, Knowledge, LLMResponse, Memory, Message, MockProvider,
    ProviderError, ToolCall, ToolRegistry, make_provider, tool,
)
from kernel.builtins import calculator, note_tools


def _registry_with_notes(path: str) -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(calculator)
    registry.register(*note_tools(Knowledge(path)))
    return registry


class TestTools(unittest.TestCase):
    def test_calculator(self):
        self.assertEqual(calculator.run({"expression": "(2+3)*7"}), "35")

    def test_calculator_rejects_code(self):
        result = calculator.run({"expression": "__import__('os').system('ls')"})
        self.assertTrue(result.startswith("ERREUR"))

    def test_tool_missing_argument(self):
        self.assertTrue(calculator.run({}).startswith("ERREUR"))


class TestAgentLoop(unittest.TestCase):
    def test_loop_with_tool_call(self):
        provider = MockProvider([
            LLMResponse(tool_calls=[ToolCall(id="t1", name="calculator",
                                             arguments={"expression": "6*7"})]),
            LLMResponse(text="6*7 = 42."),
        ])
        agent = Agent(provider=provider, tools=ToolRegistry([calculator]))
        reply = agent.run("combien font six fois sept ?")
        self.assertEqual(reply, "6*7 = 42.")
        roles = [m.role for m in provider.calls[-1]]
        self.assertIn("tool", roles)
        tool_messages = [m for m in agent.memory.all() if m.role == "tool"]
        self.assertEqual(tool_messages[0].text, "42")

    def test_unknown_tool_is_reported(self):
        provider = MockProvider([
            LLMResponse(tool_calls=[ToolCall(id="t1", name="inexistant", arguments={})]),
            LLMResponse(text="ok"),
        ])
        agent = Agent(provider=provider, tools=ToolRegistry())
        agent.run("test")
        tool_messages = [m for m in agent.memory.all() if m.role == "tool"]
        self.assertIn("outil inconnu", tool_messages[0].text)

    def test_max_iterations_stop(self):
        loop = LLMResponse(tool_calls=[ToolCall(id="t", name="calculator",
                                                arguments={"expression": "1+1"})])
        agent = Agent(provider=MockProvider([loop] * 10),
                      tools=ToolRegistry([calculator]), max_iterations=3)
        reply = agent.run("boucle")
        self.assertIn("maximum d'itérations", reply)


class TestMemoryAndNotes(unittest.TestCase):
    def test_memory_persistence(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "mem.json")
            memory = Memory()
            memory.add(Message(role="user", text="bonjour"))
            memory.save(path)
            loaded = Memory.load(path)
            self.assertEqual(loaded.all()[0].text, "bonjour")

    def test_knowledge_search(self):
        with tempfile.TemporaryDirectory() as tmp:
            knowledge = Knowledge(str(Path(tmp) / "k.json"))
            knowledge.add("Le serveur web tourne sur nginx 1.24", tags=["infra"])
            knowledge.add("Le client préfère des rapports en français")
            hits = knowledge.search("nginx serveur")
            self.assertEqual(hits[0]["text"], "Le serveur web tourne sur nginx 1.24")

    def test_note_tools(self):
        with tempfile.TemporaryDirectory() as tmp:
            registry = _registry_with_notes(str(Path(tmp) / "k.json"))
            registry.get("save_note").run({"text": "mot de passe root changé", "tags": ["ops"]})
            result = registry.get("search_notes").run({"query": "root"})
            self.assertIn("mot de passe root", result)


class TestProviders(unittest.TestCase):
    def test_mock_provider_records_calls(self):
        provider = MockProvider([LLMResponse(text="salut")])
        Agent(provider=provider).run("hello")
        self.assertEqual(len(provider.calls), 1)
        self.assertEqual(provider.calls[0][-1].role, "user")

    def test_make_provider_unknown(self):
        with self.assertRaises(ProviderError):
            make_provider("pas-existant")

    def test_make_provider_mock(self):
        self.assertEqual(make_provider("mock").name, "mock")


if __name__ == "__main__":
    unittest.main()
