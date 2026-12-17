"""CLI du noyau : discuter avec un agent, une commande, ou lister les fournisseurs."""

from __future__ import annotations

import argparse
import os
import sys

from . import __version__
from .agent import Agent
from .builtins import BUILTIN_TOOLS, note_tools
from .memory import Knowledge, Memory
from .providers import PROVIDERS, ProviderError, make_provider
from .tools import ToolRegistry

DIM, BOLD, CYAN, RED = "\033[2m", "\033[1m", "\033[36m", "\033[31m"
RESET = "\033[0m"

DEFAULT_STATE_DIR = os.path.join(os.getcwd(), ".kernel")
SYSTEM_PROMPT = (
    "Tu es un agent IA construit sur Kernel, un noyau d'agents léger. "
    "Réponds dans la langue de l'utilisateur. Utilise les outils disponibles "
    "quand c'est utile, et dis clairement quand tu ne sais pas."
)


def build_agent(provider_name: str, model: str | None, state_dir: str,
                verbose: bool = False) -> Agent:
    provider = make_provider(provider_name, model=model)
    registry = ToolRegistry()
    registry.register(*BUILTIN_TOOLS)
    os.makedirs(state_dir, exist_ok=True)
    knowledge = Knowledge(os.path.join(state_dir, "knowledge.json"))
    registry.register(*note_tools(knowledge))
    memory = Memory()
    memory_path = os.path.join(state_dir, "memory.json")
    if os.path.exists(memory_path):
        memory = Memory.load(memory_path)

    def on_event(event_type: str, data: dict) -> None:
        if not verbose:
            return
        if event_type == "tool_call":
            print(f"{DIM}  ⚙ outil : {data['name']}({data['arguments']}){RESET}")
        elif event_type == "tool_result":
            preview = data["result"][:200].replace("\n", " ")
            print(f"{DIM}  ⚙ résultat : {preview}{RESET}")

    return Agent(
        name="assistant",
        provider=provider,
        system=SYSTEM_PROMPT,
        tools=registry,
        memory=memory,
        knowledge=knowledge,
        on_event=on_event,
    )


def cmd_chat(args) -> int:
    try:
        agent = build_agent(args.provider, args.model, args.state_dir, verbose=args.verbose)
    except ProviderError as exc:
        print(f"{RED}{exc}{RESET}")
        return 1
    print(f"{BOLD}Kernel — agent « {agent.name} » sur {args.provider}{RESET}")
    print(f"{DIM}Commandes : /reset (vide la mémoire) /notes /exit{RESET}\n")
    while True:
        try:
            line = input(f"{CYAN}toi>{RESET} ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not line:
            continue
        if line == "/exit":
            return 0
        if line == "/reset":
            agent.memory.clear()
            print(f"{DIM}mémoire effacée{RESET}")
            continue
        if line == "/notes":
            for entry in agent.knowledge.entries[-10:] if agent.knowledge else []:
                print(f"  [#{entry['id']}] {entry['text']}")
            continue
        reply = agent.run(line)
        print(f"{BOLD}agent>{RESET} {reply}\n")
        agent.memory.save(os.path.join(args.state_dir, "memory.json"))


def cmd_run(args) -> int:
    try:
        agent = build_agent(args.provider, args.model, args.state_dir, verbose=args.verbose)
    except ProviderError as exc:
        print(f"{RED}{exc}{RESET}")
        return 1
    print(agent.run(args.prompt))
    agent.memory.save(os.path.join(args.state_dir, "memory.json"))
    return 0


def cmd_providers(_args) -> int:
    print("Fournisseurs disponibles :")
    keys = {
        "claude": "ANTHROPIC_API_KEY",
        "openai": "OPENAI_API_KEY",
        "mistral": "MISTRAL_API_KEY",
        "ollama": "(aucune clé — serveur local)",
        "mock": "(tests)",
    }
    for name in sorted(PROVIDERS):
        env = keys.get(name, "")
        state = "✓" if (not env.startswith("(") and os.environ.get(env)) or env.startswith("(") else "clé absente"
        print(f"  {name:<10} {env:<28} {state}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kernel",
        description="Kernel — noyau léger pour créer des agents IA sur Claude, GPT, Mistral, Ollama…",
    )
    parser.add_argument("--version", action="version", version=f"kernel {__version__}")
    sub = parser.add_subparsers(dest="cmd")

    def add_common(p, with_prompt: bool = False):
        p.add_argument("--provider", default="claude",
                       help="claude | openai/gpt | mistral | ollama | mock")
        p.add_argument("--model", help="Nom du modèle (défaut selon le fournisseur)")
        p.add_argument("--state-dir", default=DEFAULT_STATE_DIR,
                       help="Dossier de l'état (mémoire, notes)")
        p.add_argument("-v", "--verbose", action="store_true",
                       help="Afficher les appels d'outils")
        if with_prompt:
            p.add_argument("prompt", help="Consigne envoyée à l'agent")

    p = sub.add_parser("chat", help="Session interactive avec l'agent")
    add_common(p)
    p.set_defaults(func=cmd_chat)

    p = sub.add_parser("run", help="Envoyer une consigne unique à l'agent")
    add_common(p, with_prompt=True)
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("providers", help="Lister les fournisseurs LLM")
    p.set_defaults(func=cmd_providers)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        parser.print_help()
        return 0
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
