# Kernel

**Kernel** est un noyau léger pour créer des **agents IA** qui s'appuient sur le
LLM de ton choix : **Claude, GPT, Mistral, Ollama en local**, ou n'importe quel
endpoint compatible OpenAI. Ton code reste identique, le cerveau se remplace.

**Zéro dépendance** : Python 3.10+, bibliothèque standard uniquement.

```text
┌──────────────────────────────────────────────┐
│                   KERNEL                     │
│                                              │
│   Agent ── boucle : raisonnement → action    │
│     │               (outil) → observation    │
│     ├── Providers : Claude / GPT / Mistral / │
│     │              Ollama / compatible-OpenAI│
│     ├── Tools    : registre d'outils pluggable│
│     ├── Memory   : conversation persistable  │
│     └── Knowledge: notes long terme cherchables│
└──────────────────────────────────────────────┘
```

## Démarrage

```bash
git clone https://github.com/<owner>/kernel.git
cd kernel
export ANTHROPIC_API_KEY=sk-ant-…     # ou OPENAI_API_KEY / MISTRAL_API_KEY
python -m kernel chat                 # session interactive (Claude par défaut)
python -m kernel run "Résume ce projet en 3 points" --provider openai
python -m kernel providers            # voir les fournisseurs et les clés détectées
```

## Créer un agent (API Python)

```python
from kernel import Agent, ToolRegistry, make_provider
from kernel.builtins import BUILTIN_TOOLS

agent = Agent(
    name="assistant",
    provider=make_provider("claude", model="claude-sonnet-4-20250514"),
    system="Tu es un assistant technique précis.",
    tools=ToolRegistry(BUILTIN_TOOLS),
)
print(agent.run("Combien font (144/12) + 58 ?"))
```

La boucle d'agent est automatique : le modèle demande un outil → le noyau
l'exécute → il renvoie le résultat → jusqu'à la réponse finale.

## Ajouter un outil

```python
from kernel import tool, ToolRegistry

@tool(description="Chercher un produit dans le catalogue par mot-clé.")
def search_product(query: str, max_price: float = 100.0) -> list[dict]:
    return catalog.search(query, max_price)   # ta logique

registry = ToolRegistry()
registry.register(search_product)
```

Le schéma JSON des paramètres est déduit des annotations de type (ou fourni
explicitement). L'exécution est protégée : toute exception remonte au modèle
sous forme d'erreur, l'agent ne plante jamais.

## Changer de cerveau

| Fournisseur | Clé d'environnement | Modèle par défaut |
|---|---|---|
| `claude` (Anthropic) | `ANTHROPIC_API_KEY` | `claude-sonnet-4-20250514` |
| `openai` / `gpt` | `OPENAI_API_KEY` | `gpt-4o` |
| `mistral` | `MISTRAL_API_KEY` | `mistral-large-latest` |
| `ollama` (local) | aucune | `llama3.1` |
| `mock` (tests) | aucune | — |

```python
from kernel import make_provider

provider = make_provider("ollama", model="mistral")                    # local
provider = make_provider("openai", base_url="https://api.groq.com/openai/v1",
                         api_key_env="GROQ_API_KEY", model="llama-3.3-70b")  # compatible OpenAI
```

## État de l'agent

- **`Memory`** — historique de conversation, persistable en JSON (`memory.save(path)` / `Memory.load(path)`).
- **`Knowledge`** — notes à long terme avec recherche par mots-clés ; les outils
  `save_note` / `search_notes` l'exposent au modèle.
- La CLI stocke tout dans `.kernel/` du dossier courant (`/reset` pour vider).

## Construire sur le noyau

```python
from kernel import Agent, Memory, ToolRegistry, make_provider

agent = Agent(
    name="veille-securite",
    provider=make_provider("claude"),
    system="Tu surveilles les CVE et rédiges des alertes concises.",
    tools=ToolRegistry(BUILTIN_TOOLS),
    memory=Memory.load("etat/veille.json"),   # mémoire longue durée
    max_iterations=12,
)

def on_event(kind, data):
    if kind == "tool_call":
        print("→", data["name"])

agent.on_event = on_event
alerte = agent.run("Vérifie les nouveautés CVE sur le sujet TLS et rédige une alerte.")
```

## Tests

```bash
python -m unittest discover -s tests -v
```

12 tests couvrent la boucle d'agent, les outils, la mémoire, les notes et les fournisseurs.

## Licence

[MIT](LICENSE)
