# 🧬 agentbreeding

**The AI Agent Breeding Platform — Create, Breed & Evolve AI Agents**

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-179%20passing-brightgreen.svg)](#testing)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)

---

**agentbreeding** is an open-source platform that applies **genetic algorithms** and **evolutionary computation** to AI agents. Define agents as reproducible YAML genomes, breed them together to produce hybrids with combined capabilities, evaluate fitness through automated benchmarks, and evolve increasingly powerful agents through natural selection — all backed by any LLM.

```
  🦁 Sales Agent  ×  ✍️ Marketing Agent  =  🚀 Growth Engine
   (persuasion,       (content,              (creates campaigns
    closing)           branding)              AND closes deals)
```

## Why agentbreeding?

| Problem | Today | With agentbreeding |
|---|---|---|
| Building AI agents is complex | Write prompts from scratch | Define agent "genome" in YAML, iterate through breeding |
| Agents are one-dimensional | Each agent does one thing | Cross-breed agents to create multi-capability hybrids |
| No systematic improvement | Manual prompt tweaking | Automated evolution with fitness-based selection |
| No agent reuse or sharing | Everyone starts from zero | Agent Marketplace — share and breed community agents |
| Hard to compare agents | Subjective evaluation | Standardized Eval Arena with LLM-as-Judge |

## Key Features

- **Genome-First Design** — Every agent is a reproducible, version-controlled YAML config
- **4 Breeding Methods** — Crossover, mutation, fusion, and human-directed breeding
- **Evaluation Arena** — 22+ built-in tasks with LLM-as-Judge scoring across sales, marketing, support, and more
- **Automated Evolution** — Tournament selection, adaptive mutation, diversity maintenance, elitism
- **LLM Agnostic** — Works with Claude, GPT, DeepSeek, Gemini, Llama, Mistral, and any LiteLLM-supported model
- **Tool Plugin System** — 5 built-in tools + custom plugin support with function calling
- **Knowledge & RAG** — Vector search, document ingestion, three-tier memory system
- **REST API** — Full FastAPI backend with 29 endpoints, OpenAPI docs, and Python SDK
- **Web Dashboard** — Streamlit-based UI for visual agent management, breeding, and evolution
- **Open Source** — MIT licensed, extensible, community-driven

## Quick Start

### Install

```bash
pip install -e .
```

### Configure

```bash
cp .env.example .env
# Edit .env — add at least one LLM API key:
# ANTHROPIC_API_KEY=sk-ant-...
# or OPENAI_API_KEY=sk-...
# or DEEPSEEK_API_KEY=sk-...
```

### Start MongoDB

```bash
docker run -d --name agentbreeding-mongo -p 27017:27017 mongo:7
```

### Create & Use Agents

```bash
# Create agents from templates
agentbreeding agent create --template sales/closer
agentbreeding agent create --template marketing/copywriter

# List your agents
agentbreeding agent list

# Chat with an agent
agentbreeding agent chat <agent_id>

# Breed a hybrid
agentbreeding breed crossover <sales_id> <marketing_id>

# Evaluate all agents
agentbreeding eval run --agents all --suite quick

# View rankings
agentbreeding eval leaderboard

# Run evolution
agentbreeding evolve run --epochs 1 --suite quick
```

### Launch Dashboard

```bash
pip install -e ".[dashboard]"
streamlit run dashboard/app.py
# Open http://localhost:8501
```

### Start API Server

```bash
pip install -e ".[api]"
uvicorn agentbreeding.api.app:app --reload
# Open http://localhost:8000/docs
```

## How It Works

### The Biology of AI Agents

| Biology | agentbreeding | Description |
|---|---|---|
| **DNA / Genome** | Agent Genome (YAML) | Complete config defining identity, behavior, tools, knowledge |
| **Gene** | Trait | Individual attribute like personality score or capability |
| **Mating** | Breeding | Combining two agent genomes to produce offspring |
| **Mutation** | Mutation | Random variation introduced in offspring genome |
| **Fitness** | Fitness Score | How well an agent performs on evaluation benchmarks |
| **Natural Selection** | Selection | Promoting top performers, retiring poor performers |
| **Generation** | Generation (G0, G1...) | Lineage depth from original agents |

### Agent Lifecycle

```
  CREATE           BREED              EVALUATE          SELECT
    │                │                    │                │
    ▼                ▼                    ▼                ▼
┌────────┐    ┌───────────┐        ┌──────────┐    ┌──────────┐
│ Define  │    │  Combine   │        │  Test on  │    │ Promote  │
│ Genome  │───►│  Parents   │───────►│  Tasks    │───►│  or      │
│ (YAML)  │    │  → Child   │        │  Arena    │    │ Retire   │
└────────┘    └───────────┘        └──────────┘    └──────────┘
```

### Agent Genome

Every agent is 100% defined by its genome YAML:

```yaml
identity:
  name: "Sales Closer"
  domain: "sales"

personality:
  warmth: 0.75          # Friendly ←→ Reserved
  assertiveness: 0.70   # Passive ←→ Direct
  creativity: 0.50      # Conventional ←→ Innovative
  empathy: 0.70         # Task-focused ←→ People-focused

capabilities:
  primary:
    - "lead_qualification"
    - "objection_handling"
    - "closing_techniques"

llm:
  primary_model: "claude-sonnet-4-5-20250514"
  temperature: 0.7

rules:
  hard_rules:
    - "Never share internal pricing"
    - "Escalate if confidence < 40%"

breeding:
  breedable: true
  compatible_domains: ["marketing", "support"]
```

### Breeding Methods

| Method | Description | Use Case |
|---|---|---|
| **Crossover** | Combines two parents with weighted trait blending | Standard breeding — create hybrids |
| **Mutation** | Single parent with random variations | Explore variants of a high performer |
| **Fusion** | Merge 3-6 parents with weighted contributions | Create broad "generalist" agents |
| **Directed** | Human maps each trait to a specific parent | Maximum control, zero randomness |

### Evaluation

Agents are scored on 22+ standardized tasks using LLM-as-Judge:

```
Fitness = 0.35 × Quality + 0.25 × Accuracy + 0.15 × Efficiency
        + 0.15 × Tool Usage + 0.10 × Consistency
```

### Evolution

Each epoch automatically:
1. **Selects** parent pairs (tournament/rank/fitness-proportionate)
2. **Breeds** offspring with adaptive mutation rates
3. **Evaluates** all agents on the task suite
4. **Promotes** top 20%, **archives** middle 60%, **retires** bottom 20%
5. **Checks diversity** and injects mutations if the gene pool converges

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    agentbreeding PLATFORM                    │
│                                                             │
│  CLI  │  REST API  │  Python SDK  │  Web Dashboard          │
│─────────────────────────────────────────────────────────────│
│                                                             │
│  Agent Registry    Breeding Engine    Evaluation Arena       │
│  (CRUD + search)   (4 methods)        (LLM judge + rules)  │
│                                                             │
│  Evolution System  Agent Runtime      Tool Plugins           │
│  (epochs + select) (LLM + tools)     (5 built-in)          │
│                                                             │
│  Knowledge Layer   Memory System      Marketplace            │
│  (RAG + ingest)    (3-tier)          (publish + clone)      │
│─────────────────────────────────────────────────────────────│
│  LiteLLM (any model)  │  MongoDB  │  Qdrant  │  Redis      │
└─────────────────────────────────────────────────────────────┘
```

## Project Structure

```
agentbreeding/
├── agentbreeding/              # Main Python package
│   ├── models/                 # Pydantic data models (genome, breeding, eval)
│   ├── core/                   # Registry, runtime, LLM gateway, memory, database
│   ├── breeding/               # Crossover, mutation, fusion, directed breeders
│   ├── evolution/              # Epoch manager, selection, diversity, adaptive mutation
│   ├── evaluation/             # Arena, runners, LLM judge, fitness calculator
│   ├── tools/                  # Plugin system + 5 built-in tools
│   ├── knowledge/              # Vector store, structured store, RAG, ingestion
│   ├── marketplace/            # Listing, cloning, reviews
│   ├── api/                    # FastAPI REST API with auth
│   ├── cli/                    # Typer CLI with Rich output
│   └── sdk.py                  # Python SDK client
├── dashboard/                  # Streamlit web dashboard (9 pages)
├── templates/                  # Starter agent genome templates
│   ├── sales/closer.yaml
│   ├── marketing/copywriter.yaml
│   └── support/help-desk.yaml
├── tests/                      # 179 tests across 7 test files
├── pyproject.toml
├── Dockerfile
└── docker-compose.yaml         # Full stack: MongoDB + Redis + Qdrant + API + Dashboard
```

## Supported LLM Providers

| Provider | Models | Best For |
|---|---|---|
| **Anthropic** | Claude Sonnet 4.5, Haiku | Complex reasoning, nuanced writing |
| **OpenAI** | GPT-4o, GPT-4o-mini | Multilingual, function calling |
| **DeepSeek** | DeepSeek Chat, Coder | Analytics, coding, cost-effective bulk |
| **Google** | Gemini 2.0 Flash/Pro | Fast classification, multimodal |
| **Meta** | Llama 3.3 (self-hosted) | Privacy-sensitive, offline |
| **Mistral** | Mistral Large/Small | European data residency |
| **Groq** | Llama 3.3 (hosted) | Ultra-fast inference |

## Docker Deployment

```bash
cp .env.example .env    # Add your LLM API keys
docker compose up -d

# API:       http://localhost:8000/docs
# Dashboard: http://localhost:8501
```

## Testing

```bash
pip install -e ".[dev]"
python -m pytest tests/ -v
```

179 tests covering genome validation, all 4 breeding methods, evaluation pipeline, evolution strategies, tool plugins, knowledge layer, REST API, and auth.

## Built-in Tools

| Tool | Description |
|---|---|
| `web_search` | Search the web via DuckDuckGo |
| `calculator` | Math, percentages, financial calculations |
| `email` | Draft structured emails |
| `webhook` | Call any HTTP endpoint |
| `code_executor` | Run Python in a sandbox |

## API Endpoints

29 endpoints across 7 resource groups:

| Group | Endpoints |
|---|---|
| **Agents** | CRUD, chat, execute, lineage |
| **Breeding** | Crossover, mutation, fusion, directed, compatibility check |
| **Evaluation** | Run suite, leaderboard, list tasks |
| **Evolution** | Run epochs, population stats |
| **Tools** | List tools, get schemas |
| **Knowledge** | Create KB, ingest, search |
| **Marketplace** | Browse, publish, clone, review |

Interactive docs at `http://localhost:8000/docs` (Swagger UI).

## Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Write tests for your changes
4. Ensure all tests pass (`python -m pytest tests/ -v`)
5. Submit a Pull Request

## Roadmap

- [ ] **v1.5** — Advanced evolution (multi-objective optimization), visual genome editor
- [ ] **v2.0** — Cloud SaaS, premium marketplace, agent-to-agent negotiation
- [ ] **v3.0** — Multi-modal agents, real-time A/B testing, LoRA breeding
- [ ] **v4.0** — Cross-platform agent federation, AI-assisted genome design

## License

MIT License — see [LICENSE](LICENSE) for details.

## Author

Built by **Hasnain Ali Poonja**

---

*agentbreeding: Where AI agents evolve.*
