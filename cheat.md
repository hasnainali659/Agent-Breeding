# agentbreeding Cheat Sheet

Quick reference for all CLI commands, API endpoints, and common workflows.

---

## Installation

```bash
# Install from source
pip install -e .

# With all extras (dev + api + dashboard + knowledge)
pip install -e ".[all]"

# Configure
cp .env.example .env   # Add your LLM API key(s)
```

## Start Infrastructure

```bash
# MongoDB only (minimum required)
docker run -d --name agentbreeding-mongo -p 27017:27017 mongo:7

# Full stack (MongoDB + Redis + Qdrant + API + Dashboard)
docker compose up -d
```

---

## CLI Commands

### Agent Management

```bash
agentbreeding agent create --template sales/closer      # Create from template
agentbreeding agent create --template marketing/copywriter
agentbreeding agent create --template support/help-desk
agentbreeding agent create --genome my_agent.yaml        # Create from YAML file
agentbreeding agent list                                 # List all agents
agentbreeding agent list --domain sales                  # Filter by domain
agentbreeding agent show <agent_id>                      # Show agent details
agentbreeding agent chat <agent_id>                      # Interactive chat
agentbreeding agent export <agent_id>                    # Export genome YAML
agentbreeding agent export <agent_id> --output agent.yaml
agentbreeding agent delete <agent_id>                    # Delete agent
agentbreeding agent delete <agent_id> --force            # Skip confirmation
```

**Chat session commands:**
- `/quit` — Exit chat
- `/stats` — Show session token/cost stats
- `/reset` — Clear conversation history

### Breeding

```bash
# Crossover (combine two parents)
agentbreeding breed crossover <parent_a> <parent_b>
agentbreeding breed crossover <parent_a> <parent_b> --strategy dominant --dominance 0.7
agentbreeding breed crossover <parent_a> <parent_b> --mutation-rate 0.2
agentbreeding breed crossover <parent_a> <parent_b> --seed 42   # Reproducible

# Mutation (single parent variant)
agentbreeding breed mutate <parent_id>
agentbreeding breed mutate <parent_id> --rate 0.3

# Fusion (3-6 parents)
agentbreeding breed fuse <id1> <id2> <id3>
agentbreeding breed fuse <id1> <id2> <id3> --weights 0.4,0.3,0.3

# Family tree
agentbreeding breed lineage <agent_id>
```

### Evaluation

```bash
# Run evaluation
agentbreeding eval run --agents all --suite quick           # Quick (cheapest)
agentbreeding eval run --agents all --suite all             # Full eval
agentbreeding eval run --agents all --suite sales_standard  # Domain-specific

# Compare agents
agentbreeding eval compare <agent_a> <agent_b>

# Rankings
agentbreeding eval leaderboard
agentbreeding eval leaderboard --domain sales
```

**Task suites:**
| Suite | Tasks | Cost/Agent |
|---|---|---|
| `quick` | ~3 (1 easy per domain) | ~$0.01 |
| `sales_standard` | 7 sales tasks | ~$0.05 |
| `marketing_standard` | 6 marketing tasks | ~$0.05 |
| `support_standard` | 5 support tasks | ~$0.04 |
| `all` | 22 tasks | ~$0.15 |

### Evolution

```bash
agentbreeding evolve status                        # Check population readiness
agentbreeding evolve run                           # Run 1 epoch
agentbreeding evolve run --epochs 5                # Run 5 epochs
agentbreeding evolve run --epochs 3 --suite quick  # Cheap evolution
agentbreeding evolve run --offspring 3             # 3 offspring per epoch
agentbreeding evolve run --selection rank          # Rank-based selection
agentbreeding evolve run --mutation 0.3            # Higher mutation rate
```

### Tools

```bash
agentbreeding tool list                # List all available tools
agentbreeding tool test calculator     # Test a tool's connectivity
agentbreeding tool install ./plugin.py # Install custom plugin
```

### Knowledge Bases

```bash
agentbreeding kb create --name "docs" --type vector    # Create vector KB
agentbreeding kb ingest docs --file document.pdf       # Ingest a file
agentbreeding kb ingest docs --directory ./data/        # Ingest directory
agentbreeding kb search docs "how does pricing work?"  # Semantic search
```

---

## API Endpoints

Base URL: `http://localhost:8000/v1`

### Authentication

All mutating endpoints require `X-API-Key` header.

```bash
# Generate a key (Python)
python -c "from agentbreeding.api.auth import generate_api_key; print(generate_api_key('my-org'))"

# Use in requests
curl -H "X-API-Key: ab_..." http://localhost:8000/v1/agents
```

### Agents

```
POST   /v1/agents                    Create agent
GET    /v1/agents                    List agents
GET    /v1/agents/{id}               Get agent
PUT    /v1/agents/{id}               Update agent
DELETE /v1/agents/{id}               Delete agent
POST   /v1/agents/{id}/chat          Chat with agent
POST   /v1/agents/{id}/execute       Execute task
GET    /v1/agents/{id}/lineage       Get family tree
```

### Breeding

```
POST   /v1/breeding/crossover        Breed two agents
POST   /v1/breeding/mutation         Create mutant
POST   /v1/breeding/fusion           Fuse 3+ agents
POST   /v1/breeding/directed         Human-directed breeding
GET    /v1/breeding/compatibility    Check compatibility
```

### Evaluation

```
POST   /v1/evaluation/run            Run eval suite
GET    /v1/evaluation/leaderboard    Get rankings
GET    /v1/evaluation/tasks          List eval tasks
```

### Evolution

```
POST   /v1/evolution/epoch           Run evolution epoch(s)
GET    /v1/evolution/population      Population stats
```

### Tools & Knowledge

```
GET    /v1/tools                     List tools
GET    /v1/tools/{id}/schema         Get tool schema
POST   /v1/knowledge                 Create KB
POST   /v1/knowledge/{id}/ingest     Ingest text
POST   /v1/knowledge/{id}/search     Search KB
```

### Marketplace

```
GET    /v1/marketplace/agents        Browse marketplace
POST   /v1/marketplace/publish       Publish agent
POST   /v1/marketplace/agents/{id}/clone   Clone agent
POST   /v1/marketplace/agents/{id}/reviews Add review
```

---

## Python SDK

```python
from agentbreeding.sdk import AgentBreeding

async with AgentBreeding(api_key="ab_...", base_url="http://localhost:8000") as ab:
    # Create
    agent = await ab.agents.create(genome={"identity": {"name": "My Agent", "domain": "sales"}})

    # Chat
    response = await ab.agents.chat(agent["agent_id"], "How much does it cost?")

    # Breed
    hybrid = await ab.breeding.crossover(parent_a=id1, parent_b=id2)

    # Evaluate
    results = await ab.evaluation.run(agent_ids=[id1, id2], task_suite="quick")

    # Evolve
    epoch = await ab.evolution.run_epoch(epochs=1)

    # Leaderboard
    rankings = await ab.evaluation.leaderboard(domain="sales")
```

---

## Common Workflows

### First Time Setup (5 minutes)

```bash
pip install -e .
cp .env.example .env                              # Add OPENAI_API_KEY or ANTHROPIC_API_KEY
docker run -d -p 27017:27017 mongo:7
agentbreeding agent create --template sales/closer
agentbreeding agent create --template marketing/copywriter
agentbreeding agent list
agentbreeding agent chat <id>                      # Test one agent
```

### Breed Your First Hybrid

```bash
agentbreeding agent list                           # Get IDs
agentbreeding breed crossover <sales_id> <marketing_id>
agentbreeding agent show <offspring_id>            # Inspect the hybrid
agentbreeding agent chat <offspring_id>            # Talk to it
```

### Evaluate & Compare

```bash
agentbreeding eval run --agents all --suite quick
agentbreeding eval leaderboard
agentbreeding eval compare <parent_id> <offspring_id>
```

### Run Evolution

```bash
agentbreeding evolve status                        # Ensure 2+ agents with scores
agentbreeding evolve run --epochs 3 --suite quick
agentbreeding eval leaderboard                     # See who survived
```

### Budget-Friendly Testing

```bash
# Use DeepSeek (cheapest)
# In .env: DEFAULT_LLM_MODEL=deepseek-chat

agentbreeding agent create --template sales/closer
agentbreeding agent create --template marketing/copywriter
agentbreeding breed crossover <id1> <id2>
agentbreeding eval run --agents all --suite quick
agentbreeding eval leaderboard
# Total cost: ~$0.05
```

---

## Genome Templates

| Template | Command |
|---|---|
| Sales Closer | `--template sales/closer` |
| Marketing Copywriter | `--template marketing/copywriter` |
| Help Desk Support | `--template support/help-desk` |

### Recommended Breeding Pairs

| Parent A | Parent B | Offspring Superpower |
|---|---|---|
| Sales Closer | Copywriter | Creates campaigns AND closes deals |
| Sales Closer | Help Desk | Sells AND supports customers |
| Copywriter | Help Desk | Turns support into marketing content |

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `ANTHROPIC_API_KEY` | — | Claude API key |
| `OPENAI_API_KEY` | — | GPT API key |
| `DEEPSEEK_API_KEY` | — | DeepSeek API key |
| `GOOGLE_API_KEY` | — | Gemini API key |
| `MONGODB_URI` | `mongodb://localhost:27017` | MongoDB connection |
| `MONGODB_DATABASE` | `agentbreeding` | Database name |
| `REDIS_URL` | `redis://localhost:6379` | Redis URL |
| `QDRANT_URL` | `http://localhost:6333` | Qdrant vector DB |
| `DEFAULT_LLM_MODEL` | `claude-sonnet-4-5-20250514` | Default model |
| `LOG_LEVEL` | `INFO` | Logging level |

---

## Ports

| Service | Port | URL |
|---|---|---|
| REST API | 8000 | http://localhost:8000/docs |
| Dashboard | 8501 | http://localhost:8501 |
| MongoDB | 27017 | — |
| Redis | 6379 | — |
| Qdrant | 6333 | http://localhost:6333 |

---

## Troubleshooting

| Issue | Fix |
|---|---|
| `Agent not found` | Use full agent ID from `agent list` (partial IDs also work) |
| `No current event loop` | Use `asyncio.run()` not `get_event_loop()` |
| MongoDB connection refused | Start MongoDB: `docker run -d -p 27017:27017 mongo:7` |
| LLM calls failing | Check your API key in `.env` |
| Breeding "incompatible" | Agents too similar (>80%) or `breedable: false` in genome |
| Evolution needs 2+ agents | Create and evaluate at least 2 agents first |
| CLI `Optional[str]` error | Upgrade Typer: `pip install "typer>=0.12.0"` |
