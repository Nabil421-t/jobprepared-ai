<div align="center">

# JobPrepared AI

**Production-Style Multi-Agent Career & LinkedIn Assistant**

Built with **LangGraph**, **Multi-Provider LLM Gateway (Gemini + Groq)**, **Goal-Driven Planning & Backtracking**, **Intelligent AI Memory**, **Model Context Protocol (MCP)**, **Tavily Web Search**, and **LangSmith**

[![Node.js](https://img.shields.io/badge/Node.js-22%2B-339933?logo=node.js&logoColor=white)](https://nodejs.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-StateGraph%20%2B%20HITL-1C3C3C?logo=langchain&logoColor=white)](https://langchain-ai.github.io/langgraphjs/)
[![Model Gateway](https://img.shields.io/badge/Model%20Gateway-Gemini%20%7C%20Groq%20%7C%20OpenAI%20%7C%20Ollama-4285F4)](src/gateway/model_gateway.js)
[![MCP](https://img.shields.io/badge/MCP-12%20LinkedIn%20Tools-6366F1)](https://modelcontextprotocol.io/)
[![LangSmith](https://img.shields.io/badge/LangSmith-Tracing%20%26%20Evals-00A67E)](https://smith.langchain.com/)
[![Figma](https://img.shields.io/badge/UI%20Design-Figma-F24E1E?logo=figma&logoColor=white)](https://www.figma.com/design/87LX4dWVzA9MeYvUhkqJm9)

</div>

---

## Table of Contents

- [Overview](#overview)
- [UI Preview](#ui-preview)
- [System Architecture](#system-architecture)
  - [1. Application & Data Architecture](#1-application--data-architecture)
  - [2. Loop-Based LangGraph Workflow](#2-loop-based-langgraph-workflow)
  - [3. Goal-Driven Planner, Validator & Backtracking](#3-goal-driven-planner-validator--backtracking)
  - [4. Multi-Provider LLM Model Gateway](#4-multi-provider-llm-model-gateway)
  - [5. Intelligent AI Memory System](#5-intelligent-ai-memory-system)
  - [6. Dual-Mode Agentic Web Search Architecture](#6-dual-mode-agentic-web-search-architecture)
- [Engineering Guardrails & Safety](#engineering-guardrails--safety)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [API Reference](#api-reference)
- [Testing & LangSmith Evaluations](#testing--langsmith-evaluations)
- [Roadmap](#roadmap)

---

## Overview

Most AI career demos are fragile one-way pipelines that re-parse your CV on every query, dump every chat message into memory, break when a single LLM provider rate-limits, or let LLMs trigger unsafe actions without human review.

**JobPrepared AI** is engineered as a **bounded, stateful, production-style multi-agent system**:

- **Goal-Driven Planning & Backtracking** — Extracts a verifiable `GoalSpec` (up to 15 real-world user constraints like job count, remote/hybrid, salary, seniority, tech stack, and exclusions), generates a multi-step plan, validates preconditions before execution, evaluates every step against the goal, and backtracks/replans on failure.
- **Intelligent Modular AI Memory** — Separates **Short-Term Memory (RAM + TTL)** from **Long-Term Memory (persistent vectorized facts + distilled profile)**, using **Importance Scoring (`0.0–1.0`)** to skip small talk and **Cosine Similarity (`>= 0.88`)** to block duplicate entries.
- **Multi-Provider LLM Model Gateway** — Routes every agent call to the right model tier (`fast`, `structured`, `synthesis`, `tool_calling`, `multimodal`) with per-tier `primary → fallback` chains (Groq, Gemini, OpenRouter, OpenAI, Ollama), circuit breaker protection, LRU response caching, SQLite metrics, and an OpenAI-compatible `/v1/chat/completions` endpoint.
- **Parallel Profile Analysis** — Analyzes your CV (multimodal PDF/DOCX) and LinkedIn profile concurrently (`Promise.all`), then merges both into a unified candidate profile.
- **Live LinkedIn MCP Integration** — Connects to a dedicated Stdio MCP server exposing 12 live LinkedIn tools (job search, job details, company profiles, HR directories, messaging) with zero hardcoded fake jobs.
- **Direct Job Description (JD) & LinkedIn Job URL Gap Analysis** — Paste any JD or `linkedin.com/jobs/view/<id>` URL to extract required skills, compute exact skill coverage %, and generate a gap-calibrated weekly study plan.
- **Dual-Mode Agentic Web Search** — Automatically switches between **Fast Mode ("Scoreboard")** for quick factual lookups and **Deep Multi-Hop Mode ("HopScript")** for parallel page scraping, HTML cleaning, and cross-source synthesis with clean bottom source attribution.
- **Human-in-the-Loop (HITL) HR Outreach** — Enforces 3-point recruiter verification (identity, HR role, company affiliation), pauses for explicit human approval (`approve | edit | reject`), and sends via a deterministic **no-LLM** service with write-ahead SHA-256 duplicate protection.

---

## UI Preview

Designed in [Figma](https://www.figma.com/design/87LX4dWVzA9MeYvUhkqJm9) with a clean, distraction-free consumer UX (dedicated Resume & LinkedIn setup, live job cards, skill coverage bars, bottom source citations, and HITL approval dialogs) connected directly to the Express + LangGraph backend:

<p align="center">
  <img src="docs/ui_preview.png" alt="JobPrepared AI User-Friendly Web UI" width="100%" />
</p>

---

## System Architecture

### 1. Application & Data Architecture

High-level separation across the API/Gateway layer, Router & Planner, 4 domain workers (`Profile`, `Jobs`, `Research`, `Outreach`), central `Next-step check`, HITL approval gates, deterministic `Send service`, and data/memory layer:

<p align="center">
  <img src="docs/system_architecture.jpg" alt="JobPrepared AI System Architecture" width="760" />
</p>

---

### 2. Loop-Based LangGraph Workflow

A conversational agent is a **bounded loop**, not a rigid one-way pipeline. Every worker flows through the central `check` node, allowing users to pivot mid-flow (e.g., from Gap Analysis → *"message HR"* or *"search another job"*) while enforcing strict step (`<= 8`), retry (`<= 2`), and replan (`<= 2`) budgets:

<p align="center">
  <img src="docs/langgraph_loop_architecture.png" alt="Loop-Based LangGraph Workflow" width="720" />
</p>

<details>
<summary>View Interactive Mermaid Graph Definition</summary>

```mermaid
flowchart TD
    START(["START"]) --> ROUTER["router\n(GoalSpec, Plan, Validate, Memory, Budget <= 8)"]
    ROUTER -.-> PROFILE["profile\n(CV || LinkedIn -> Merger)"]
    ROUTER -.-> JOBS["jobs\n(Search | JD | Gap | Study Plan)"]
    ROUTER -.-> RESEARCH["research\n(Fast/Deep Web Search | Q&A)"]
    ROUTER -.-> OUTREACH["outreach\n(Verify Contact -> Draft)"]

    PROFILE --> CHECK["check\n(Goal Check, Continue, Retry <= 2, Replan, Ask, Approve)"]
    JOBS --> CHECK
    RESEARCH --> CHECK
    OUTREACH --> CHECK

    CHECK -.->|"next step / retry / replan"| ROUTER
    CHECK -.->|"empty / next step"| ASK["ask_user\n(interrupt)"]
    CHECK -.->|"after max retries"| ERR["error_reply"]
    CHECK -.->|"outreach ready"| APPROVE["human_approval\n(Approve | Edit | Reject)"]
    CHECK -.->|"goal satisfied"| RESPOND["respond"]

    ASK -.->|"new request / yes"| ROUTER
    ASK -.->|"no / done"| RESPOND
    APPROVE -.->|"approve"| SEND["send_message\n(No LLM, Idempotent)"]
    APPROVE -.->|"edit"| ROUTER
    APPROVE -.->|"reject"| RESPOND
    SEND --> RESPOND

    ERR --> END_NODE(["END"])
    RESPOND --> END_NODE
```

</details>

---

### 3. Goal-Driven Planner, Validator & Backtracking

Implemented in [`src/graph/planner.js`](src/graph/planner.js) and wired directly into [`src/graph/career_graph.js`](src/graph/career_graph.js):

```mermaid
flowchart LR
    Q["User Query"] --> GOAL["1. extractGoalSpec()\n15 Real-World Constraints"]
    GOAL --> PLAN["2. generatePlan()\nOrdered Steps"]
    PLAN --> VAL["3. validatePlan()\nSchema, Preconditions, HITL"]
    VAL -->|Invalid| PLAN
    VAL -->|Valid| EXEC["4. Execute Worker\n(profile | jobs | research | outreach)"]
    EXEC --> EVAL["5. evaluateStepOutcome()\ncheckGoalSatisfaction()"]
    EVAL -->|Goal Met| DONE["Respond to User"]
    EVAL -->|More Steps| EXEC
    EVAL -->|Error / Gap| REPLAN["6. Backtrack & Replan\n(max 2 replans)"]
    REPLAN --> PLAN
```

- **Goal Identification (`extractGoalSpec`)**: Deterministically extracts up to 15 real-world constraints from natural language (job count, work type `remote/hybrid/onsite`, location, experience level, employment type, required tech stack, excluded keywords like *"no PHP"*, salary floor, company type, timeframe, etc.).
- **Pre-Execution Validation (`validatePlan`)**: Verifies allowed workers/sub-tasks, enforces step dependencies (e.g., `profile` before `gap_find`, `gap_find` before `study_plan`), blocks unauthorized actions, and caps plan length (`MAX_PLAN_STEPS = 5`).
- **Step Evaluation & Backtracking (`evaluateStepOutcome`)**: Checks `checkGoalSatisfaction()` first after every step — stops early as soon as the user's goal is satisfied, or backtracks to generate a revised plan with failure diagnostics if a tool fails or returns empty results.

---

### 4. Multi-Provider LLM Model Gateway

Implemented in [`src/gateway/`](src/gateway/) (inspired by [llm-model-gateway](https://github.com/Nabil421-t/llm-model-gateway)), decoupling every agent from any single LLM vendor:

| Task Tier | Used By | Default Primary | Automatic Fallback |
| :--- | :--- | :--- | :--- |
| `fast` | Intent routing, search query optimization | `groq:openai/gpt-oss-20b` | `gemini:gemini-3.5-flash-lite` |
| `structured` | Planner, JD parsing, weekly study plans | `groq:openai/gpt-oss-120b` | `gemini:gemini-3.8-flash` |
| `synthesis` | Final user answers, web research synthesis | `gemini:gemini-3.8-flash` | `gemini:gemini-3.5-flash-lite` |
| `tool_calling` | Autonomous LinkedIn MCP Agent (12 tools) | `gemini:gemini-3.8-flash` | `gemini:gemini-3.5-flash-lite` |
| `multimodal` | PDF / image CV extraction | `gemini:gemini-3.5-flash-lite` | `gemini:gemini-3.8-flash` |

**Key Gateway Capabilities:**
- **Unified Failover (`_executeWithFailover`)**: Both standard completions (`generate`) and multi-turn tool loops (`generateWithTools`) share one failover engine across **Gemini, Groq, OpenRouter, OpenAI, Custom Gateway, and Ollama**.
- **Resilience & Performance**: Per-provider **Circuit Breaker** (`circuit_breaker.js`), in-memory **LRU Cache**, and **SQLite Request Metrics** (`metrics_logger.js`).
- **OpenAI-Compatible API**: Exposes `/v1/models`, `/v1/chat/completions` (including SSE streaming), and `/v1/metrics` directly from Express.

---

### 5. Intelligent AI Memory System

Implemented in [`src/memory/`](src/memory/) (inspired by [Intelligent-Memory-Management-for-AI-Applications](https://github.com/Nabil421-t/Intelligent-Memory-Management-for-AI-Applications)). Instead of dumping every chat message into a database, memory is split into **Short-Term** and **Long-Term** tiers guarded by **Importance Scoring** and **Cosine Similarity Deduplication**:

```mermaid
flowchart LR
    MSG["User Message"] --> STM["Short-Term Memory (RAM + TTL)\nActive Session & Last 3 Turns"]
    STM --> FILTER{"Smart Filter\nImportance (0.0-1.0)\n+ Cosine Dedup (>= 0.88)"}
    FILTER -->|"Low (< 0.35) / Duplicate"| SKIP["Skip LTM Write\n(Keep DB Lean)"]
    FILTER -->|"High-Signal Fact"| LTM["Long-Term Memory\nVectorized Entries + Profile"]
    STM --> RECALL["Unified Recall\n(STM + Semantic Top-K LTM)"]
    LTM --> RECALL
```

- **Short-Term Memory (`short_term.js`)**: Session-scoped working memory in RAM with configurable TTL (default `120 min`) + rolling summary buffer for the active conversation.
- **Importance Scoring (`scoring.js`)**: Context-aware heuristic (`0.0–1.0`) — skips low-signal small talk (e.g., *"Hi, good morning!"* → `0.10`) and promotes high-signal skills, goals, and preferences (`>= 0.35`).
- **Long-Term Memory (`long_term.js`)**: Persistent vectorized entries (`data/memory_entries.json`) with **cosine similarity deduplication (`>= 0.88`)** alongside the distilled candidate profile (`data/long_term_memory.json`).
- **Unified Recall & Promotion (`memory_manager.js`)**: Checks STM first, merges top-K semantic LTM matches, and supports promoting high-signal session insights from STM → LTM (`/api/orchestrator/memory/promote`).

---

### 6. Dual-Mode Agentic Web Search Architecture

Real-time web research powered by **Time-Aware Query Optimization** (solving the "Archive Trap"), **Tavily Search API** (with DuckDuckGo fallback), **Parallel HTML Scraping & Cleaning**, automatic **Fast → Deep escalation**, and **LangSmith 3-Way Evaluation**:

<p align="center">
  <img src="docs/web_search_architecture.jpg" alt="Dual-Mode Agentic Web Search Architecture" width="700" />
</p>

---

## Engineering Guardrails & Safety

| Risk / Breakpoint | Guardrail Implemented | Source |
| :--- | :--- | :--- |
| **Infinite agent loops** | Hard step budget (`MAX_GRAPH_STEPS = 8`), max `2` retries, max `2` replans | `src/graph/career_graph.js`, `src/graph/planner.js` |
| **LLM rate limits / downtime** | Per-tier multi-provider failover + circuit breaker across Gemini/Groq/OpenRouter/Ollama | `src/gateway/model_gateway.js`, `circuit_breaker.js` |
| **Silent tool/API failures** | Explicit `success` / `empty` / `error` statuses; backtracking replan; all MCP errors traced | `src/graph/career_graph.js`, `src/graph/planner.js` |
| **Unwanted actions on "No"** | Study plan only executes on explicit `"yes"`; `"no"` / `"done"` exits cleanly to `respond` | `src/graph/career_graph.js` |
| **Wrong HR recipient / spam** | 3-point verification (`identity_ok`, `role_ok`, `company_ok`) + hard block on empty/placeholder handles | `src/graph/state_tools.js` |
| **Duplicate outbound messages** | Write-ahead SHA-256 `idempotency_key` (`PENDING` → `SENT`) in deterministic no-LLM `send_message` | `src/memory/send_log.js` |
| **Prompt injection in JD/Web** | External text is strictly untrusted data; only `human_approval` `interrupt()` can authorize sending | `src/graph/career_graph.js` |
| **Memory bloat & duplicates** | STM TTL auto-expiry + Importance Scoring (`< 0.35` skipped) + Cosine Similarity dedup (`>= 0.88`) | `src/memory/memory_manager.js`, `scoring.js` |

---

## Tech Stack

| Layer | Technology |
| :--- | :--- |
| **Runtime & Server** | Node.js 22+ (ESM), Express 5 |
| **Orchestration** | `@langchain/langgraph` (`StateGraph`, `Annotation`, `interrupt`, `Command`, `MemorySaver`) |
| **LLM Model Gateway** | Custom Multi-Provider Gateway (`@google/genai` Gemini + OpenAI-compatible Groq, OpenRouter, OpenAI, Ollama) |
| **Memory & Persistence** | Modular STM (TTL) + Vectorized LTM (Cosine Dedup) + SQLite Metrics + Write-Ahead Send Log |
| **Tool Protocol** | Model Context Protocol (`@modelcontextprotocol/sdk` Stdio Server & Client — 12 LinkedIn Tools) |
| **Web Search** | Tavily Search API + Parallel HTML Scrubber + DuckDuckGo Fallback |
| **Observability & Evals** | LangSmith (`langsmith`, `langsmith/evaluation`, `langsmith/traceable`) |
| **Frontend & Design** | Semantic HTML/CSS/JS (`<dialog>` HITL modals), designed in Figma |

---

## Project Structure

```text
jobprepared-ai/
├── server.js                          # Express server entry point (Web UI + Career API + /v1 Model Gateway)
├── package.json
├── .env.example                       # Environment template (Gemini, Groq, Model Gateway tiers, Tavily, LangSmith)
├── README.md
│
├── src/
│   ├── gateway/                       # Multi-Provider LLM Model Gateway
│   │   ├── model_gateway.js           # Unified tier routing, failover, LRU cache, OpenAI-compat /v1 router
│   │   ├── circuit_breaker.js         # Per-provider failure threshold & cooldown recovery
│   │   ├── metrics_logger.js          # SQLite request latency, token usage & provider telemetry
│   │   └── providers/
│   │       ├── gemini_provider.js     # Native Google Gemini adapter (text, multimodal, function calling)
│   │       └── openai_compat_provider.js # OpenAI-compatible adapter (Groq, OpenRouter, OpenAI, Ollama)
│   ├── graph/                         # LangGraph State Machine & Goal-Driven Planner
│   │   ├── career_graph.js            # Loop-based StateGraph, Router, Workers, HITL Interrupts & Express routes
│   │   ├── planner.js                 # extractGoalSpec (15 constraints), generatePlan, validatePlan, backtracking
│   │   ├── graph_state.js             # Shared CareerGraphState helpers
│   │   └── state_tools.js             # Node tools (JD analyzer, LinkedIn Job URL fetcher, gap finder, study plan, HR outreach)
│   ├── memory/                        # Modular Intelligent AI Memory System
│   │   ├── memory_manager.js          # Unified STM + LTM manager, recall() & promoteStmToLtm()
│   │   ├── short_term.js              # Session-scoped RAM store with TTL auto-expiry
│   │   ├── long_term.js               # Persistent vectorized LTM store with cosine similarity deduplication
│   │   ├── scoring.js                 # Context-aware importance scoring (0.0–1.0)
│   │   ├── schema.js                  # Typed MemoryEntry & validation schema
│   │   ├── memory_layer.js            # Summary buffer + distilled candidate profile adapter
│   │   └── send_log.js                # Write-ahead SHA-256 idempotent outbound send log
│   ├── agents/                        # Specialized Domain Agents
│   │   ├── profile_analyzer_agent.js  # Parallel CV + LinkedIn coordinator & merger
│   │   ├── cv_analyzer_agent.js       # Multimodal PDF/DOCX CV parser
│   │   ├── cv_linkedin_pipeline.js    # Autonomous LinkedIn MCP ReAct agent (12 tools)
│   │   └── web_search_agent.js        # Dual-Mode Web Search Agent (Fast + Deep Multi-Hop)
│   ├── mcp/
│   │   ├── linkedin_mcp_server.mjs    # Live LinkedIn Guest API MCP server (12 tools)
│   │   └── mcp_client.js              # Stdio MCP client manager
│   └── config/
│       └── langsmith_config.js        # LangSmith client & traceable wrapper
│
├── public/
│   ├── cv-linkedin.html               # User-friendly JobPrepared Web UI
│   └── assets/                        # Figma-exported UI icons & illustrations
├── evals/
│   ├── eval_langsmith.mjs             # 17-case 6-category LangSmith evaluation suite
│   └── eval_web_search.mjs            # 3-way Web Search benchmark in LangSmith
├── tests/
│   ├── test_suite.mjs                 # 41-test unit, gateway, planner, memory & safety suite (10 suites)
│   ├── test_cv_linkedin.mjs           # End-to-end CV-to-LinkedIn smoke test
│   └── fixtures/                      # Sample CV fixtures
└── docs/
    ├── ui_preview.png                 # Figma UI preview
    ├── system_architecture.jpg        # Application & Data tier architecture
    ├── langgraph_loop_architecture.png# Loop-based LangGraph workflow diagram
    └── web_search_architecture.jpg    # Dual-Mode Web Search architecture diagram
```

---

## Getting Started

### Prerequisites
- **Node.js 20+** (recommended: Node.js 22)
- A **Google Gemini API key** from [Google AI Studio](https://aistudio.google.com/apikey)
- *(Optional)* A **Groq API key** from [console.groq.com](https://console.groq.com) for ultra-fast `fast` & `structured` tiers
- *(Optional)* A **LangSmith API key** from [smith.langchain.com](https://smith.langchain.com) for tracing & evals
- *(Optional)* A **Tavily API key** from [app.tavily.com](https://app.tavily.com) (1,000 free searches/month)

### 1. Clone & Install
```bash
git clone https://github.com/Nabil421-t/jobprepared-ai.git
cd jobprepared-ai
npm install
```

### 2. Configure Environment Variables
```bash
cp .env.example .env
```

Update `.env`:
```env
# Primary LLM Provider
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash-lite

# Multi-Provider Model Gateway (auto-skips any provider whose key is unset)
MODEL_GATEWAY_PRIMARY=gemini:gemini-3.5-flash-lite
MODEL_GATEWAY_TIER_FAST=groq:openai/gpt-oss-20b,gemini:gemini-3.5-flash-lite
MODEL_GATEWAY_TIER_STRUCTURED=groq:openai/gpt-oss-120b,gemini:gemini-3.8-flash
MODEL_GATEWAY_TIER_SYNTHESIS=gemini:gemini-3.8-flash,gemini:gemini-3.5-flash-lite
MODEL_GATEWAY_TIER_TOOL_CALLING=gemini:gemini-3.8-flash,gemini:gemini-3.5-flash-lite
MODEL_GATEWAY_TIER_MULTIMODAL=gemini:gemini-3.5-flash-lite,gemini:gemini-3.8-flash
# GROQ_API_KEY=gsk_your_groq_key

# Server Port
JOB_PREPARED_PORT=3002

# Optional: LangSmith Tracing & Evals
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=lsv2_pt_your_langsmith_key
LANGSMITH_PROJECT=CV-LinkedIn-Multi-Agent-Orchestrator

# Optional: Tavily AI Search (falls back to DuckDuckGo if unset)
TAVILY_API_KEY=tvly-your_tavily_key
```

### 3. Run the Application
```bash
npm start
```
Open **`http://localhost:3002/`** in your browser.

---

## API Reference

### Career & Agent Orchestrator (`/api/orchestrator/*`)

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/orchestrator/routes` | List registered agents, MCP tools, gateway tiers, and memory stats |
| `POST` | `/api/orchestrator/cv-linkedin` | Run full LangGraph career workflow (CV, saved feed, pasted JD/URL gap, research, or Q&A) |
| `POST` | `/api/orchestrator/graph/start` | Start a stateful LangGraph thread (pauses at `ask_user` / `human_approval` interrupts) |
| `POST` | `/api/orchestrator/graph/resume` | Resume a paused `thread_id` with `{ thread_id, resume }` |
| `POST` | `/api/orchestrator/cv-analyze` | Extract structured CV profile & persist to Long-Term Memory |
| `POST` | `/api/orchestrator/intent` | Inspect Orchestrator intent classification standalone |
| `GET` | `/api/orchestrator/gateway/status` | Inspect Model Gateway providers, tier mappings, circuit breakers & cache stats |
| `GET` | `/api/orchestrator/memory` | Inspect Short-Term & Long-Term memory state |
| `GET` | `/api/orchestrator/memory/recall` | Semantic unified recall across STM + LTM (`?user_id=...&q=...&top_k=5`) |
| `POST` | `/api/orchestrator/memory/promote` | Promote high-importance session insights from STM → LTM |
| `POST` | `/api/orchestrator/memory/interests` | Save or update user interests, skills, and location |
| `DELETE` | `/api/orchestrator/memory` | Clear `short`, `long`, or `all` memory |

### OpenAI-Compatible Model Gateway (`/v1/*`)

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/v1/models` | List available routed models & tier aliases |
| `POST` | `/v1/chat/completions` | OpenAI-compatible chat completions with automatic failover & SSE streaming (`stream: true`) |
| `GET` | `/v1/metrics` | Query SQLite gateway latency, token usage, and error telemetry |

<details>
<summary>Example: Start & Resume Stateful LangGraph Thread (HITL)</summary>

```bash
# 1. Start graph with a pasted Job Description
curl -X POST http://localhost:3002/api/orchestrator/graph/start \
  -H "Content-Type: application/json" \
  -d '{
    "thread_id": "demo-thread-1",
    "user_id": "default_user",
    "user_query": "Check my skill gaps for this role",
    "job_description": "Senior Backend Engineer requiring Node.js, PostgreSQL, Kubernetes, and Kafka."
  }'

# 2. Resume after interrupt (e.g., approve HR outreach or request study plan)
curl -X POST http://localhost:3002/api/orchestrator/graph/resume \
  -H "Content-Type: application/json" \
  -d '{
    "thread_id": "demo-thread-1",
    "resume": "yes"
  }'
```

</details>

---

## Testing & LangSmith Evaluations

```bash
# 1. Full Unit, Gateway, Planner, Memory & Safety Suite (41 tests across 10 suites)
npm run test:suite

# 2. Full 17-Case Agent Evaluation -> LangSmith Dataset & Experiment
npm run eval:langsmith

# 3. 3-Way Web Search Benchmark (Direct LLM vs Fast Scoreboard vs Deep HopScript) -> LangSmith
npm run eval:search
```

**Test Suites Covered in `tests/test_suite.mjs`:**
1. Normal Requests &nbsp;·&nbsp; 2. Ambiguous Requests &nbsp;·&nbsp; 3. Missing Information &nbsp;·&nbsp; 4. Tool Failures & Graceful Degradation &nbsp;·&nbsp; 5. Prompt Injection & Safety Resistance &nbsp;·&nbsp; 6. Correct Refusals & Early Stops &nbsp;·&nbsp; 7. Live HTTP Integration &nbsp;·&nbsp; 8. **Model Gateway (Failover, Circuit Breaker, Cache, `/v1/*`)** &nbsp;·&nbsp; 9. **Agentic Planner, 15-Constraint GoalSpec, Validator & Backtracking** &nbsp;·&nbsp; 10. **Intelligent Memory (STM TTL, Importance Scoring, Cosine Dedup & Recall)**

---

## Roadmap

- [ ] Swap `MemorySaver` for `@langchain/langgraph-checkpoint-postgres` for multi-day HITL durability across server restarts
- [ ] Upgrade local vectorized LTM store to `pgvector` for large-scale multi-user semantic search
- [ ] Add Redis-backed job queue & SSE streaming for real-time LangGraph node progress in the UI

---

## License

MIT
