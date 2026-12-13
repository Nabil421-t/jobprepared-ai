<div align="center">

# JobPrepared AI

**Production-Style Multi-Agent Career & LinkedIn Assistant**

Built with **LangGraph**, **Google Gemini**, **Model Context Protocol (MCP)**, **Tavily Web Search**, and **LangSmith**

[![Node.js](https://img.shields.io/badge/Node.js-22%2B-339933?logo=node.js&logoColor=white)](https://nodejs.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-StateGraph%20%2B%20HITL-1C3C3C?logo=langchain&logoColor=white)](https://langchain-ai.github.io/langgraphjs/)
[![Gemini](https://img.shields.io/badge/Google%20Gemini-3.5%20Flash%20Lite-4285F4?logo=google&logoColor=white)](https://aistudio.google.com/)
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
  - [3. Dual-Mode Agentic Web Search Architecture](#3-dual-mode-agentic-web-search-architecture)
- [Engineering Guardrails & Safety](#engineering-guardrails--safety)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [API Reference](#api-reference)
- [Testing & LangSmith Evaluations](#testing--langsmith-evaluations)
- [Roadmap](#roadmap)

---

## Overview

Most AI career demos are fragile one-way pipelines that re-parse your CV on every query, hallucinate outdated jobs, fail silently on errors, or let LLMs trigger unsafe actions without human review.

**JobPrepared AI** solves this with a **loop-based, stateful multi-agent architecture**:
- **Upload your CV once** — compact **Long-Term Memory** remembers your distilled profile, core skills, and interests so returning users get personalized job feeds without re-uploading a CV.
- **Parallel Profile Analysis** — analyzes your CV (multimodal PDF/DOCX) and LinkedIn profile concurrently (`Promise.all`), then reconciles both into a unified profile.
- **Live LinkedIn MCP Integration** — fetches real-time LinkedIn job listings, job details, and company HR directories via a dedicated Stdio MCP server (zero hardcoded fake jobs).
- **Direct Job Description (JD) Gap & Study Plan** — paste any JD to extract required skills, compute exact skill coverage %, and generate a gap-calibrated weekly learning roadmap with mini-projects.
- **Dual-Mode Agentic Web Search** — automatically switches between **Fast Mode ("Scoreboard")** for quick factual lookups and **Deep Multi-Hop Mode ("HopScript")** for parallel page scraping and cross-source synthesis.
- **Human-in-the-Loop (HITL) HR Outreach** — enforces 3-point recruiter verification (identity, HR role, company affiliation), pauses for explicit human approval (`approve | edit | reject`), and sends via a deterministic **no-LLM** service with write-ahead duplicate protection.

---

## UI Preview

Designed in [Figma](https://www.figma.com/design/87LX4dWVzA9MeYvUhkqJm9) with a clean, distraction-free consumer UX (no developer jargon or debug clutter) and connected directly to the Express + LangGraph backend:

<p align="center">
  <img src="docs/ui_preview.png" alt="JobPrepared AI User-Friendly Web UI" width="100%" />
</p>

---

## System Architecture

### 1. Application & Data Architecture

High-level separation across the API/Router layer, 4 domain workers (`Profile`, `Jobs`, `Research`, `Outreach`), central `Next-step check`, HITL approval gates, deterministic `Send service`, and data/memory layer:

<p align="center">
  <img src="docs/system_architecture.jpg" alt="JobPrepared AI System Architecture" width="760" />
</p>

---

### 2. Loop-Based LangGraph Workflow

A conversational agent is a **bounded loop**, not a rigid one-way pipeline. Every worker flows through the central `check` node, allowing the user to pivot mid-flow (e.g., from Gap Analysis → *"message HR"* or *"search another job"*) while enforcing strict step (`<= 8`) and retry (`<= 2`) budgets:

<p align="center">
  <img src="docs/langgraph_loop_architecture.png" alt="Loop-Based LangGraph Workflow" width="720" />
</p>

<details>
<summary>View Interactive Mermaid Graph Definition</summary>

```mermaid
flowchart TD
    START(["START"]) --> ROUTER["router\n(Intent, Memory, Step Budget <= 8)"]
    ROUTER -.-> PROFILE["profile\n(CV || LinkedIn -> Merger)"]
    ROUTER -.-> JOBS["jobs\n(Search | JD | Gap | Study Plan)"]
    ROUTER -.-> RESEARCH["research\n(Fast/Deep Web Search | Q&A)"]
    ROUTER -.-> OUTREACH["outreach\n(Verify Contact -> Draft)"]

    PROFILE --> CHECK["check\n(Continue, Retry <= 2, Ask, Approve, Finish)"]
    JOBS --> CHECK
    RESEARCH --> CHECK
    OUTREACH --> CHECK

    CHECK -.->|"retry / continue"| ROUTER
    CHECK -.->|"empty / next step"| ASK["ask_user\n(interrupt)"]
    CHECK -.->|"after 2 retries"| ERR["error_reply"]
    CHECK -.->|"outreach ready"| APPROVE["human_approval\n(Approve | Edit | Reject)"]
    CHECK -.->|"done"| RESPOND["respond"]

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

### 3. Dual-Mode Agentic Web Search Architecture

Real-time web research powered by **Time-Aware Query Optimization** (solving the "Archive Trap"), **Tavily Search API** (with DuckDuckGo fallback), **Parallel HTML Scraping & Cleaning**, automatic **Fast → Deep escalation**, and **LangSmith 3-Way Evaluation**:

<p align="center">
  <img src="docs/web_search_architecture.jpg" alt="Dual-Mode Agentic Web Search Architecture" width="700" />
</p>

---

## Engineering Guardrails & Safety

| Risk / Breakpoint | Guardrail Implemented | Source |
| :--- | :--- | :--- |
| **Infinite agent loops** | Hard step budget (`MAX_GRAPH_STEPS = 8`) in `router` & `check` | `src/graph/career_graph.js` |
| **Silent tool/API failures** | Separate `success` / `empty` / `error` statuses; max `2` retries → `error_reply`; all MCP errors traced | `src/graph/career_graph.js` |
| **Unwanted actions on "No"** | Study plan only executes on explicit `"yes"`; `"no"` / `"done"` exits cleanly to `respond` | `src/graph/career_graph.js` |
| **Wrong HR recipient / spam** | 3-point verification (`identity_ok`, `role_ok`, `company_ok`) + hard block on empty/placeholder handles | `src/graph/state_tools.js` |
| **Duplicate outbound messages** | Write-ahead SHA-256 `idempotency_key` (`PENDING` → `SENT`) in deterministic no-LLM `send_message` | `src/memory/send_log.js` |
| **Prompt injection in JD/Web** | External text is strictly untrusted data; only `human_approval` `interrupt()` can authorize sending | `src/graph/career_graph.js` |
| **Context / memory bloat** | Short-Term Summary Buffer (last 3 turns + rolling summary) + Long-Term distilled profile (no raw CV arrays) | `src/memory/memory_layer.js` |

---

## Tech Stack

| Layer | Technology |
| :--- | :--- |
| **Runtime & Server** | Node.js 22+ (ESM), Express 5 |
| **Orchestration** | `@langchain/langgraph` (`StateGraph`, `Annotation`, `interrupt`, `Command`, `MemorySaver`) |
| **LLM** | Google Gemini (`@google/genai` — `gemini-3.5-flash-lite`) |
| **Tool Protocol** | Model Context Protocol (`@modelcontextprotocol/sdk` Stdio Server & Client) |
| **Web Search** | Tavily Search API + Parallel HTML Scrubber + DuckDuckGo Fallback |
| **Observability & Evals** | LangSmith (`langsmith`, `langsmith/evaluation`, `langsmith/traceable`) |
| **Frontend & Design** | Semantic HTML/CSS/JS (`<dialog>` HITL modals), designed in Figma |

---

## Project Structure

```text
jobprepared-ai/
├── server.js                          # Express server entry point (API + Web UI)
├── package.json
├── .env.example                       # Environment template
├── .gitignore
├── README.md
│
├── src/
│   ├── graph/
│   │   ├── career_graph.js            # Loop-based LangGraph StateGraph, Intent Router & Express routes
│   │   ├── graph_state.js             # Shared GraphState helpers
│   │   └── state_tools.js             # Node tools (JD analyzer, gap finder, study plan, HR outreach, response)
│   ├── agents/
│   │   ├── profile_analyzer_agent.js  # Parallel CV + LinkedIn coordinator & merger
│   │   ├── cv_analyzer_agent.js       # Gemini multimodal CV parser
│   │   ├── cv_linkedin_pipeline.js    # Autonomous LinkedIn MCP ReAct agent
│   │   └── web_search_agent.js        # Dual-Mode Web Search Agent (Fast + Deep Multi-Hop)
│   ├── mcp/
│   │   ├── linkedin_mcp_server.mjs    # Live LinkedIn Guest API MCP server (12 tools)
│   │   └── mcp_client.js              # Stdio MCP client manager
│   ├── memory/
│   │   ├── memory_layer.js            # Short-Term Summary Buffer + Long-Term compact profile
│   │   └── send_log.js                # Write-ahead SHA-256 idempotent send log
│   └── config/
│       └── langsmith_config.js        # LangSmith client & traceable wrapper
│
├── public/
│   └── cv-linkedin.html               # User-friendly JobPrepared Web UI
├── evals/
│   ├── eval_langsmith.mjs             # 17-case 6-category LangSmith evaluation suite
│   └── eval_web_search.mjs            # 3-way Web Search benchmark in LangSmith
├── tests/
│   ├── test_suite.mjs                 # 19-test unit & safety suite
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
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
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

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/orchestrator/routes` | List registered agents, MCP tools, and memory tiers |
| `POST` | `/api/orchestrator/cv-linkedin` | Run full LangGraph career workflow (CV, memory feed, pasted JD gap, research, or Q&A) |
| `POST` | `/api/orchestrator/graph/start` | Start a stateful LangGraph thread (pauses at `ask_user` / `human_approval` interrupts) |
| `POST` | `/api/orchestrator/graph/resume` | Resume a paused `thread_id` with `{ thread_id, resume }` |
| `POST` | `/api/orchestrator/cv-analyze` | Extract structured CV profile only & persist to Long-Term Memory |
| `POST` | `/api/orchestrator/intent` | Inspect Orchestrator intent classification standalone |
| `GET` | `/api/orchestrator/memory` | Inspect Short-Term & Long-Term memory |
| `POST` | `/api/orchestrator/memory/interests` | Save or update user interests, skills, and location |
| `DELETE` | `/api/orchestrator/memory` | Clear `short`, `long`, or `all` memory |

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
# 1. Fast Unit & Safety Suite (19 tests across 6 categories: normal, ambiguous, missing info, failures, prompt injection, refusals)
npm run test:suite

# 2. Full 17-Case Agent Evaluation -> LangSmith Dataset & Experiment
npm run eval:langsmith

# 3. 3-Way Web Search Benchmark (Direct LLM vs Fast Scoreboard vs Deep HopScript) -> LangSmith
npm run eval:search
```

---

## Roadmap

- [ ] Swap `MemorySaver` for `@langchain/langgraph-checkpoint-postgres` for multi-day HITL durability across server restarts
- [ ] Add `pgvector` semantic retrieval across historical CVs, JDs, and saved job postings
- [ ] Add Redis-backed job queue & SSE streaming for real-time node progress in the UI

---

## License

MIT
