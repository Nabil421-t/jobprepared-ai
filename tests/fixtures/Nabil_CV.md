# NABIL
**Backend & Agentic AI Software Engineer**
📍 Sylhet / Dhaka, Bangladesh (Open to Remote & On-Site)
📧 nabil@example.com | 📱 +880-17XX-XXXXXX
🔗 LinkedIn: https://linkedin.com/in/nabil | 💻 GitHub: https://github.com/nabil

---

## PROFESSIONAL SUMMARY
Results-driven **Backend & Agentic AI Engineer** specializing in **Multi-Agent Orchestration (DAG & LangGraph)**, **Model Context Protocol (MCP)** architectures, and **High-Concurrency Distributed Backend Systems** using **Node.js, Express, Python, FastAPI, PostgreSQL, Redis, and Kafka**. Proven track record of reducing multi-agent LLM latency by **92% (from 37.9s to 2.95s)** via deterministic fast-path routing, parallel topological wave execution, and role-based governance pipelines with full **LangSmith observability** and **OAuth 2.1 PKCE** security.

---

## TECHNICAL SKILLS
- **Languages:** JavaScript (ES6+), TypeScript, Python, SQL, C++, Bash
- **Agentic AI & LLM Engineering:** Model Context Protocol (`@modelcontextprotocol/sdk`, FastMCP), LangGraph, LangChain, Google Gemini SDK (`@google/genai`), Multi-Agent DAG Orchestration, Role-Based Agent Governance, Mem0 Long-Term Memory, RAG, Vector Databases (Qdrant), LangSmith Tracing & Evaluation
- **Backend & Distributed Systems:** Node.js, Express.js, FastAPI, RESTful APIs, Microservices, OAuth 2.1 (PKCE + JWT Introspection), Server-Sent Events (SSE), WebSockets
- **Databases, Caching & Messaging:** PostgreSQL, Prisma ORM, MySQL, MongoDB, Redis (Distributed Locks, Lua Scripts, Pub/Sub, BullMQ), Apache Kafka (Idempotent Producers & Dead-Letter Queues)
- **Frontend & UI:** React.js, Next.js, HTML5, CSS3, Tailwind CSS
- **Cloud & DevOps:** Docker, Docker Compose, Nginx (Load Balancing & Reverse Proxy), GitHub Actions (CI/CD), AWS, Linux

---

## FEATURED ENGINEERING PROJECTS

### 1. Enterprise Multi-Agent MCP Router, DAG Orchestrator & Role Governance Engine
**Tech Stack:** *Node.js, Express, Python, Model Context Protocol (MCP), Google Gemini 3.5, Redis, Mem0, OAuth 2.1, LangSmith*
- **6-Domain MCP Ecosystem:** Architected and deployed 6 production MCP servers over Stdio and Streamable HTTP transports covering **Gmail**, **Google Drive**, **Google Classroom**, **CineStar Seat Booking**, **Razorpay Payments**, and **Live LinkedIn Career Discovery** (45+ grounded MCP tools).
- **Dynamic Topological DAG Orchestrator:** Built a dependency-aware DAG Planner and Kahn's Algorithm Topological Wave Executor (`Promise.all`) that decomposes complex multi-domain prompts into parallel execution waves with cross-step variable grounding (`dependsOn`).
- **4-Stage Role-Based Governance Pipeline:** Engineered a deterministic safety pipeline (**Triage & Router ➔ Domain Investigator ➔ Resolution Drafter ➔ Auditor Gatekeeper**) featuring a **3-Stage Read-Only Short-Circuit** for read queries and strict write-action auditing.
- **92% Latency Optimization:** Reduced single-domain agent execution time from **37.9s down to 2.95s** by implementing a 0ms Deterministic Fast-Path Regex Router, LRU Route/DAG Plan Caches, Domain-Scoped Lazy MCP Client Pooling, and Direct Tool Argument Resolution.
- **OAuth 2.1 & LangSmith Observability:** Secured MCP endpoints with OAuth 2.1 PKCE, JWT access/refresh token rotation, and scope enforcement (`mcp:tools`), with hierarchical parent-child run tracing in LangSmith.

### 2. Autonomous 2-Agent CV Analyzer & Live LinkedIn Job Matching Pipeline
**Tech Stack:** *Node.js, Express, Gemini Multimodal PDF Engine, LinkedIn MCP Server, HTML5/CSS3*
- **Agent 1 (`cv_analyzer`):** Built a multimodal PDF/DOCX/TXT resume parser using Gemini native PDF vision and FlateDecode stream extraction to output structured skills, seniority level, education, experience, and inferred target roles.
- **Agent 2 (`linkedin_mcp_server`):** Integrated live LinkedIn Job Search & Job Posting detail scrapers over MCP to automatically match extracted CV skills against real-time LinkedIn vacancies, rank skill overlap, and discover target company HR/Technical Recruiters.

### 3. High-Concurrency Cinema Ticket Booking & Distributed Payment Microservice
**Tech Stack:** *Node.js, Express, PostgreSQL, Prisma ORM, Redis, BullMQ, Apache Kafka, Razorpay MCP, Docker, Nginx*
- **Zero Double-Booking Guarantee:** Prevented race conditions during concurrent seat reservations using **Redis Distributed Locks (`SET NX EX`)** coupled with PostgreSQL transactional isolation.
- **Event-Driven Payment & Notification Pipeline:** Integrated Razorpay order creation, cryptographic signature verification, and refund workflows with **Kafka** event streaming and **BullMQ** background workers for automated booking confirmation emails.
- **Containerized Horizontal Scaling:** Deployed multi-instance Express application servers behind an **Nginx** load balancer with Redis primary/replica caching via **Docker Compose**.

---

## EXPERIENCE

### Backend & Agentic AI Engineer (Project / Independent Builder)
*2024 – Present | Bangladesh*
- Designed and implemented production-ready Agentic AI workflows, custom MCP servers, and distributed backend microservices in Node.js and Python.
- Integrated persistent semantic user memory using **Mem0** and Redis conversation history so autonomous agents retain user preferences, past bookings, and context across sessions.
- Built automated end-to-end verification suites (`test_full_system.mjs`) achieving **10/10 pass rate** across single-domain routing, multi-domain DAG orchestration, and safety governance.

---

## EDUCATION

**B.Sc. in Computer Science & Engineering (CSE)**
*Metropolitan University, Sylhet, Bangladesh*
- **Relevant Coursework:** Data Structures & Algorithms, Object-Oriented Programming, Database Management Systems, Operating Systems, Computer Networks, Artificial Intelligence & Software Engineering.

---

## ACHIEVEMENTS & ACTIVITIES
- **AI Builders & Hackathon Innovator:** Designed multi-agent architectures (*MediGraph AI* & *ShasthyoBondhu AI*) applying DAG orchestration, Redis distributed slot locking, and generic medicine discovery to solve healthcare accessibility challenges in Bangladesh.
- **Open-Source & Modern Web Engineering:** Active builder of MCP integrations, LangGraph agent pipelines, and accessible, high-performance web interfaces.
