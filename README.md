# GARUDA — Agentic Evidence-Backed AI Research Engine (v2.0)

> **Research Beyond Answers.**  
> A lightweight, transparent, multi-agent research engine that plans multi-query web searches, extracts factual claims, checks **true source independence**, separates **publication dates from article body dates**, detects **contradictions vs timeframe shifts**, and generates **citation-grounded reports**.

---

## ✨ Key Features

- **11-Agent Research Pipeline** coordinated by `backend/orchestrator.py`
- **Free-First, Provider-Independent LLM Layer** (`backend/services/llm_service.py`)
  - No mandatory billing or credit card required.
  - Zero paid APIs used as hidden fallbacks.
  - Automatically falls back to **honest deterministic heuristic mode** when no API key is configured.
- **Anti-Hallucination Citation Guard** — validates every `[S#]` citation against real extracted URLs.
- **True Source Independence** — groups subdomains by root domain and excludes near-verbatim syndicated/copied text from double-counting.
- **Publication vs Body Date Separation** — reads real HTML/JSON-LD publication metadata instead of mistaking historical dates mentioned in an article for its publication date.
- **Real-Time Streaming UI** — FastAPI Server-Sent Events (`/research/stream`) connected to a responsive cream/white/orange web interface (no Node.js build step required, ultra-fast on 4 GB RAM!).
- **Safety Built-In** — SSRF blocking for local/private IPs, response byte caps, content-type filtering, Pydantic validation, TTL caching, and HTML escaping in the UI.

---

## 🚀 Quick Start (Beginner-Friendly)

### 1. Open the project folder and create a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\activate
```

### 2. Install dependencies

```powershell
pip install -r requirements.txt
```

### 3. (Optional, Recommended) Add ONE free LLM API key

Copy `.env.example` to `.env`:

```powershell
copy .env.example .env
```

Open `.env` and add **any one** free key below (**no credit card required**):

| Provider | Where to get key | Free Tier Reality Check |
| --- | --- | --- |
| **Groq** (`GROQ_API_KEY`) | https://console.groq.com/keys | No credit card, fast inference. Strict organization-wide RPM/RPD/TPD limits apply per model (e.g., ~10 RPM / 100 RPD on `openai/gpt-oss-120b`). |
| **Google AI Studio Gemini** (`GEMINI_API_KEY`) | https://aistudio.google.com/apikey | No credit card. Flash / Flash-Lite models only; check live quotas in AI Studio. Note: free-tier prompts may be used by Google to improve models. |
| **OpenRouter** (`OPENROUTER_API_KEY`) | https://openrouter.ai/keys | No credit card. GARUDA strictly allows **only** `openrouter/free` or `:free` models (~20 RPM / 50 RPD shared without credits). |
| **GitHub Models** (`GITHUB_TOKEN`) | https://github.com/settings/tokens | Free GitHub account with prototyping rate limits. |

> **What about local LLMs (Ollama) on 4 GB RAM / Intel i3-6006U?**  
> Windows uses ~2 GB RAM idle, leaving <2 GB free. Standard 7B–8B models will crash/swap severely. Even tiny 0.5B–1.5B models run very slowly (~1–3 tokens/sec) with weak research reasoning. That is why GARUDA **does not force local LLM installation** and recommends a genuinely free hosted API instead (while keeping `CUSTOM_LLM_BASE_URL` available if you ever upgrade hardware).

> **No API key yet?** GARUDA still runs end-to-end in honest `heuristic_fallback` mode and clearly labels it in the UI!

### 4. Run GARUDA

```powershell
uvicorn backend.main:app --reload
```

Open your browser at: **http://127.0.0.1:8000**

API docs (Swagger): **http://127.0.0.1:8000/docs**

---

## 🧪 Running Tests

```powershell
pytest -v
```

---

## 🏗 Project Structure

```text
GARUDA/
├── backend/
│   ├── main.py                  # FastAPI server, REST + SSE streaming, static frontend
│   ├── orchestrator.py          # Multi-stage 11-agent coordinator
│   ├── schemas/
│   │   └── models.py            # Pydantic request/response schemas
│   ├── services/
│   │   ├── config.py            # .env settings loader
│   │   ├── cache_service.py     # Thread-safe TTL cache
│   │   ├── llm_service.py       # Free provider-independent LLM router
│   │   └── url_utils.py         # Canonical URLs, root domain, SSRF guard, stemming
│   └── agents/
│       ├── query_agent.py
│       ├── planner.py
│       ├── search_agent.py
│       ├── extraction_agent.py
│       ├── source_quality_agent.py
│       ├── relevance_agent.py
│       ├── evidence_agent.py
│       ├── evidence_comparison_agent.py
│       ├── contradiction_agent.py
│       ├── verification_agent.py
│       └── report_agent.py
├── frontend/
│   ├── index.html               # Landing page + live research workspace
│   ├── styles.css               # Cream / white / orange design system
│   └── app.js                   # Real SSE + REST integration
├── tests/
│   └── test_garuda.py           # Unit & API tests
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## ⚠️ Honest Limitations

1. DuckDuckGo public search can occasionally rate-limit or return noisy results; some websites block automated scraping (403/JavaScript-only pages).
2. In `heuristic_fallback` mode (no API key), claim extraction and contradiction checks rely on linguistic rules rather than deep semantic understanding.
3. Free LLM tiers have daily/minute rate limits — GARUDA batches calls (~4–5 calls per research run) to stretch free quotas, and gracefully falls back if `429` occurs.
4. No automated tool guarantees absolute truth. For medical, legal, financial, or academic work, always click through and verify primary sources.
5. Persistent research history/saved sessions and PDF extraction are not yet implemented.
