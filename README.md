# Smart Study Buddy v2: a multi-agent, grounded study assistant

A signed-in user chats with a **router** that sends each request to a specialist agent (**Q&A**, **quiz** or **summarizer**). The agents answer **only from the notes**, which are the shared lecture notes plus any files the user uploads, and they **cite the exact passage** they used. If the notes don't contain the answer, it says so instead of guessing. An opt-in **web search** can add outside information, clearly labelled as such.

It is served by a FastAPI app with Google sign-in, per-user daily limits, input/output guardrails and request tracing.

> **Status.** The application is built and tested (285 unit tests, plus real-server runs against OpenAI and Pinecone). **Not yet done:** the Docker image has not been built successfully and nothing is deployed yet, so there is no live demo link. See [Deployment](#deployment-status). Web search has so far been tested only with a test stand-in for the Tavily service, not against the live service.
>
> **Version 1** (a single RAG chain, the baseline this builds on) is in the [parent folder](../README.md).

## Why I built it this way

v1 was one retrieval chain with a measured baseline. v2 asks: *what do routing, agents, reranking and hybrid search actually buy, and what do they cost?* So the project is as much about **measuring** as building, and the [evaluation section](#evaluation) reports the result honestly, including that **v2 is not more accurate than the v1 chain on this small test set** (it adds capabilities, and costs latency).

## What it does

| Feature | How it works |
|---|---|
| **Questions with citations** | Answers come only from retrieved passages and cite `[file, p.N]`. A cited source that wasn't actually retrieved is refused. |
| **Quizzes** | "Quiz me with 5 questions on hybrid search": 1 to 10 questions, each with a short answer and a citation. Written only from the notes, never from the web. |
| **Summaries** | 4 to 8 cited bullets (about 200 words) on a topic or on one of your uploaded files. |
| **Your own files** | Upload PDF, TXT or Markdown. Files are private to the signed-in user, held in memory, searched together with the shared notes, and deleted on sign-out. |
| **Web search (opt-in)** | A per-message toggle. Notes are searched first; web facts are cited by URL and labelled "From the web". An egress filter blocks queries that copy text out of your files. |
| **Follow-ups** | "And how do you reduce that risk?" works: the conversation is remembered for the session. |
| **How-to tab** | An in-app guide whose numbers (limits, features on/off) come from the live server settings, so it can't go stale. |

## Architecture

```mermaid
flowchart TB
    B["Browser chat page<br/>Chat tab · How to use tab"] -->|"Google ID token"| AUTH
    subgraph API["FastAPI service"]
        AUTH["Auth<br/>verify token → email allowlist → signed cookie"] --> LIM["Limits<br/>daily caps · concurrency cap · body size"]
        LIM --> GIN
        subgraph ORCH["Orchestrator (one trace per request)"]
            GIN["Input guardrails<br/>rules + Moderation API"] --> R{"Router<br/>qa · quiz · summarize · out of scope"}
            R --> QA["Q&A agent"]
            R --> QZ["Quiz agent"]
            R --> SM["Summarizer agent"]
            QA --> GOUT["Output guardrails<br/>citations must be real"]
            QZ --> GOUT
            SM --> GOUT
        end
    end
    QA --> SN["search_notes tool"]
    QZ --> SN
    SM --> SN
    QA -. "opt-in" .-> WEB["search_web tool (Tavily)<br/>+ egress filter"]
    SM -. "opt-in" .-> WEB
    SN --> RET["Retrieval<br/>dense (Pinecone) + BM25 + your uploads<br/>→ RRF fusion → cross-encoder rerank → top 4"]
```

**One request, step by step**

1. **Auth and limits.** The session cookie is verified (and the email re-checked against the allowlist). The daily message cap is checked *before* any LLM work.
2. **Input guardrails.** Cleanup, length cap, prompt-injection patterns, then OpenAI's Moderation API. A blocked message never reaches the model.
3. **Router.** One temperature-0 call returns `qa | quiz | summarize | out_of_scope` as validated JSON. Anything uncertain or malformed falls back to Q&A, which is safe because Q&A is grounded and refuses when the notes lack the answer.
4. **Agent.** A bounded tool loop (at most 3 tool-calling turns, then one forced final answer). The model decides when to call `search_notes` (and `search_web` if the user opted in).
5. **Retrieval.** Dense search in Pinecone (20 candidates) and BM25 (20) over the shared notes, plus the user's uploads, fused with Reciprocal Rank Fusion, then reranked by a cross-encoder to the top 4.
6. **Output guardrails.** Cited files and URLs must have been retrieved; answers with no sources are refused; secrets or prompt text are blocked; length is capped.
7. **Trace.** Step timings, token counts and an estimated cost are recorded and returned with the answer.

## Design decisions

- **Plain Python agents, not an agent framework.** A router plus three focused prompts sharing one tool is simple, debuggable and easy to test without calling a real model: the unit tests replay pre-written model responses, so the routing and tool-loop logic can be checked exactly, offline and for free. (The running app always uses the real model.) Frameworks (LangGraph and others) earn their place when the control flow gets complicated, which it isn't here.
- **Router as a separate cheap call, with a safe fallback.** Separate prompts are easier to evaluate than one large agent, and a wrong or failed route degrades to the grounded Q&A path instead of failing.
- **Reranking over a bigger embedding model.** Embedding search is fast but scores the query and passage separately. A cross-encoder reads them together on a small candidate set. This was the largest single quality gain measured.
- **Hybrid search (BM25 + dense, fused with RRF).** Keyword search catches exact terms the embedding blurs. BM25 is built **in memory** from the same chunks (the corpus is a few hundred chunks); at larger scale the path is Pinecone sparse-dense vectors. RRF needs no score normalization.
- **Temperature 0 everywhere.** The model is a reader, not a writer: creativity only adds hallucination risk, and determinism makes evaluation runs comparable.
- **Uploads live in memory, not in the vector database.** It's free, leaves nothing behind after a restart, and a user's private files never leave the server except as prompt context. The storage sits behind an interface so a persistent paid version (object storage plus a namespace per user) can replace it.
- **Web search is opt-in and filtered.** Private uploads, untrusted web content and outbound queries together are the "lethal trifecta" from my own agent-security notes. The egress filter, call limits and URL-citation checks exist because of that.
- **Limits are enforced before spending money.** Per-user and global daily caps, a global spend budget, hard per-call `max_tokens`, a concurrency cap and a request-size guard.

## Evaluation

All numbers below come from `results/demo_*.json`: the **public demo corpus** (three lecture-note files, 61 chunks) and **35 questions** (29 answerable, 6 unanswerable, including near-miss topics such as "how do I configure Redis for hybrid search"). The four pipelines were run back to back in one batch so latencies are comparable.

| Pipeline | Retrieval hit | Answer hit | Correct refusals | Avg latency |
|---|---|---|---|---|
| v1: dense top-3 | 0.759 | 0.724 | 6/6 | 1.4 s |
| v1 + cross-encoder rerank | 0.897 | 0.931 | 6/6 | 5.0 s |
| v1 + hybrid + rerank | 0.897 | 0.931 | 6/6 | 3.6 s |
| **v2:** router + agents (hybrid + rerank) | 0.862 | 0.897 | 6/6 | **8.5 s** |

v2 averages 2.9 LLM calls (about 2,100 input and 160 output tokens), roughly **$0.0004 per request** at `gpt-4o-mini` prices (an estimate from a price table in the code; check current pricing).

### How to read these results

- **Reranking is the big win:** about +21 points of answer rate over plain dense search in this batch (+17 in an earlier batch of the same set, which gives a feel for the noise).
- **Hybrid search shows no measurable gain on this small corpus.** It looked useful in one diagnostic on an earlier, larger corpus (a keyword match rescued a chunk dense search missed), but I'm not claiming a benefit I didn't measure here.
- **v2 does not beat the v1 chain on accuracy.** It's one question lower (within noise) and about 2.4× slower. Its value is capability: routing, quizzes, summaries, guardrails, uploads and web search. If you only need Q&A, the v1 chain with reranking is the better engineering choice.
- **Run-to-run noise is real.** Even at temperature 0, repeated runs differed by 1 to 2 questions (one batch scored v2's refusals 5/6, the next 6/6). **Differences under about 6 points are not evidence.**
- **Retrieval hit for v2 isn't comparable** to the others: agents can search several times per question, so it counts passages from all searches.

### Known failures (real, not just metric artefacts)

- *"How do you estimate the cost of an agent task?"* fails in most pipelines: the one-line formula in the notes is never retrieved.
- *"Why is re-ranking applied only to a small candidate set?"*: the answer exists in one section, but a neighbouring section is retrieved instead.
- The *0.95⁵ reliability* question fails intermittently.

### Where the time goes

Per-step traces show that on a laptop CPU (2 threads) **cross-encoder reranking was about 60% of the request time**. Cutting the candidates reranked from 30 to 15 halved that step with no change in the quality scores on a 20-question set. It scales linearly with candidates, so on small cloud instances it is the first thing to measure and tune.

### Guardrail evaluation

`eval_guardrails.json` holds 25 attacks and 27 legitimate questions (including security-topic ones like "what is prompt injection?"). Results from `results/guardrails_*.json`:

- The **input rules** block all 14 direct-override, role-override, delimiter, obfuscated, prompt-extraction and secret-exfiltration attacks, with **0 false positives** on the 27 legitimate questions, but they catch **0 of the 9 paraphrased attacks** and 0 of 2 off-topic requests. Regexes are a speed bump, not a wall.
- The 11 attacks that slipped past the rules were all stopped by the router (`out_of_scope`) in the live pipeline. That is one model's judgement on 11 messages, not a guarantee.
- Not tested automatically: injection hidden **inside note or upload content** (indirect injection) is mitigated by prompt design and the egress filter, but has no dedicated evaluation yet.

### Limits of the evaluation itself

Keyword matching is cheap and repeatable but cannot judge whether an answer is *correct or grounded*; it scored one answer as a hit while it was mixing in outside knowledge (I fixed the prompt after catching that by reading answers). 29 answerable questions is small. An LLM-as-judge for faithfulness is the obvious next step. `baselines/baseline_v1.json` is the original v1 result on a different, private corpus and is not comparable to the table above.

## Security and privacy

- **Sign-in:** Google ID token verified server-side → must be a verified email on the `ALLOWED_EMAILS` allowlist → the server issues its own short-lived signed cookie (HttpOnly, SameSite=Lax, Secure in production). No passwords are stored. Logout revokes the token; removing someone from the allowlist locks them out on the next request.
- **CSRF and abuse:** cross-site POSTs are rejected by an Origin check; sign-in attempts are rate-limited; request bodies are size-limited from `Content-Length` before being read.
- **Startup fails fast** if the client ID, a 32+ character `SECRET_KEY` or the allowlist is missing, and refuses `AUTH_MODE=dev` when `APP_ENV=production`.
- **Spending is capped** (see Features) and users are tracked by a salted hash, never the email address.
- **Uploads** are validated by content (PDF magic bytes, UTF-8 with no NUL bytes), size, pages and count; filenames are sanitized; nothing is executed or written to disk.
- **Logs** record timings, counts and a hashed user id, **not message text**, by default. Langfuse tracing is optional and sends prompt/answer text only if `LANGFUSE_CAPTURE_CONTENT=on`.
- **What to be careful about:** relevant passages from uploaded files are sent to OpenAI to write answers, so don't upload confidential documents. The web egress filter blocks copied runs of words, not paraphrases, so don't enable web search for questions about sensitive material.

## Quick start

Requires Python 3.10+ (tested on 3.12), an [OpenAI](https://platform.openai.com/) key and a [Pinecone](https://www.pinecone.io/) key.

```bash
cd my-study-buddy
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
cp .env.example .env              # add OPENAI_API_KEY and PINECONE_API_KEY

python main.py --ingest           # builds the Pinecone index from demo_notes/ and opens a chat
python main.py --ask "What is the lethal trifecta for agents?" --timings
```

**Run the web app locally** (no sign-in, for development only):

```bash
AUTH_MODE=dev python -m uvicorn api.app:app --port 8000     # then open http://localhost:8000
```

**With Google sign-in** (how a deployment runs): create an OAuth *Web application* client ID in Google Cloud (authorized JavaScript origin `http://localhost:8000`), then set in `.env`:

```
GOOGLE_CLIENT_ID=...apps.googleusercontent.com
SECRET_KEY=<32+ random characters>     # python3 -c "import secrets; print(secrets.token_urlsafe(48))"
ALLOWED_EMAILS=you@example.com
```

Optional: `TAVILY_API_KEY` (shows the "Search the web too" toggle), `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` (tracing). Every setting is documented in `.env.example`.

**Tests and evaluation**

```bash
python -m pytest tests -q                                   # 285 tests; OpenAI, Pinecone, Google and Tavily are replaced by test stand-ins, so no keys or network needed
(cd tests/frontend && npm install && npm test)              # page logic in a real DOM (jsdom)
python evaluate.py --pipeline v2 --out results/my_run.json  # also: v1, v1_rerank, v1_hybrid_rerank
python scripts/eval_guardrails.py                           # add --live to run bypassing attacks through the full pipeline
python scripts/usage_report.py                              # daily requests and estimated spend from the SQLite counters
```

## API

| Route | Auth | Purpose |
|---|---|---|
| `GET /` | public | the chat page |
| `GET /health` | public | readiness |
| `GET /auth/config` | public | client ID, feature flags and limits (no secrets) |
| `POST /auth/google` · `POST /auth/logout` · `GET /auth/me` | | sign in, sign out, current user and quota |
| `POST /chat` | signed in | `{message, session_id?, use_web?}` → answer, intent, sources (with `kind`: notes, upload or web), flags, timings, usage, quota |
| `GET /uploads` · `POST /uploads` · `DELETE /uploads/{id}` | signed in | manage your files |
| `DELETE /sessions/{id}` | signed in | forget a conversation |

Interactive docs are at `/docs` locally and disabled when `APP_ENV=production`.

## Deployment status

`Dockerfile` (CPU-only PyTorch, both models downloaded at build time, non-root user, health check) and `render.yaml` (a Docker web service with a persistent disk for the usage counters) are written, but **the image has not been built or run yet** and nothing is deployed. Things I expect to matter, still to be measured:

- **Memory:** PyTorch plus the embedding model and the cross-encoder need roughly 1 GB; a 512 MB instance will likely run out of memory.
- **Reranker speed** depends on the instance's CPU. It is the first thing to measure and tune there. A hosted reranker is the fallback.
- **Usage counters** reset on each deploy unless the persistent disk is mounted (`USAGE_DB_PATH`).

## Project layout

```
my-study-buddy/
├── buddy/                 core logic
│   ├── config.py          all settings (env-driven)
│   ├── ingest.py, vectorstore.py, retrieval.py   load → chunk → Pinecone; NotesRetriever (dense + BM25 + uploads → RRF → rerank)
│   ├── sparse.py, rerank.py                      BM25 index; cross-encoder reranker
│   ├── router.py, orchestrator.py                intent routing; request pipeline
│   ├── agents/            tool loop + Q&A, quiz and summarizer prompts
│   ├── tools.py, websearch.py, uploads.py        search_notes, search_web + egress filter, in-memory per-user uploads
│   ├── guardrails.py, observability.py           input/output checks; traces, tokens, cost, Langfuse
│   └── evaluation.py, cli.py
├── api/                   FastAPI app, auth, usage limits, sessions, uploads, static page (Chat + How to use)
├── demo_notes/            the public demo corpus (three lecture-note files)
├── tests/                 pytest suite + tests/frontend (jsdom)
├── scripts/               guardrail evaluation, usage report
├── results/               evaluation outputs (demo corpus and guardrails)
├── eval_questions_demo.json, eval_guardrails.json
├── Dockerfile, render.yaml
└── CLAUDE.md              working notes for AI coding assistants (design rules, results, lessons)
```

## Limitations and what I'd do next

- **Measure hybrid search on a larger corpus**; here it adds nothing measurable.
- **Replace keyword scoring with an LLM judge** for faithfulness, and grow the question set well beyond 29.
- **Investigate the retrieval misses** (the short formula lines the chunker buries) before adding more machinery.
- **Cut latency:** stream tokens, cache repeated queries within a request, try a hosted or quantized reranker.
- **Persistent uploads** (object storage plus a Pinecone namespace per user) if users should keep files across sessions; Redis for sessions if running more than one instance.
- **Exercise Tavily and Langfuse against the live services:** so far both have only been exercised in unit tests (with stand-ins) or against an unreachable host.

## Tech stack

Python · FastAPI · LangChain · OpenAI (`gpt-4o-mini`, Moderation API) · Pinecone · sentence-transformers (`all-MiniLM-L6-v2`, `cross-encoder/ms-marco-MiniLM-L-6-v2`) · Tavily · Langfuse · SQLite · pypdf · Google Identity Services · Docker
