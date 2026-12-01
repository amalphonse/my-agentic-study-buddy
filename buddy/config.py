"""Configuration: one place for every tunable setting."""

from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass

from dotenv import load_dotenv

# key -> (model name, vector dimension)
EMBEDDING_OPTIONS: dict[str, tuple[str, int]] = {
    "hf": ("sentence-transformers/all-MiniLM-L6-v2", 384),
    "openai": ("text-embedding-3-small", 1536),
}


@dataclass
class Settings:
    notes_dir: str = "./demo_notes"
    index_name: str = "my-study-buddy-notes"
    embeddings: str = "hf"
    llm_model: str = "gpt-4o-mini"
    cloud: str = "aws"
    region: str = "us-east-1"
    k: int = 3
    chunk_size: int = 1000
    chunk_overlap: int = 200
    # --- v2: retrieval ---
    retrieval: str = "hybrid"  # dense | hybrid (dense + BM25 fused with RRF)
    rrf_k: int = 60  # RRF constant; 60 is the common default
    fused_k: int = 15  # max fused candidates passed on to the reranker (15 vs 30: same quality, 2.3x faster rerank)
    # --- v2: reranking ---
    reranker: str = "local"  # none | local
    candidates_k: int = 20  # fetched from Pinecone before reranking
    rerank_top_n: int = 4  # kept after reranking
    min_rerank_score: float | None = None  # below this, treat as "not in notes"; calibrate on the eval set
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    # --- v2: router + agents ---
    router_model: str = "gpt-4o-mini"
    max_agent_steps: int = 3  # max LLM turns (tool rounds) per agent run
    quiz_max_questions: int = 10
    history_turns: int = 6  # recent (question, answer) pairs given to agents
    # --- v2: guardrails ---
    moderation: bool = True  # OpenAI Moderation API on user input (fails open on errors)
    max_input_chars: int = 1000
    max_output_chars: int = 4000
    # --- v2: observability ---
    log_level: str = "WARNING"
    log_json: bool = False  # JSON lines for servers; plain text for the CLI
    langfuse_capture_content: bool = False  # send prompt/answer text to Langfuse (off = structure/timing only)
    # --- v2: API ---
    auth_mode: str = "google"  # google (not built yet: every protected route returns 401) | dev (no auth, local only)
    max_concurrent_requests: int = 4  # /chat requests running at once; the rest wait, then get 503
    queue_timeout_seconds: float = 5.0
    session_ttl_seconds: int = 3600
    max_sessions: int = 500
    max_session_turns: int = 20  # (question, answer) pairs kept per session
    llm_timeout_seconds: float = 45.0
    # --- v2: auth (Google sign-in + email allowlist) ---
    google_client_id: str = ""
    secret_key: str = ""  # signs the session cookie; 32+ random characters
    allowed_emails: frozenset = frozenset()  # lowercase emails allowed to sign in
    session_hours: int = 8
    app_url: str = ""  # public origin, e.g. https://my-app.onrender.com (extra allowed Origin for state-changing requests)
    trust_proxy: bool = False  # read the client IP from X-Forwarded-For (only behind a proxy you control)
    auth_attempts_per_minute: int = 10
    # --- v2: usage limits (protect the OpenAI bill) ---
    daily_user_cap: int = 30  # messages per user per UTC day
    daily_global_cap: int = 300  # messages across all users per UTC day
    daily_global_budget_usd: float = 1.0  # estimated spend across all users per UTC day
    usage_db_path: str = "./usage.db"  # SQLite file; use a persistent disk in production
    router_max_tokens: int = 200  # hard output cap per router call
    agent_max_tokens: int = 1200  # hard output cap per agent LLM call
    # --- v2: user uploads (in memory, private to each user) ---
    upload_max_mb: int = 5
    upload_max_pages: int = 100
    upload_max_files: int = 5  # per user
    upload_max_chunks: int = 400  # per user, bounds memory and embedding time
    upload_ttl_minutes: int = 120  # a user's files are dropped after this long without activity
    upload_max_users: int = 100  # users with files in memory at once; the least recently active are evicted
    uploads_per_hour: int = 10  # upload attempts per user per hour
    # --- v2: web search (Tavily, opt-in per request) ---
    tavily_api_key: str = ""
    web_max_results: int = 3
    web_calls_per_request: int = 2
    daily_web_cap: int = 10  # web searches per user per UTC day
    daily_global_web_cap: int = 100  # web searches across all users per UTC day

    @classmethod
    def from_env(cls) -> "Settings":
        """Build settings from .env / environment variables, falling back to defaults."""
        load_dotenv()
        d = cls()
        return cls(
            notes_dir=os.getenv("NOTES_DIR", d.notes_dir),
            index_name=os.getenv("PINECONE_INDEX", d.index_name),
            embeddings=os.getenv("EMBEDDINGS", d.embeddings),
            llm_model=os.getenv("LLM_MODEL", d.llm_model),
            cloud=os.getenv("PINECONE_CLOUD", d.cloud),
            region=os.getenv("PINECONE_REGION", d.region),
            k=int(os.getenv("RETRIEVAL_K", d.k)),
            chunk_size=int(os.getenv("CHUNK_SIZE", d.chunk_size)),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", d.chunk_overlap)),
            retrieval=os.getenv("RETRIEVAL", d.retrieval),
            rrf_k=int(os.getenv("RRF_K", d.rrf_k)),
            fused_k=int(os.getenv("FUSED_K", d.fused_k)),
            reranker=os.getenv("RERANKER", d.reranker),
            candidates_k=int(os.getenv("CANDIDATES_K", d.candidates_k)),
            rerank_top_n=int(os.getenv("RERANK_TOP_N", d.rerank_top_n)),
            min_rerank_score=(
                float(os.environ["MIN_RERANK_SCORE"]) if os.getenv("MIN_RERANK_SCORE") else d.min_rerank_score
            ),
            reranker_model=os.getenv("RERANKER_MODEL", d.reranker_model),
            router_model=os.getenv("ROUTER_MODEL", d.router_model),
            max_agent_steps=int(os.getenv("MAX_AGENT_STEPS", d.max_agent_steps)),
            quiz_max_questions=int(os.getenv("QUIZ_MAX_QUESTIONS", d.quiz_max_questions)),
            history_turns=int(os.getenv("HISTORY_TURNS", d.history_turns)),
            moderation=os.getenv("MODERATION", "on").strip().lower() not in ("off", "0", "false", "no"),
            max_input_chars=int(os.getenv("MAX_INPUT_CHARS", d.max_input_chars)),
            max_output_chars=int(os.getenv("MAX_OUTPUT_CHARS", d.max_output_chars)),
            log_level=os.getenv("LOG_LEVEL", d.log_level),
            log_json=os.getenv("LOG_JSON", "off").strip().lower() in ("on", "1", "true", "yes"),
            auth_mode=os.getenv("AUTH_MODE", d.auth_mode).strip().lower(),
            google_client_id=os.getenv("GOOGLE_CLIENT_ID", d.google_client_id).strip(),
            secret_key=os.getenv("SECRET_KEY", d.secret_key).strip(),
            allowed_emails=frozenset(e.lower() for e in re.split(r"[,\s]+", os.getenv("ALLOWED_EMAILS", "")) if e),
            session_hours=int(os.getenv("SESSION_HOURS", d.session_hours)),
            app_url=os.getenv("APP_URL", d.app_url).strip().rstrip("/"),
            trust_proxy=os.getenv("TRUST_PROXY", "off").strip().lower() in ("on", "1", "true", "yes"),
            auth_attempts_per_minute=int(os.getenv("AUTH_ATTEMPTS_PER_MINUTE", d.auth_attempts_per_minute)),
            daily_user_cap=int(os.getenv("DAILY_USER_CAP", d.daily_user_cap)),
            daily_global_cap=int(os.getenv("DAILY_GLOBAL_CAP", d.daily_global_cap)),
            daily_global_budget_usd=float(os.getenv("DAILY_GLOBAL_BUDGET_USD", d.daily_global_budget_usd)),
            usage_db_path=os.getenv("USAGE_DB_PATH", d.usage_db_path),
            router_max_tokens=int(os.getenv("ROUTER_MAX_TOKENS", d.router_max_tokens)),
            agent_max_tokens=int(os.getenv("AGENT_MAX_TOKENS", d.agent_max_tokens)),
            upload_max_mb=int(os.getenv("UPLOAD_MAX_MB", d.upload_max_mb)),
            upload_max_pages=int(os.getenv("UPLOAD_MAX_PAGES", d.upload_max_pages)),
            upload_max_files=int(os.getenv("UPLOAD_MAX_FILES", d.upload_max_files)),
            upload_max_chunks=int(os.getenv("UPLOAD_MAX_CHUNKS", d.upload_max_chunks)),
            upload_ttl_minutes=int(os.getenv("UPLOAD_TTL_MINUTES", d.upload_ttl_minutes)),
            upload_max_users=int(os.getenv("UPLOAD_MAX_USERS", d.upload_max_users)),
            uploads_per_hour=int(os.getenv("UPLOADS_PER_HOUR", d.uploads_per_hour)),
            tavily_api_key=os.getenv("TAVILY_API_KEY", d.tavily_api_key).strip(),
            web_max_results=int(os.getenv("WEB_MAX_RESULTS", d.web_max_results)),
            web_calls_per_request=int(os.getenv("WEB_CALLS_PER_REQUEST", d.web_calls_per_request)),
            daily_web_cap=int(os.getenv("DAILY_WEB_CAP", d.daily_web_cap)),
            daily_global_web_cap=int(os.getenv("DAILY_GLOBAL_WEB_CAP", d.daily_global_web_cap)),
            max_concurrent_requests=int(os.getenv("MAX_CONCURRENT_REQUESTS", d.max_concurrent_requests)),
            queue_timeout_seconds=float(os.getenv("QUEUE_TIMEOUT_SECONDS", d.queue_timeout_seconds)),
            session_ttl_seconds=int(os.getenv("SESSION_TTL_SECONDS", d.session_ttl_seconds)),
            max_sessions=int(os.getenv("MAX_SESSIONS", d.max_sessions)),
            max_session_turns=int(os.getenv("MAX_SESSION_TURNS", d.max_session_turns)),
            llm_timeout_seconds=float(os.getenv("LLM_TIMEOUT_SECONDS", d.llm_timeout_seconds)),
            langfuse_capture_content=os.getenv("LANGFUSE_CAPTURE_CONTENT", "off").strip().lower() in ("on", "1", "true", "yes"),
        )

    @property
    def embedding_model(self) -> str:
        return EMBEDDING_OPTIONS[self.embeddings][0]

    @property
    def embedding_dim(self) -> int:
        return EMBEDDING_OPTIONS[self.embeddings][1]


def require_key(name: str) -> str:
    """Return an environment variable or exit with a helpful message."""
    value = os.getenv(name)
    if not value:
        sys.exit(f"[error] {name} is not set. Add it to your .env file or environment.")
    return value
