import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

# Always load .env from the GARUDA project root regardless of current working directory.
_PROJECT_ENV = Path(__file__).resolve().parent.parent.parent / ".env"
load_dotenv(dotenv_path=_PROJECT_ENV, override=False)


def _int_env(name: str, default: int, minimum: int = 1, maximum: int = 10_000_000) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
        return max(minimum, min(maximum, value))
    except ValueError:
        return default


def _bool_env(name: str, default: bool) -> bool:
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class Settings:
    llm_provider: str
    groq_api_key: str
    groq_model: str
    gemini_api_key: str
    gemini_model: str
    openrouter_api_key: str
    openrouter_model: str
    github_token: str
    github_model: str
    custom_llm_base_url: str
    custom_llm_api_key: str
    custom_llm_model: str
    academic_contact_email: str
    openalex_api_key: str
    ncbi_api_key: str
    llm_timeout_seconds: int
    http_timeout_seconds: int
    max_search_queries: int
    max_results_per_query: int
    max_sources_to_fetch: int
    max_claims_per_source: int
    max_page_bytes: int
    max_pdf_bytes: int
    max_replan_iterations: int
    enable_secondary_web: bool
    cache_ttl_seconds: int
    max_age_days_evergreen: int
    max_age_days_current_events: int
    rate_limit_per_minute: int
    max_concurrent_research: int
    allowed_origins: tuple[str, ...]


def get_settings() -> Settings:
    """Read current environment settings fresh so .env edits or test patches take effect."""
    raw_origins = os.getenv(
        "ALLOWED_ORIGINS",
        "http://localhost:8000,http://127.0.0.1:8000",
    ).strip()
    origins = tuple(
        o.strip().rstrip("/")
        for o in raw_origins.split(",")
        if o.strip() and o.strip() != "*"
    )
    return Settings(
        llm_provider=os.getenv("LLM_PROVIDER", "auto").strip().lower() or "auto",
        groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
        groq_model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip() or "openai/gpt-oss-120b",
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite",
        openrouter_api_key=os.getenv("OPENROUTER_API_KEY", "").strip(),
        openrouter_model=os.getenv("OPENROUTER_MODEL", "nvidia/nemotron-3-ultra-550b-a55b:free").strip() or "nvidia/nemotron-3-ultra-550b-a55b:free",
        github_token=os.getenv("GITHUB_TOKEN", "").strip(),
        github_model=os.getenv("GITHUB_MODEL", "openai/gpt-4.1-mini").strip() or "openai/gpt-4.1-mini",
        custom_llm_base_url=os.getenv("CUSTOM_LLM_BASE_URL", "").strip().rstrip("/"),
        custom_llm_api_key=os.getenv("CUSTOM_LLM_API_KEY", "").strip(),
        custom_llm_model=os.getenv("CUSTOM_LLM_MODEL", "").strip(),
        academic_contact_email=os.getenv("ACADEMIC_CONTACT_EMAIL", "").strip(),
        openalex_api_key=os.getenv("OPENALEX_API_KEY", "").strip(),
        ncbi_api_key=os.getenv("NCBI_API_KEY", "").strip(),
        llm_timeout_seconds=_int_env("LLM_TIMEOUT_SECONDS", 30, 5, 120),
        http_timeout_seconds=_int_env("HTTP_TIMEOUT_SECONDS", 15, 3, 60),
        max_search_queries=_int_env("MAX_SEARCH_QUERIES", 3, 1, 6),
        max_results_per_query=_int_env("MAX_RESULTS_PER_QUERY", 5, 1, 10),
        max_sources_to_fetch=_int_env("MAX_SOURCES_TO_FETCH", 8, 1, 15),
        max_claims_per_source=_int_env("MAX_CLAIMS_PER_SOURCE", 6, 1, 20),
        max_page_bytes=_int_env("MAX_PAGE_BYTES", 2_000_000, 100_000, 10_000_000),
        max_pdf_bytes=_int_env("MAX_PDF_BYTES", 6_000_000, 500_000, 15_000_000),
        max_replan_iterations=_int_env("MAX_REPLAN_ITERATIONS", 1, 0, 2),
        enable_secondary_web=_bool_env("ENABLE_SECONDARY_WEB", True),
        cache_ttl_seconds=_int_env("CACHE_TTL_SECONDS", 600, 0, 86_400),
        max_age_days_evergreen=_int_env("MAX_AGE_DAYS_EVERGREEN", 730, 30, 3650),
        max_age_days_current_events=_int_env("MAX_AGE_DAYS_CURRENT_EVENTS", 120, 7, 730),
        rate_limit_per_minute=_int_env("RATE_LIMIT_PER_MINUTE", 15, 1, 120),
        max_concurrent_research=_int_env("MAX_CONCURRENT_RESEARCH", 3, 1, 10),
        allowed_origins=origins,
    )
