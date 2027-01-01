"""
Common schema, normalization helpers, and HTTP retry utilities shared across
all GARUDA academic source connectors.
"""

from __future__ import annotations

import html
import random
import re
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

import httpx

from backend.services.config import get_settings


def clean_whitespace(text: Optional[str]) -> str:
    if not text:
        return ""
    return re.sub(r"\s+", " ", html.unescape(str(text))).strip()


def strip_xml_tags(text: Optional[str]) -> str:
    if not text:
        return ""
    no_tags = re.sub(r"<[^>]+>", " ", str(text))
    return clean_whitespace(no_tags)


def normalize_doi(raw: Optional[str]) -> Optional[str]:
    if not raw:
        return None
    doi = str(raw).strip()
    doi = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", doi, flags=re.IGNORECASE)
    doi = re.sub(r"^doi:\s*", "", doi, flags=re.IGNORECASE)
    doi = doi.strip().rstrip(".,;)")
    if not doi or not re.match(r"^10\.\d{4,9}/\S+$", doi):
        return None
    return doi.lower()


def normalize_pmid(raw: Optional[str]) -> Optional[str]:
    if not raw:
        return None
    digits = re.sub(r"\D+", "", str(raw))
    return digits or None


def normalize_arxiv_id(raw: Optional[str], strip_version: bool = False) -> Optional[str]:
    if not raw:
        return None
    aid = str(raw).strip()
    aid = re.sub(r"^https?://arxiv\.org/(?:abs|pdf)/", "", aid, flags=re.IGNORECASE)
    aid = re.sub(r"^arxiv:\s*", "", aid, flags=re.IGNORECASE)
    aid = re.sub(r"\.pdf$", "", aid, flags=re.IGNORECASE)
    aid = aid.strip()
    if strip_version:
        aid = re.sub(r"v\d+$", "", aid, flags=re.IGNORECASE)
    return aid or None


def parse_year(date_str: Optional[str]) -> Optional[int]:
    if not date_str:
        return None
    m = re.search(r"\b(19\d{2}|20\d{2})\b", str(date_str))
    if not m:
        return None
    try:
        year = int(m.group(1))
        if 1900 <= year <= 2100:
            return year
    except ValueError:
        pass
    return None


def safe_iso_date(year: Any = None, month: Any = None, day: Any = None) -> Optional[str]:
    try:
        y = int(year)
        if not (1900 <= y <= 2100):
            return None
    except (TypeError, ValueError):
        return None
    try:
        m = int(month) if month is not None else 0
        d = int(day) if day is not None else 0
        if 1 <= m <= 12 and 1 <= d <= 31:
            return f"{y:04d}-{m:02d}-{d:02d}"
        if 1 <= m <= 12:
            return f"{y:04d}-{m:02d}"
    except (TypeError, ValueError):
        pass
    return f"{y:04d}"


def build_user_agent(extra: str = "") -> str:
    settings = get_settings()
    email = settings.academic_contact_email
    base = "GARUDA-ResearchEngine/2.1"
    if email:
        base += f" (mailto:{email})"
    else:
        base += " (academic-research-demo)"
    if extra:
        base += f" {extra}"
    return base


class RateLimiter:
    """Thread-safe minimum-interval limiter for polite API usage."""

    def __init__(self, min_interval_seconds: float):
        self._min_interval = max(0.0, min_interval_seconds)
        self._last_call = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        if self._min_interval <= 0:
            return
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_call
            if elapsed < self._min_interval:
                time.sleep(self._min_interval - elapsed)
            self._last_call = time.monotonic()


def http_get_with_retry(
    url: str,
    params: Optional[dict[str, Any]] = None,
    headers: Optional[dict[str, str]] = None,
    timeout: Optional[float] = None,
    max_retries: int = 2,
    rate_limiter: Optional[RateLimiter] = None,
    redact_secrets: Optional[list[str]] = None,
) -> httpx.Response:
    """
    Execute an HTTP GET with timeouts, polite rate limiting, and exponential backoff
    on HTTP 429, 5xx, and transient network/timeout errors.
    """
    settings = get_settings()
    req_timeout = timeout if timeout is not None else float(settings.http_timeout_seconds)
    req_headers = {"User-Agent": build_user_agent()}
    if headers:
        req_headers.update(headers)

    def _redact(msg: str) -> str:
        out = msg
        for sec in (redact_secrets or []):
            if sec and len(sec) >= 6:
                out = out.replace(sec, "***")
        return out

    last_error: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        try:
            if rate_limiter is not None:
                rate_limiter.wait()
            with httpx.Client(timeout=req_timeout, follow_redirects=True, headers=req_headers) as client:
                response = client.get(url, params=params)

            if response.status_code == 429 or response.status_code in (500, 502, 503, 504):
                retry_after = response.headers.get("Retry-After", "").strip()
                if retry_after and re.fullmatch(r"\d+(?:\.\d+)?", retry_after):
                    delay = min(8.0, float(retry_after))
                else:
                    delay = min(6.0, (0.8 * (2 ** attempt)) + random.uniform(0.05, 0.35))
                if attempt < max_retries:
                    time.sleep(delay)
                    continue
                raise RuntimeError(f"HTTP {response.status_code} after {max_retries + 1} attempt(s)")

            response.raise_for_status()
            return response

        except (httpx.TimeoutException, httpx.ConnectError, httpx.ReadError) as exc:
            last_error = exc
            if attempt < max_retries:
                time.sleep(min(5.0, (0.7 * (2 ** attempt)) + random.uniform(0.05, 0.3)))
                continue
            raise RuntimeError(f"Request failed ({type(exc).__name__}): {_redact(str(exc))[:180]}") from exc
        except httpx.HTTPStatusError as exc:
            raise RuntimeError(f"HTTP {exc.response.status_code}: {_redact(exc.response.text[:160])}") from exc
        except RuntimeError:
            raise
        except Exception as exc:
            last_error = exc
            raise RuntimeError(f"Unexpected error ({type(exc).__name__}): {_redact(str(exc))[:180]}") from exc

    raise RuntimeError(f"Request exhausted retries: {_redact(str(last_error))[:180]}")


@dataclass
class AcademicSource:
    """
    Normalized, provider-agnostic scholarly/research record.
    Only fields actually returned by the upstream source are populated.
    """
    source_id: str
    provider: str
    title: str
    authors: list[str] = field(default_factory=list)
    abstract: Optional[str] = None
    doi: Optional[str] = None
    pmid: Optional[str] = None
    pmcid: Optional[str] = None
    arxiv_id: Optional[str] = None
    openalex_id: Optional[str] = None
    publication_date: Optional[str] = None
    publication_year: Optional[int] = None
    journal: Optional[str] = None
    publisher: Optional[str] = None
    landing_page_url: Optional[str] = None
    full_text_url: Optional[str] = None
    open_access_status: str = "unknown"
    license_information: Optional[str] = None
    source_type: str = "academic_repository"
    source_category: str = "D"  # A..F taxonomy
    peer_review_status: str = "unknown"  # verified_peer_reviewed | preprint_not_peer_reviewed | unknown
    retraction_status: str = "unknown"   # retracted | corrected | none_reported | unknown
    citation_count: Optional[int] = None
    institutions: list[str] = field(default_factory=list)
    raw_metadata_reference: dict[str, Any] = field(default_factory=dict)
    providers: list[str] = field(default_factory=list)
    provider_ids: dict[str, str] = field(default_factory=dict)
    matched_query: str = ""
    discovery_role: str = "primary"  # primary | counter_evidence | replan | secondary_web
    content_access: str = "metadata_only"  # metadata_only | abstract_only | full_text_xml | full_text_pdf | full_text_html

    def __post_init__(self) -> None:
        if not self.providers:
            self.providers = [self.provider]
        if self.doi:
            self.doi = normalize_doi(self.doi)
        if self.pmid:
            self.pmid = normalize_pmid(self.pmid)
        if self.arxiv_id:
            self.arxiv_id = normalize_arxiv_id(self.arxiv_id)
        if self.publication_year is None and self.publication_date:
            self.publication_year = parse_year(self.publication_date)
        if self.content_access == "metadata_only" and self.abstract:
            self.content_access = "abstract_only"

    def best_url(self) -> str:
        if self.landing_page_url:
            return self.landing_page_url
        if self.doi:
            return f"https://doi.org/{self.doi}"
        if self.pmid:
            return f"https://pubmed.ncbi.nlm.nih.gov/{self.pmid}/"
        if self.arxiv_id:
            return f"https://arxiv.org/abs/{self.arxiv_id}"
        if self.full_text_url:
            return self.full_text_url
        return ""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["url"] = self.best_url()
        return d


@dataclass
class SourceSearchResult:
    provider: str
    query: str
    ok: bool
    sources: list[AcademicSource] = field(default_factory=list)
    error: Optional[str] = None
    cached: bool = False
    elapsed_ms: int = 0
    total_available: Optional[int] = None

    def to_log_dict(self) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "provider": self.provider,
            "query": self.query,
            "status": "ok" if self.ok else "failed",
            "results_returned": len(self.sources),
            "cached": self.cached,
            "elapsed_ms": self.elapsed_ms,
        }
        if self.total_available is not None:
            entry["total_available"] = self.total_available
        if self.error:
            entry["error"] = self.error
        return entry


class BaseSourceConnector(ABC):
    """Abstract base interface implemented by every academic API connector."""

    provider_name: str = ""
    display_name: str = ""
    base_url: str = ""

    @abstractmethod
    def search(self, query: str, max_results: int = 8) -> SourceSearchResult:
        """Execute a live search against the provider's official API."""
        raise NotImplementedError
