import time
from typing import Any

from ddgs import DDGS

from backend.services.cache_service import search_cache
from backend.services.config import get_settings
from backend.services.url_utils import canonicalize_url, get_root_domain, normalize_url

# Excluded from academic/evidence-based secondary web discovery
EXCLUDED_EVIDENCE_DOMAINS = {
    "wikipedia.org", "reddit.com", "quora.com", "medium.com", "pinterest.com",
    "answers.yahoo.com", "tumblr.com", "blogspot.com", "facebook.com",
    "x.com", "twitter.com", "tiktok.com", "instagram.com", "youtube.com",
    "stackexchange.com", "stackoverflow.com", "brainly.in", "brainly.com",
    "coursehero.com", "chegg.com", "scribd.com",
}

OFFICIAL_INSTITUTION_SUFFIXES = (
    ".gov", ".gov.in", ".gov.uk", ".gov.au", ".go.jp", ".nic.in", ".gc.ca",
    ".europa.eu", ".edu", ".ac.in", ".edu.in", ".ac.uk", ".edu.au", ".res.in", ".int",
)


def is_excluded_evidence_domain(domain: str) -> bool:
    d = (domain or "").lower().strip()
    if not d:
        return False
    return d in EXCLUDED_EVIDENCE_DOMAINS or any(d.endswith("." + item) for item in EXCLUDED_EVIDENCE_DOMAINS)


def is_official_institutional_domain(domain: str) -> bool:
    d = (domain or "").lower().strip()
    return any(d.endswith(sfx) for sfx in OFFICIAL_INSTITUTION_SUFFIXES) or d in {
        "who.int", "un.org", "unesco.org", "worldbank.org", "oecd.org", "imf.org",
        "ipcc.ch", "nist.gov", "nih.gov", "cdc.gov", "nasa.gov",
    }


def search_web(query: str, max_results: int = 5) -> dict[str, Any]:
    """
    Search DuckDuckGo with retry, canonical deduplication, and TTL caching.
    Preserves compatibility with the existing /search endpoint.
    """
    if not query or not query.strip():
        raise ValueError("Search query cannot be empty")

    query = query.strip()
    max_results = max(1, min(12, int(max_results)))
    settings = get_settings()

    cache_key = f"ddgs::{query.lower()}::{max_results}"
    cached = search_cache.get(cache_key)
    if cached is not None:
        return {**cached, "cached": True}

    last_error: Exception | None = None

    for attempt in range(3):
        try:
            with DDGS() as ddgs:
                results = list(ddgs.text(query, max_results=max_results) or [])

            formatted_results = []
            visited_canonical = set()

            for item in results:
                raw_url = item.get("href") or item.get("url")
                url = normalize_url(raw_url)
                if not url:
                    continue

                canon = canonicalize_url(url)
                if canon in visited_canonical:
                    continue
                visited_canonical.add(canon)

                formatted_results.append({
                    "title": (item.get("title") or "Untitled").strip(),
                    "url": url,
                    "canonical_url": canon,
                    "domain": get_root_domain(url),
                    "snippet": (item.get("body") or "").strip(),
                    "matched_query": query,
                })

            if formatted_results:
                payload = {
                    "query": query,
                    "total_results": len(formatted_results),
                    "results": formatted_results,
                    "cached": False,
                }
                search_cache.set(cache_key, payload, ttl_seconds=settings.cache_ttl_seconds)
                return payload

        except Exception as error:
            last_error = error
            print(f"Search attempt {attempt + 1} failed for '{query}': {error}")

        if attempt < 2:
            time.sleep(1.5 * (attempt + 1))

    detail = f": {last_error}" if last_error else ""
    raise RuntimeError(f"Search unavailable after 3 attempts for query '{query}'{detail}")


def multi_search(
    queries: list[str],
    max_results_per_query: int = 5,
    max_total: int = 10,
) -> dict[str, Any]:
    """
    Execute multiple research queries with partial-failure tolerance,
    canonical URL deduplication, and domain-diversity ordering.
    """
    clean_queries = []
    seen_q = set()
    for q in queries or []:
        if not q or not q.strip():
            continue
        k = q.strip().lower()
        if k not in seen_q:
            seen_q.add(k)
            clean_queries.append(q.strip())

    if not clean_queries:
        raise ValueError("At least one search query is required")

    all_candidates: list[dict[str, Any]] = []
    seen_canonical: set[str] = set()
    query_logs: list[dict[str, Any]] = []

    for q in clean_queries:
        try:
            res = search_web(q, max_results=max_results_per_query)
            added = 0
            for item in res.get("results", []):
                canon = item.get("canonical_url") or canonicalize_url(item["url"])
                if canon in seen_canonical:
                    continue
                seen_canonical.add(canon)
                all_candidates.append(item)
                added += 1
            query_logs.append({
                "query": q,
                "status": "ok",
                "results_returned": res.get("total_results", 0),
                "new_unique_results": added,
                "cached": res.get("cached", False),
            })
        except Exception as error:
            query_logs.append({
                "query": q,
                "status": "failed",
                "error": str(error),
                "results_returned": 0,
                "new_unique_results": 0,
            })

    if not all_candidates:
        raise RuntimeError("All search queries failed or returned no results")

    # Domain diversity pass: pick first result per domain before taking second result from same domain.
    primary_pick = []
    overflow = []
    seen_domains: dict[str, int] = {}

    for item in all_candidates:
        domain = item.get("domain") or get_root_domain(item.get("url", ""))
        count = seen_domains.get(domain, 0)
        if count == 0:
            primary_pick.append(item)
        else:
            overflow.append(item)
        seen_domains[domain] = count + 1

    ordered = (primary_pick + overflow)[:max_total]

    return {
        "queries_executed": clean_queries,
        "query_logs": query_logs,
        "total_results": len(ordered),
        "unique_domains_found": len({get_root_domain(i["url"]) for i in ordered}),
        "results": ordered,
    }


def search_institutional_web(
    queries: list[str],
    max_results_per_query: int = 4,
    max_total: int = 4,
) -> dict[str, Any]:
    """
    Secondary discovery mechanism using DuckDuckGo ONLY for relevant official
    government, university, or international institutional reports.
    Excludes Wikipedia, Reddit, Quora, blogs, and user-generated forums.
    """
    if not queries:
        return {"queries_executed": [], "query_logs": [], "results": [], "excluded_ugc_count": 0}

    try:
        raw = multi_search(
            queries=queries[:2],
            max_results_per_query=max_results_per_query,
            max_total=max_results_per_query * 2,
        )
    except Exception as exc:
        return {
            "queries_executed": queries[:2],
            "query_logs": [{"provider": "duckduckgo_secondary", "status": "failed", "error": str(exc)[:200]}],
            "results": [],
            "excluded_ugc_count": 0,
        }

    kept: list[dict[str, Any]] = []
    excluded = 0
    for item in raw.get("results", []):
        domain = item.get("domain") or get_root_domain(item.get("url", ""))
        if is_excluded_evidence_domain(domain):
            excluded += 1
            continue
        item["provider"] = "duckduckgo"
        item["is_institutional"] = is_official_institutional_domain(domain)
        kept.append(item)

    # Prefer official institutional domains over general web pages
    kept.sort(key=lambda i: (not i.get("is_institutional", False),))
    return {
        "queries_executed": raw.get("queries_executed", []),
        "query_logs": raw.get("query_logs", []),
        "results": kept[:max_total],
        "excluded_ugc_count": excluded,
    }
