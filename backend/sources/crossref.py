"""
Crossref official REST API connector (https://api.crossref.org/works).
Primary source for DOI metadata, journal/publisher records, deposited abstracts,
and retraction/correction update-to notices.
"""

from __future__ import annotations

import time
from typing import Any, Optional

from backend.services.cache_service import search_cache
from backend.services.config import get_settings
from backend.sources.base import (
    AcademicSource,
    BaseSourceConnector,
    RateLimiter,
    SourceSearchResult,
    clean_whitespace,
    http_get_with_retry,
    normalize_doi,
    safe_iso_date,
    strip_xml_tags,
)

CROSSREF_WORKS_URL = "https://api.crossref.org/works"
_limiter = RateLimiter(0.15)


def _extract_crossref_date(item: dict[str, Any]) -> tuple[Optional[str], Optional[int]]:
    for key in ("published-print", "published-online", "published", "issued", "created"):
        node = item.get(key)
        if not isinstance(node, dict):
            continue
        parts_list = node.get("date-parts")
        if isinstance(parts_list, list) and parts_list and isinstance(parts_list[0], list) and parts_list[0]:
            parts = parts_list[0]
            year = parts[0] if len(parts) >= 1 else None
            month = parts[1] if len(parts) >= 2 else None
            day = parts[2] if len(parts) >= 3 else None
            iso = safe_iso_date(year, month, day)
            if iso:
                try:
                    return iso, int(year)
                except (TypeError, ValueError):
                    return iso, None
    return None, None


def _detect_update_status(item: dict[str, Any]) -> str:
    updates = item.get("update-to") or []
    relation = item.get("relation") or {}
    if isinstance(updates, list):
        for upd in updates:
            if not isinstance(upd, dict):
                continue
            utype = str(upd.get("type") or "").lower()
            label = str(upd.get("label") or "").lower()
            if "retract" in utype or "retract" in label:
                return "retracted"
            if "correct" in utype or "errat" in utype or "corrigend" in label:
                return "corrected"
    if isinstance(relation, dict):
        if relation.get("is-retracted-by"):
            return "retracted"
        if relation.get("is-corrected-by"):
            return "corrected"
    return "none_reported"


def _map_crossref_item(item: dict[str, Any], query: str) -> Optional[AcademicSource]:
    titles = item.get("title") or []
    raw_title = titles[0] if isinstance(titles, list) and titles else (titles if isinstance(titles, str) else "")
    title = clean_whitespace(raw_title)
    if not title:
        return None

    doi = normalize_doi(item.get("DOI"))
    authors: list[str] = []
    for auth in (item.get("author") or [])[:25]:
        if not isinstance(auth, dict):
            continue
        given = clean_whitespace(auth.get("given"))
        family = clean_whitespace(auth.get("family"))
        org_name = clean_whitespace(auth.get("name"))
        full = f"{given} {family}".strip() or org_name
        if full:
            authors.append(full)

    raw_abstract = item.get("abstract")
    abstract = strip_xml_tags(raw_abstract) if raw_abstract else None
    if abstract and len(abstract) < 10:
        abstract = None

    pub_date, pub_year = _extract_crossref_date(item)
    container = item.get("container-title") or []
    journal = clean_whitespace(container[0]) if isinstance(container, list) and container else None
    publisher = clean_whitespace(item.get("publisher")) or None

    landing_url = f"https://doi.org/{doi}" if doi else (str(item.get("URL") or "").strip() or None)

    license_list = item.get("license") or []
    license_url = None
    if isinstance(license_list, list) and license_list and isinstance(license_list[0], dict):
        license_url = str(license_list[0].get("URL") or "").strip() or None

    # Only report PDF/XML links when explicitly declared in Crossref `link` metadata
    full_text_url = None
    for link in (item.get("link") or []):
        if isinstance(link, dict):
            intended = str(link.get("intended-application") or "").lower()
            ctype = str(link.get("content-type") or "").lower()
            href = str(link.get("URL") or "").strip()
            if href and (intended == "text-mining" or "pdf" in ctype or "xml" in ctype):
                # Do NOT label paywalled publisher links as open access
                if license_url and ("creativecommons.org" in license_url.lower() or "open" in license_url.lower()):
                    full_text_url = href
                    break

    oa_status = "open_access" if (license_url and "creativecommons.org" in license_url.lower()) else "unknown"

    cr_type = str(item.get("type") or "").lower()
    if cr_type == "posted-content":
        source_type = "preprint"
        source_category = "B"
        peer_review_status = "preprint_not_peer_reviewed"
    elif cr_type in ("journal-article", "proceedings-article"):
        source_type = "peer_reviewed"
        source_category = "A"
        peer_review_status = "unknown"  # Crossref deposit alone doesn't guarantee peer review verification
    elif cr_type == "report":
        source_type = "official_report"
        source_category = "C"
        peer_review_status = "unknown"
    else:
        source_type = "academic_repository"
        source_category = "D"
        peer_review_status = "unknown"

    retraction_status = _detect_update_status(item)
    cited = item.get("is-referenced-by-count")
    citation_count = int(cited) if isinstance(cited, int) else None

    short_id = doi or title[:24]
    return AcademicSource(
        source_id=f"crossref:{short_id}",
        provider="crossref",
        title=title,
        authors=authors,
        abstract=abstract,
        doi=doi,
        publication_date=pub_date,
        publication_year=pub_year,
        journal=journal,
        publisher=publisher,
        landing_page_url=landing_url,
        full_text_url=full_text_url,
        open_access_status=oa_status,
        license_information=license_url,
        source_type=source_type,
        source_category=source_category,
        peer_review_status=peer_review_status,
        retraction_status=retraction_status,
        citation_count=citation_count,
        raw_metadata_reference={
            "provider": "crossref",
            "doi": doi,
            "type": cr_type or None,
            "api_endpoint": CROSSREF_WORKS_URL,
        },
        providers=["crossref"],
        provider_ids={"crossref": doi or short_id},
        matched_query=query,
    )


class CrossrefConnector(BaseSourceConnector):
    provider_name = "crossref"
    display_name = "Crossref"
    base_url = CROSSREF_WORKS_URL

    def search(self, query: str, max_results: int = 8) -> SourceSearchResult:
        clean_q = clean_whitespace(query)
        if not clean_q:
            return SourceSearchResult(provider=self.provider_name, query="", ok=False, error="Empty query")

        limit = max(1, min(20, int(max_results)))
        settings = get_settings()
        cache_key = f"crossref::{clean_q.lower()}::{limit}"
        cached = search_cache.get(cache_key)
        if cached is not None:
            return SourceSearchResult(
                provider=self.provider_name,
                query=clean_q,
                ok=True,
                sources=cached["sources"],
                total_available=cached.get("total_available"),
                cached=True,
                elapsed_ms=0,
            )

        params: dict[str, Any] = {
            "query": clean_q,
            "rows": limit,
            "filter": "type:journal-article,type:proceedings-article,type:posted-content,type:report",
        }
        if settings.academic_contact_email:
            params["mailto"] = settings.academic_contact_email

        t0 = time.monotonic()
        try:
            resp = http_get_with_retry(
                CROSSREF_WORKS_URL,
                params=params,
                timeout=float(settings.http_timeout_seconds),
                rate_limiter=_limiter,
            )
            data = resp.json()
            msg = data.get("message") or {}
            items = msg.get("items") or []
            total_avail = msg.get("total-results")

            sources: list[AcademicSource] = []
            for item in items:
                if not isinstance(item, dict):
                    continue
                mapped = _map_crossref_item(item, clean_q)
                if mapped:
                    sources.append(mapped)

            elapsed_ms = int((time.monotonic() - t0) * 1000)
            search_cache.set(cache_key, {"sources": sources, "total_available": total_avail}, ttl_seconds=settings.cache_ttl_seconds)
            return SourceSearchResult(
                provider=self.provider_name,
                query=clean_q,
                ok=True,
                sources=sources,
                total_available=total_avail if isinstance(total_avail, int) else None,
                elapsed_ms=elapsed_ms,
            )
        except Exception as exc:
            return SourceSearchResult(
                provider=self.provider_name,
                query=clean_q,
                ok=False,
                error=str(exc)[:220],
                elapsed_ms=int((time.monotonic() - t0) * 1000),
            )

    def lookup_doi(self, doi: str) -> Optional[AcademicSource]:
        """Resolve an exact DOI record via Crossref."""
        norm = normalize_doi(doi)
        if not norm:
            return None
        settings = get_settings()
        params = {"mailto": settings.academic_contact_email} if settings.academic_contact_email else None
        try:
            resp = http_get_with_retry(
                f"{CROSSREF_WORKS_URL}/{norm}",
                params=params,
                timeout=float(settings.http_timeout_seconds),
                rate_limiter=_limiter,
            )
            item = (resp.json() or {}).get("message")
            if isinstance(item, dict):
                return _map_crossref_item(item, f"doi:{norm}")
        except Exception:
            return None
        return None
