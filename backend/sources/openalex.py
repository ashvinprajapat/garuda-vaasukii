"""
OpenAlex official REST API connector (https://api.openalex.org/works).
Reconstructs abstracts from inverted index, captures DOIs, authors, institutions,
open-access metadata, citations, and retraction flags without inventing fields.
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
    normalize_pmid,
    parse_year,
)

OPENALEX_WORKS_URL = "https://api.openalex.org/works"
_limiter = RateLimiter(0.15)


def reconstruct_abstract(inverted_index: Optional[dict[str, list[int]]]) -> Optional[str]:
    """Reconstruct readable abstract text from OpenAlex's abstract_inverted_index."""
    if not isinstance(inverted_index, dict) or not inverted_index:
        return None
    positions: dict[int, str] = {}
    for word, idxs in inverted_index.items():
        if not isinstance(idxs, list):
            continue
        for pos in idxs:
            if isinstance(pos, int) and 0 <= pos < 5000:
                positions[pos] = str(word)
    if not positions:
        return None
    ordered = [positions[k] for k in sorted(positions.keys())]
    text = clean_whitespace(" ".join(ordered))
    return text or None


def _map_openalex_work(work: dict[str, Any], query: str) -> Optional[AcademicSource]:
    title = clean_whitespace(work.get("title") or work.get("display_name"))
    if not title:
        return None

    oa_id = str(work.get("id") or "").strip() or None
    ids = work.get("ids") or {}
    doi = normalize_doi(work.get("doi") or ids.get("doi"))
    pmid = normalize_pmid(ids.get("pmid"))
    pmcid = str(ids.get("pmcid") or "").strip() or None
    if pmcid and "/" in pmcid:
        pmcid = pmcid.rstrip("/").split("/")[-1]

    authors: list[str] = []
    institutions_seen: set[str] = set()
    institutions: list[str] = []
    for authorship in (work.get("authorships") or [])[:25]:
        if not isinstance(authorship, dict):
            continue
        author_obj = authorship.get("author") or {}
        name = clean_whitespace(author_obj.get("display_name"))
        if name:
            authors.append(name)
        for inst in authorship.get("institutions") or []:
            if isinstance(inst, dict):
                iname = clean_whitespace(inst.get("display_name"))
                if iname and iname not in institutions_seen and len(institutions) < 8:
                    institutions_seen.add(iname)
                    institutions.append(iname)

    abstract = reconstruct_abstract(work.get("abstract_inverted_index"))
    pub_date = str(work.get("publication_date") or "").strip() or None
    pub_year = work.get("publication_year")
    if not isinstance(pub_year, int):
        pub_year = parse_year(pub_date)

    primary_loc = work.get("primary_location") or {}
    best_oa = work.get("best_oa_location") or {}
    source_meta = primary_loc.get("source") or {}
    journal = clean_whitespace(source_meta.get("display_name")) or None
    publisher = clean_whitespace(source_meta.get("host_organization_name")) or None
    landing_url = (
        primary_loc.get("landing_page_url")
        or (f"https://doi.org/{doi}" if doi else oa_id)
    )

    oa_info = work.get("open_access") or {}
    is_oa = bool(oa_info.get("is_oa"))
    oa_status = str(oa_info.get("oa_status") or ("open_access" if is_oa else "closed")).lower()
    oa_pdf = best_oa.get("pdf_url") or primary_loc.get("pdf_url")
    oa_url = oa_pdf or oa_info.get("oa_url") or best_oa.get("landing_page_url")
    full_text_url = oa_url if is_oa and oa_url else None
    license_info = primary_loc.get("license") or best_oa.get("license") or None

    work_type = str(work.get("type") or "").lower()
    source_kind = str(source_meta.get("type") or "").lower()

    if work_type == "preprint" or source_kind == "repository":
        source_type = "preprint" if work_type == "preprint" else "academic_repository"
        source_category = "B" if work_type == "preprint" else "D"
        peer_review_status = "preprint_not_peer_reviewed" if work_type == "preprint" else "unknown"
    elif work_type in ("article", "journal-article", "proceedings-article", "review") and source_kind in ("journal", "conference"):
        source_type = "peer_reviewed"
        source_category = "A"
        peer_review_status = "verified_peer_reviewed"
    elif work_type == "report":
        source_type = "official_report"
        source_category = "C"
        peer_review_status = "unknown"
    else:
        source_type = "academic_repository"
        source_category = "D"
        peer_review_status = "unknown"

    retracted = bool(work.get("is_retracted"))
    retraction_status = "retracted" if retracted else "none_reported"

    short_id = oa_id.rstrip("/").split("/")[-1] if oa_id else (doi or title[:24])
    cited_by = work.get("cited_by_count")
    citation_count = int(cited_by) if isinstance(cited_by, int) else None

    return AcademicSource(
        source_id=f"openalex:{short_id}",
        provider="openalex",
        title=title,
        authors=authors,
        abstract=abstract,
        doi=doi,
        pmid=pmid,
        pmcid=pmcid,
        openalex_id=oa_id,
        publication_date=pub_date,
        publication_year=pub_year,
        journal=journal,
        publisher=publisher,
        landing_page_url=landing_url,
        full_text_url=full_text_url,
        open_access_status=oa_status,
        license_information=str(license_info) if license_info else None,
        source_type=source_type,
        source_category=source_category,
        peer_review_status=peer_review_status,
        retraction_status=retraction_status,
        citation_count=citation_count,
        institutions=institutions,
        raw_metadata_reference={
            "provider": "openalex",
            "openalex_id": oa_id,
            "work_type": work_type or None,
            "source_kind": source_kind or None,
            "api_endpoint": OPENALEX_WORKS_URL,
            "is_oa": is_oa,
            "has_pdf_url": bool(oa_pdf),
        },
        providers=["openalex"],
        provider_ids={"openalex": oa_id or short_id},
        matched_query=query,
    )


class OpenAlexConnector(BaseSourceConnector):
    provider_name = "openalex"
    display_name = "OpenAlex"
    base_url = OPENALEX_WORKS_URL

    def search(self, query: str, max_results: int = 8) -> SourceSearchResult:
        clean_q = clean_whitespace(query)
        if not clean_q:
            return SourceSearchResult(provider=self.provider_name, query="", ok=False, error="Empty query")

        limit = max(1, min(20, int(max_results)))
        settings = get_settings()
        cache_key = f"openalex::{clean_q.lower()}::{limit}"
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
            "search": clean_q,
            "per-page": limit,
            "filter": "type:article|review|preprint|report",
        }
        if settings.academic_contact_email:
            params["mailto"] = settings.academic_contact_email
        if settings.openalex_api_key:
            params["api_key"] = settings.openalex_api_key

        t0 = time.monotonic()
        try:
            resp = http_get_with_retry(
                OPENALEX_WORKS_URL,
                params=params,
                timeout=float(settings.http_timeout_seconds),
                rate_limiter=_limiter,
                redact_secrets=[settings.openalex_api_key] if settings.openalex_api_key else None,
            )
            data = resp.json()
            results = data.get("results") or []
            total_avail = (data.get("meta") or {}).get("count")

            sources: list[AcademicSource] = []
            for work in results:
                if not isinstance(work, dict):
                    continue
                mapped = _map_openalex_work(work, clean_q)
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
