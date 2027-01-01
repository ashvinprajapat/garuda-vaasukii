"""
Europe PMC official REST API connector (https://www.ebi.ac.uk/europepmc/webservices/rest/).
Supports metadata/abstract search plus eligible open-access full-text XML retrieval
respecting license/reuse metadata.
"""

from __future__ import annotations

import time
import xml.etree.ElementTree as ET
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
    strip_xml_tags,
)

EUROPE_PMC_BASE = "https://www.ebi.ac.uk/europepmc/webservices/rest"
_limiter = RateLimiter(0.2)


def _map_europe_pmc_record(rec: dict[str, Any], query: str) -> Optional[AcademicSource]:
    title = clean_whitespace(rec.get("title"))
    if not title:
        return None

    epmc_id = str(rec.get("id") or "").strip() or None
    source_db = str(rec.get("source") or "MED").strip()
    pmid = normalize_pmid(rec.get("pmid"))
    pmcid = str(rec.get("pmcid") or "").strip() or None
    doi = normalize_doi(rec.get("doi"))

    authors: list[str] = []
    author_list = ((rec.get("authorList") or {}).get("author")) or []
    if isinstance(author_list, list):
        for a in author_list[:25]:
            if isinstance(a, dict):
                full = clean_whitespace(a.get("fullName") or f"{a.get('firstName', '')} {a.get('lastName', '')}")
                if full:
                    authors.append(full)
    if not authors and rec.get("authorString"):
        authors = [clean_whitespace(x) for x in str(rec["authorString"]).split(",") if clean_whitespace(x)][:25]

    abstract = strip_xml_tags(rec.get("abstractText")) or None
    pub_date = str(rec.get("firstPublicationDate") or "").strip() or None
    pub_year_raw = rec.get("pubYear")
    pub_year = int(pub_year_raw) if str(pub_year_raw or "").isdigit() else parse_year(pub_date)

    journal_info = (rec.get("journalInfo") or {}).get("journal") or {}
    journal = clean_whitespace(journal_info.get("title") or rec.get("journalTitle")) or None

    is_oa = str(rec.get("isOpenAccess") or "").upper() == "Y"
    in_epmc = str(rec.get("inEPMC") or "").upper() == "Y"
    oa_status = "open_access" if is_oa else "closed"
    license_info = str(rec.get("license") or "").strip() or None

    if pmcid:
        landing_url = f"https://europepmc.org/article/PMC/{pmcid}"
    elif pmid:
        landing_url = f"https://europepmc.org/article/MED/{pmid}"
    elif doi:
        landing_url = f"https://doi.org/{doi}"
    elif epmc_id:
        landing_url = f"https://europepmc.org/article/{source_db}/{epmc_id}"
    else:
        landing_url = None

    # Only offer full-text XML URL when explicitly open access AND hosted in Europe PMC!
    full_text_url = None
    if is_oa and in_epmc and pmcid:
        full_text_url = f"{EUROPE_PMC_BASE}/{pmcid}/fullTextXML"

    pub_types = [
        clean_whitespace(str(pt)).lower()
        for pt in (((rec.get("pubTypeList") or {}).get("pubType")) or [])
        if pt
    ]
    retraction_status = "none_reported"
    if any("retract" in pt for pt in pub_types):
        retraction_status = "retracted"
    elif any("errat" in pt or "correction" in pt for pt in pub_types):
        retraction_status = "corrected"

    if source_db.upper() == "PPR" or any("preprint" in pt for pt in pub_types):
        source_type = "preprint"
        source_category = "B"
        peer_review_status = "preprint_not_peer_reviewed"
    elif any(k in pt for pt in pub_types for k in ("journal article", "research-article", "review", "clinical trial", "meta-analysis", "systematic review")):
        source_type = "peer_reviewed"
        source_category = "A"
        peer_review_status = "verified_peer_reviewed"
    else:
        source_type = "academic_repository"
        source_category = "D"
        peer_review_status = "unknown"

    cited = rec.get("citedByCount")
    citation_count = int(cited) if isinstance(cited, int) else None
    short_id = pmcid or pmid or epmc_id or (doi or title[:24])

    return AcademicSource(
        source_id=f"europe_pmc:{short_id}",
        provider="europe_pmc",
        title=title,
        authors=authors,
        abstract=abstract,
        doi=doi,
        pmid=pmid,
        pmcid=pmcid,
        publication_date=pub_date,
        publication_year=pub_year,
        journal=journal,
        publisher=None,
        landing_page_url=landing_url,
        full_text_url=full_text_url,
        open_access_status=oa_status,
        license_information=license_info,
        source_type=source_type,
        source_category=source_category,
        peer_review_status=peer_review_status,
        retraction_status=retraction_status,
        citation_count=citation_count,
        raw_metadata_reference={
            "provider": "europe_pmc",
            "id": epmc_id,
            "source_db": source_db,
            "pmcid": pmcid,
            "in_epmc": in_epmc,
            "is_oa": is_oa,
            "license": license_info,
            "pub_types": pub_types[:6],
            "api_endpoint": f"{EUROPE_PMC_BASE}/search",
        },
        providers=["europe_pmc"],
        provider_ids={"europe_pmc": short_id},
        matched_query=query,
    )


def fetch_europe_pmc_full_text_xml(pmcid: str, max_chars: int = 18000) -> list[dict[str, str]]:
    """
    Fetch and parse eligible open-access full-text XML sections from Europe PMC.
    Returns list of {"section": heading, "text": paragraph}.
    """
    clean_pmcid = str(pmcid or "").strip().upper()
    if not clean_pmcid.startswith("PMC"):
        return []
    settings = get_settings()
    resp = http_get_with_retry(
        f"{EUROPE_PMC_BASE}/{clean_pmcid}/fullTextXML",
        timeout=float(max(settings.http_timeout_seconds, 20)),
        max_retries=1,
        rate_limiter=_limiter,
    )
    root = ET.fromstring(resp.text)
    body = root.find(".//body")
    if body is None:
        return []

    sections: list[dict[str, str]] = []
    total_chars = 0
    for sec in body.findall(".//sec"):
        title_el = sec.find("title")
        heading = clean_whitespace("".join(title_el.itertext())) if title_el is not None else ""
        # Skip reference/acknowledgement clutter
        if heading.lower() in {"references", "acknowledgements", "acknowledgments", "funding", "author contributions", "competing interests", "conflict of interest"}:
            continue
        for p in sec.findall("p"):
            txt = clean_whitespace("".join(p.itertext()))
            if len(txt.split()) < 6:
                continue
            sections.append({"section": heading[:120], "text": txt[:1400]})
            total_chars += len(txt)
            if total_chars >= max_chars or len(sections) >= 60:
                return sections
    return sections


class EuropePMCConnector(BaseSourceConnector):
    provider_name = "europe_pmc"
    display_name = "Europe PMC"
    base_url = EUROPE_PMC_BASE

    def search(self, query: str, max_results: int = 8) -> SourceSearchResult:
        clean_q = clean_whitespace(query)
        if not clean_q:
            return SourceSearchResult(provider=self.provider_name, query="", ok=False, error="Empty query")

        limit = max(1, min(20, int(max_results)))
        settings = get_settings()
        cache_key = f"europe_pmc::{clean_q.lower()}::{limit}"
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

        params = {
            "query": clean_q,
            "format": "json",
            "pageSize": limit,
            "resultType": "core",
        }

        t0 = time.monotonic()
        try:
            resp = http_get_with_retry(
                f"{EUROPE_PMC_BASE}/search",
                params=params,
                timeout=float(settings.http_timeout_seconds),
                rate_limiter=_limiter,
            )
            data = resp.json() or {}
            total_avail = data.get("hitCount")
            records = ((data.get("resultList") or {}).get("result")) or []

            sources: list[AcademicSource] = []
            for rec in records:
                if not isinstance(rec, dict):
                    continue
                mapped = _map_europe_pmc_record(rec, clean_q)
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
