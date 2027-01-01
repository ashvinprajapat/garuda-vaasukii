"""
PubMed official NCBI E-utilities connector (https://eutils.ncbi.nlm.nih.gov/entrez/eutils/).
Respects NCBI rate limits (3 req/s without key, 10 req/s with NCBI_API_KEY) and sends
tool/email parameters per NCBI policy.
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
    safe_iso_date,
)

NCBI_EUTILS_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
_MONTH_MAP = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}
_limiter_no_key = RateLimiter(0.4)   # <= 2.5 req/s safe under 3 req/s limit
_limiter_with_key = RateLimiter(0.12)  # <= 8.3 req/s safe under 10 req/s limit


def _parse_pubmed_date(article_elem: ET.Element) -> tuple[Optional[str], Optional[int]]:
    # Prefer ArticleDate (electronic publication date), then Journal PubDate
    ad = article_elem.find(".//ArticleDate")
    if ad is not None:
        iso = safe_iso_date(ad.findtext("Year"), ad.findtext("Month"), ad.findtext("Day"))
        if iso:
            return iso, parse_year(iso)

    pd = article_elem.find(".//Journal/JournalIssue/PubDate")
    if pd is not None:
        year = pd.findtext("Year")
        month_raw = (pd.findtext("Month") or "").strip().lower()[:3]
        month = int(month_raw) if month_raw.isdigit() else _MONTH_MAP.get(month_raw)
        day = pd.findtext("Day")
        iso = safe_iso_date(year, month, day)
        if iso:
            return iso, parse_year(iso)
        medline = pd.findtext("MedlineDate")
        yr = parse_year(medline)
        if yr:
            return str(yr), yr

    return None, None


def _parse_pubmed_xml(xml_text: str, query: str) -> list[AcademicSource]:
    sources: list[AcademicSource] = []
    root = ET.fromstring(xml_text)

    for art in root.findall(".//PubmedArticle"):
        pmid = normalize_pmid(art.findtext(".//MedlineCitation/PMID"))
        article_elem = art.find(".//MedlineCitation/Article")
        if article_elem is None or not pmid:
            continue

        title_el = article_elem.find("ArticleTitle")
        title = clean_whitespace("".join(title_el.itertext())) if title_el is not None else ""
        if not title:
            continue

        # Combine structured abstract sections preserving labels when present
        abs_parts: list[str] = []
        for ab in article_elem.findall(".//Abstract/AbstractText"):
            txt = clean_whitespace("".join(ab.itertext()))
            if not txt:
                continue
            label = clean_whitespace(ab.attrib.get("Label"))
            abs_parts.append(f"{label}: {txt}" if label else txt)
        abstract = " ".join(abs_parts).strip() or None

        authors: list[str] = []
        for auth in article_elem.findall(".//AuthorList/Author")[:25]:
            collective = clean_whitespace(auth.findtext("CollectiveName"))
            if collective:
                authors.append(collective)
                continue
            fore = clean_whitespace(auth.findtext("ForeName"))
            last = clean_whitespace(auth.findtext("LastName"))
            full = f"{fore} {last}".strip()
            if full:
                authors.append(full)

        journal = clean_whitespace(article_elem.findtext(".//Journal/Title")) or None
        pub_date, pub_year = _parse_pubmed_date(article_elem)

        doi: Optional[str] = None
        pmcid: Optional[str] = None
        for aid in art.findall(".//PubmedData/ArticleIdList/ArticleId"):
            id_type = (aid.attrib.get("IdType") or "").lower()
            if id_type == "doi" and not doi:
                doi = normalize_doi(aid.text)
            elif id_type == "pmc" and not pmcid and aid.text:
                pmcid = aid.text.strip()

        pub_types = [
            clean_whitespace(pt.text).lower()
            for pt in article_elem.findall(".//PublicationTypeList/PublicationType")
            if pt.text
        ]
        retraction_status = "none_reported"
        if any("retracted publication" in pt or "retraction of publication" in pt for pt in pub_types):
            retraction_status = "retracted"
        elif any("published erratum" in pt or "correction" in pt for pt in pub_types):
            retraction_status = "corrected"

        is_preprint = any("preprint" in pt for pt in pub_types)
        if is_preprint:
            source_type = "preprint"
            source_category = "B"
            peer_review_status = "preprint_not_peer_reviewed"
        elif any(k in pt for pt in pub_types for k in ("journal article", "clinical trial", "meta-analysis", "systematic review", "randomized controlled trial")):
            source_type = "peer_reviewed"
            source_category = "A"
            peer_review_status = "verified_peer_reviewed"
        else:
            source_type = "academic_repository"
            source_category = "D"
            peer_review_status = "unknown"

        landing_url = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
        full_text_url = f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/" if pmcid else None
        oa_status = "open_access" if pmcid else "unknown"

        sources.append(AcademicSource(
            source_id=f"pubmed:{pmid}",
            provider="pubmed",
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
            license_information=None,
            source_type=source_type,
            source_category=source_category,
            peer_review_status=peer_review_status,
            retraction_status=retraction_status,
            raw_metadata_reference={
                "provider": "pubmed",
                "pmid": pmid,
                "pmcid": pmcid,
                "publication_types": pub_types[:6],
                "api_endpoint": NCBI_EUTILS_BASE,
            },
            providers=["pubmed"],
            provider_ids={"pubmed": pmid},
            matched_query=query,
        ))
    return sources


class PubMedConnector(BaseSourceConnector):
    provider_name = "pubmed"
    display_name = "PubMed"
    base_url = NCBI_EUTILS_BASE

    def search(self, query: str, max_results: int = 8) -> SourceSearchResult:
        clean_q = clean_whitespace(query)
        if not clean_q:
            return SourceSearchResult(provider=self.provider_name, query="", ok=False, error="Empty query")

        limit = max(1, min(20, int(max_results)))
        settings = get_settings()
        cache_key = f"pubmed::{clean_q.lower()}::{limit}"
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

        limiter = _limiter_with_key if settings.ncbi_api_key else _limiter_no_key
        common_params: dict[str, Any] = {"tool": "garuda_research"}
        if settings.academic_contact_email:
            common_params["email"] = settings.academic_contact_email
        if settings.ncbi_api_key:
            common_params["api_key"] = settings.ncbi_api_key
        secrets = [settings.ncbi_api_key] if settings.ncbi_api_key else None

        t0 = time.monotonic()
        try:
            esearch_resp = http_get_with_retry(
                f"{NCBI_EUTILS_BASE}/esearch.fcgi",
                params={
                    **common_params,
                    "db": "pubmed",
                    "term": clean_q,
                    "retmax": limit,
                    "retmode": "json",
                    "sort": "relevance",
                },
                timeout=float(settings.http_timeout_seconds),
                rate_limiter=limiter,
                redact_secrets=secrets,
            )
            esearch_data = (esearch_resp.json() or {}).get("esearchresult") or {}
            id_list = [str(i).strip() for i in (esearch_data.get("idlist") or []) if str(i).strip()]
            total_count_raw = esearch_data.get("count")
            total_avail = int(total_count_raw) if str(total_count_raw or "").isdigit() else None

            if not id_list:
                elapsed_ms = int((time.monotonic() - t0) * 1000)
                return SourceSearchResult(
                    provider=self.provider_name,
                    query=clean_q,
                    ok=True,
                    sources=[],
                    total_available=total_avail or 0,
                    elapsed_ms=elapsed_ms,
                )

            efetch_resp = http_get_with_retry(
                f"{NCBI_EUTILS_BASE}/efetch.fcgi",
                params={
                    **common_params,
                    "db": "pubmed",
                    "id": ",".join(id_list),
                    "retmode": "xml",
                },
                timeout=float(max(settings.http_timeout_seconds, 20)),
                rate_limiter=limiter,
                redact_secrets=secrets,
            )
            sources = _parse_pubmed_xml(efetch_resp.text, clean_q)
            elapsed_ms = int((time.monotonic() - t0) * 1000)
            search_cache.set(cache_key, {"sources": sources, "total_available": total_avail}, ttl_seconds=settings.cache_ttl_seconds)
            return SourceSearchResult(
                provider=self.provider_name,
                query=clean_q,
                ok=True,
                sources=sources,
                total_available=total_avail,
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
