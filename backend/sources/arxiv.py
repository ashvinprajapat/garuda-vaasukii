"""
arXiv official Atom API connector (https://export.arxiv.org/api/query).
Always labels arXiv records as preprints (not independently peer-reviewed)
unless an explicit journal_ref and DOI indicate independent venue publication.
"""

from __future__ import annotations

import re
import time
import xml.etree.ElementTree as ET
from typing import Optional

from backend.services.cache_service import search_cache
from backend.services.config import get_settings
from backend.sources.base import (
    AcademicSource,
    BaseSourceConnector,
    RateLimiter,
    SourceSearchResult,
    clean_whitespace,
    http_get_with_retry,
    normalize_arxiv_id,
    normalize_doi,
    parse_year,
)

ARXIV_API_URL = "https://export.arxiv.org/api/query"
ATOM_NS = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
# Polite throttle matching arXiv API guidelines
_limiter = RateLimiter(1.0)


def _build_arxiv_search_query(query: str) -> str:
    tokens = [t for t in re.findall(r"[A-Za-z0-9\-]+", query) if len(t) >= 2]
    stop = {
        "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
        "how", "what", "why", "when", "does", "can", "about", "into", "between",
        "study", "research", "paper", "using", "affect", "impact", "relate",
    }
    filtered = [t for t in tokens if t.lower() not in stop][:6]
    if not filtered:
        filtered = tokens[:5]
    return " AND ".join(f"all:{t}" for t in filtered) if filtered else f"all:{query}"


def _parse_arxiv_feed(xml_text: str, query: str) -> list[AcademicSource]:
    sources: list[AcademicSource] = []
    root = ET.fromstring(xml_text)

    for entry in root.findall("atom:entry", ATOM_NS):
        raw_id = entry.findtext("atom:id", default="", namespaces=ATOM_NS)
        arxiv_id = normalize_arxiv_id(raw_id)
        title = clean_whitespace(entry.findtext("atom:title", default="", namespaces=ATOM_NS))
        if not title or title.lower() == "error":
            continue

        abstract = clean_whitespace(entry.findtext("atom:summary", default="", namespaces=ATOM_NS)) or None
        published = clean_whitespace(entry.findtext("atom:published", default="", namespaces=ATOM_NS))
        pub_date = published[:10] if len(published) >= 10 else (published or None)
        pub_year = parse_year(pub_date)

        authors = [
            clean_whitespace(a.findtext("atom:name", default="", namespaces=ATOM_NS))
            for a in entry.findall("atom:author", ATOM_NS)
        ]
        authors = [a for a in authors if a][:25]

        doi = normalize_doi(entry.findtext("arxiv:doi", default="", namespaces=ATOM_NS))
        journal_ref = clean_whitespace(entry.findtext("arxiv:journal_ref", default="", namespaces=ATOM_NS)) or None

        landing_url = f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else raw_id.strip() or None
        pdf_url: Optional[str] = None
        for link in entry.findall("atom:link", ATOM_NS):
            if link.attrib.get("title") == "pdf" or link.attrib.get("type") == "application/pdf":
                pdf_url = link.attrib.get("href")
                break
        if not pdf_url and arxiv_id:
            pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"

        categories = [
            c.attrib.get("term", "")
            for c in entry.findall("atom:category", ATOM_NS)
            if c.attrib.get("term")
        ]

        # arXiv papers are ALWAYS preprints unless independently published in a peer-reviewed venue.
        has_venue_pub = bool(journal_ref and doi)
        peer_review_status = "unknown" if has_venue_pub else "preprint_not_peer_reviewed"
        source_type = "preprint"
        source_category = "B"

        short_id = arxiv_id or title[:24]
        sources.append(AcademicSource(
            source_id=f"arxiv:{short_id}",
            provider="arxiv",
            title=title,
            authors=authors,
            abstract=abstract,
            doi=doi,
            arxiv_id=arxiv_id,
            publication_date=pub_date,
            publication_year=pub_year,
            journal=journal_ref or "arXiv (Preprint)",
            publisher="arXiv",
            landing_page_url=landing_url,
            full_text_url=pdf_url,
            open_access_status="open_access",
            license_information=None,  # Atom feed does not carry per-paper license reliably
            source_type=source_type,
            source_category=source_category,
            peer_review_status=peer_review_status,
            retraction_status="unknown",
            raw_metadata_reference={
                "provider": "arxiv",
                "arxiv_id": arxiv_id,
                "categories": categories[:6],
                "journal_ref": journal_ref,
                "api_endpoint": ARXIV_API_URL,
                "note": "Preprint unless independently published in a peer-reviewed venue.",
            },
            providers=["arxiv"],
            provider_ids={"arxiv": short_id},
            matched_query=query,
        ))
    return sources


class ArxivConnector(BaseSourceConnector):
    provider_name = "arxiv"
    display_name = "arXiv"
    base_url = ARXIV_API_URL

    def search(self, query: str, max_results: int = 8) -> SourceSearchResult:
        clean_q = clean_whitespace(query)
        if not clean_q:
            return SourceSearchResult(provider=self.provider_name, query="", ok=False, error="Empty query")

        limit = max(1, min(15, int(max_results)))
        settings = get_settings()
        cache_key = f"arxiv::{clean_q.lower()}::{limit}"
        cached = search_cache.get(cache_key)
        if cached is not None:
            return SourceSearchResult(
                provider=self.provider_name,
                query=clean_q,
                ok=True,
                sources=cached["sources"],
                cached=True,
                elapsed_ms=0,
            )

        params = {
            "search_query": _build_arxiv_search_query(clean_q),
            "start": 0,
            "max_results": limit,
            "sortBy": "relevance",
            "sortOrder": "descending",
        }

        t0 = time.monotonic()
        try:
            resp = http_get_with_retry(
                ARXIV_API_URL,
                params=params,
                timeout=float(max(settings.http_timeout_seconds, 20)),
                rate_limiter=_limiter,
            )
            sources = _parse_arxiv_feed(resp.text, clean_q)
            elapsed_ms = int((time.monotonic() - t0) * 1000)
            search_cache.set(cache_key, {"sources": sources}, ttl_seconds=settings.cache_ttl_seconds)
            return SourceSearchResult(
                provider=self.provider_name,
                query=clean_q,
                ok=True,
                sources=sources,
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
