"""
Source connector registry, subject-area database router, parallel fan-out,
stable-identifier deduplication, and relevance-aware ranking.
"""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, Optional

from backend.services.url_utils import canonicalize_url, content_tokens
from backend.sources.arxiv import ArxivConnector
from backend.sources.base import (
    AcademicSource,
    BaseSourceConnector,
    SourceSearchResult,
    normalize_arxiv_id,
    normalize_doi,
    normalize_pmid,
)
from backend.sources.crossref import CrossrefConnector
from backend.sources.europe_pmc import EuropePMCConnector
from backend.sources.openalex import OpenAlexConnector
from backend.sources.pubmed import PubMedConnector

ProgressCallback = Optional[Callable[[dict[str, Any]], None]]

ALL_CONNECTORS: dict[str, BaseSourceConnector] = {
    "openalex": OpenAlexConnector(),
    "crossref": CrossrefConnector(),
    "arxiv": ArxivConnector(),
    "pubmed": PubMedConnector(),
    "europe_pmc": EuropePMCConnector(),
}

# Subject-area keyword cues for smart routing (never send every query blindly to every DB!)
_BIOMEDICAL_RE = re.compile(
    r"\b(?:medicine|medical|clinical|patient|patients|disease|cancer|tumor|tumour|vaccine|vaccination|"
    r"drug|therapy|treatment|surgery|hospital|diabetes|cardiovascular|heart|hypertension|stroke|"
    r"alzheimer|infection|virus|bacterial|antibiotic|protein|genome|gene|genetic|dna|rna|crispr|"
    r"cell|immune|immunotherapy|neuroscience|brain|depression|anxiety|mental\s+health|psychiatric|"
    r"epidemiology|mortality|biomarker|pharmaceutical|biomedical|nutrition|diet|obesity|coffee\s+.*heart|"
    r"health\s+outcome|blood\s+pressure|insulin|asthma|covid|sars|pandemic|toxicity|side\s+effect)\b",
    re.IGNORECASE,
)

_CS_PHYSICS_MATH_RE = re.compile(
    r"\b(?:algorithm|algorithms|machine\s+learning|deep\s+learning|neural\s+network|transformer|"
    r"llm|large\s+language\s+model|artificial\s+intelligence|computer\s+vision|nlp|robotics|"
    r"cryptography|quantum\s+computing|quantum|cybersecurity|blockchain|compiler|distributed\s+system|"
    r"reinforcement\s+learning|diffusion\s+model|software\s+engineering|database|graph\s+neural|"
    r"astrophysics|particle\s+physics|condensed\s+matter|optics|thermodynamics|fluid\s+dynamics|"
    r"semiconductor|battery\s+electrolyte|solid-state\s+batter|theorem|optimization|stochastic|"
    r"photonics|superconductor|mathematic)\b",
    re.IGNORECASE,
)

_EDUCATION_SOCIAL_RE = re.compile(
    r"\b(?:education|academic\s+performance|university\s+students?|college\s+students?|school|students?|"
    r"gpa|grades?|learning\s+outcome|classroom|curriculum|pedagogy|teaching|literacy|higher\s+education|"
    r"social\s+media|screen\s+time|smartphones?|sociology|psychology|economics?|economic|policy|unemployment|"
    r"poverty|inequality|productivity|workplace|remote\s+work|urbanization|governance|demographics?|"
    r"behavioral|behavioural|survey|questionnaire|undergraduate|postgraduate|dropout|enrollment)\b",
    re.IGNORECASE,
)

_INSTITUTIONAL_POLICY_RE = re.compile(
    r"\b(?:admission|eligibility|cutoff|criteria|government\s+policy|regulation|law|act\s+20\d{2}|"
    r"budget|election|tariff|ministry|official\s+report|whitepaper|guidelines?|standards?|gdp|"
    r"central\s+bank|interest\s+rate|inflation|renewable\s+capacity|climate\s+agreement)\b",
    re.IGNORECASE,
)


def classify_subject_area(question: str, intent: str = "") -> str:
    """Classify the primary subject area of a research question deterministically."""
    text = (question or "").strip()
    if not text:
        return "general"

    bio_hits = len(_BIOMEDICAL_RE.findall(text))
    cs_hits = len(_CS_PHYSICS_MATH_RE.findall(text))
    edu_hits = len(_EDUCATION_SOCIAL_RE.findall(text))
    policy_hits = len(_INSTITUTIONAL_POLICY_RE.findall(text))

    # Avoid misrouting "social media & academic performance" into CS or PubMed
    if edu_hits >= 1 and edu_hits >= bio_hits and cs_hits == 0:
        return "education_social_science"
    if bio_hits >= 1 and bio_hits >= cs_hits and bio_hits >= edu_hits:
        return "biomedical_health"
    if cs_hits >= 1 and cs_hits >= bio_hits:
        return "computer_science_physics"
    if policy_hits >= 1 and edu_hits == 0 and bio_hits == 0 and cs_hits == 0:
        return "policy_institutional"
    if intent == "scientific":
        return "general_science"
    if edu_hits >= 1:
        return "education_social_science"
    return "general"


def select_sources_for_query(
    question: str,
    subject_area: Optional[str] = None,
    intent: str = "",
) -> dict[str, Any]:
    """
    Select appropriate academic databases for the query's subject area.
    Returns selected providers, rationale, and whether secondary institutional
    web discovery (DuckDuckGo) is recommended.
    """
    area = (subject_area or "").strip().lower() or classify_subject_area(question, intent=intent)

    if area in ("biomedical_health", "biomedical", "life_sciences", "health", "medicine"):
        providers = ["pubmed", "europe_pmc", "openalex", "crossref"]
        rationale = "Biomedical/life-sciences question routed to PubMed, Europe PMC, OpenAlex, and Crossref."
        include_web = False
    elif area in ("computer_science_physics", "computer_science", "ai", "physics", "mathematics", "engineering"):
        providers = ["openalex", "crossref", "arxiv"]
        rationale = "Computer science / engineering / physics question routed to OpenAlex, Crossref, and arXiv (preprints clearly labeled)."
        include_web = False
    elif area in ("education_social_science", "education", "social_science", "psychology", "economics", "humanities"):
        providers = ["openalex", "crossref"]
        rationale = "Education/social-science question routed to OpenAlex and Crossref (excluding unrelated biomedical/CS repositories)."
        include_web = True
    elif area in ("policy_institutional", "institutional", "admissions", "current_events"):
        providers = ["openalex", "crossref"]
        rationale = "Policy/institutional question routed to OpenAlex and Crossref with secondary web discovery for official reports."
        include_web = True
    elif area == "general_science":
        providers = ["openalex", "crossref", "europe_pmc"]
        rationale = "General scientific question routed to OpenAlex, Crossref, and Europe PMC."
        include_web = False
    else:
        providers = ["openalex", "crossref"]
        rationale = "General research question routed to OpenAlex and Crossref with secondary institutional web discovery."
        include_web = True

    return {
        "subject_area": area,
        "providers": providers,
        "include_secondary_web": include_web,
        "rationale": rationale,
    }


def _normalize_title_key(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (title or "").lower()).strip()


def _first_author_surname(authors: list[str]) -> str:
    if not authors:
        return ""
    first = authors[0].strip()
    if "," in first:
        return re.sub(r"[^a-z]", "", first.split(",")[0].lower())
    parts = first.split()
    return re.sub(r"[^a-z]", "", parts[-1].lower()) if parts else ""


def _record_identity_keys(src: AcademicSource) -> list[str]:
    """Return ordered stable deduplication keys for an AcademicSource record."""
    keys: list[str] = []
    if src.doi:
        doi = normalize_doi(src.doi)
        if doi:
            keys.append(f"doi:{doi}")
    if src.pmid:
        pmid = normalize_pmid(src.pmid)
        if pmid:
            keys.append(f"pmid:{pmid}")
    if src.arxiv_id:
        aid = normalize_arxiv_id(src.arxiv_id, strip_version=True)
        if aid:
            keys.append(f"arxiv:{aid.lower()}")
    if src.openalex_id:
        keys.append(f"oa:{src.openalex_id.lower().rstrip('/')}")
    url = src.best_url()
    if url:
        canon = canonicalize_url(url)
        if canon:
            keys.append(f"url:{canon}")

    norm_title = _normalize_title_key(src.title)
    if len(norm_title) >= 12:
        surname = _first_author_surname(src.authors)
        year = str(src.publication_year or "")
        if surname and year:
            keys.append(f"tay:{norm_title}|{surname}|{year}")
        elif year:
            keys.append(f"ty:{norm_title}|{year}")
        else:
            keys.append(f"t:{norm_title}")
    return keys


def _merge_sources(primary: AcademicSource, secondary: AcademicSource) -> AcademicSource:
    """Merge metadata from a duplicate record into the primary AcademicSource without inventing data."""
    # Preserve all providers that returned this publication
    for prov in secondary.providers:
        if prov not in primary.providers:
            primary.providers.append(prov)
    for k, v in secondary.provider_ids.items():
        primary.provider_ids.setdefault(k, v)

    # Keep the richer abstract/metadata
    if secondary.abstract and (not primary.abstract or len(secondary.abstract) > len(primary.abstract)):
        primary.abstract = secondary.abstract
        if primary.content_access == "metadata_only":
            primary.content_access = "abstract_only"

    if not primary.doi and secondary.doi:
        primary.doi = secondary.doi
    if not primary.pmid and secondary.pmid:
        primary.pmid = secondary.pmid
    if not primary.pmcid and secondary.pmcid:
        primary.pmcid = secondary.pmcid
    if not primary.arxiv_id and secondary.arxiv_id:
        primary.arxiv_id = secondary.arxiv_id
    if not primary.openalex_id and secondary.openalex_id:
        primary.openalex_id = secondary.openalex_id
    if not primary.authors and secondary.authors:
        primary.authors = list(secondary.authors)
    elif len(secondary.authors) > len(primary.authors):
        primary.authors = list(secondary.authors)
    if not primary.institutions and secondary.institutions:
        primary.institutions = list(secondary.institutions)
    if not primary.publication_date and secondary.publication_date:
        primary.publication_date = secondary.publication_date
    if primary.publication_year is None and secondary.publication_year is not None:
        primary.publication_year = secondary.publication_year
    if not primary.journal and secondary.journal:
        primary.journal = secondary.journal
    if not primary.publisher and secondary.publisher:
        primary.publisher = secondary.publisher
    if not primary.landing_page_url and secondary.landing_page_url:
        primary.landing_page_url = secondary.landing_page_url
    if not primary.full_text_url and secondary.full_text_url:
        primary.full_text_url = secondary.full_text_url
    # Prefer Europe PMC OA full-text XML URL when available because it's clean & licensed
    elif secondary.full_text_url and "europepmc.org" in secondary.full_text_url and "fullTextXML" in secondary.full_text_url:
        primary.full_text_url = secondary.full_text_url

    if primary.open_access_status == "unknown" and secondary.open_access_status != "unknown":
        primary.open_access_status = secondary.open_access_status
    if not primary.license_information and secondary.license_information:
        primary.license_information = secondary.license_information

    # Upgrade category / peer review conservatively if verified
    if primary.peer_review_status == "unknown" and secondary.peer_review_status != "unknown":
        primary.peer_review_status = secondary.peer_review_status
    # Never hide a retraction notice!
    if secondary.retraction_status == "retracted":
        primary.retraction_status = "retracted"
    elif primary.retraction_status == "unknown" and secondary.retraction_status != "unknown":
        primary.retraction_status = secondary.retraction_status
    elif primary.retraction_status == "none_reported" and secondary.retraction_status == "corrected":
        primary.retraction_status = "corrected"

    if secondary.citation_count is not None:
        if primary.citation_count is None or secondary.citation_count > primary.citation_count:
            primary.citation_count = secondary.citation_count

    return primary


def deduplicate_sources(sources: list[AcademicSource]) -> tuple[list[AcademicSource], int]:
    """
    Deduplicate academic records using stable identifiers (DOI, PMID, arXiv ID,
    OpenAlex ID, canonical URL, normalized title+author+year).
    Returns (unique_sources, duplicate_count_removed).
    """
    unique: list[AcademicSource] = []
    key_to_idx: dict[str, int] = {}
    duplicates = 0

    for src in sources:
        keys = _record_identity_keys(src)
        matched_idx: Optional[int] = None
        for k in keys:
            if k in key_to_idx:
                matched_idx = key_to_idx[k]
                break

        if matched_idx is not None:
            merged = _merge_sources(unique[matched_idx], src)
            unique[matched_idx] = merged
            # Register any newly discovered stable identifiers
            for k in _record_identity_keys(merged):
                key_to_idx[k] = matched_idx
            duplicates += 1
        else:
            idx = len(unique)
            unique.append(src)
            for k in keys:
                key_to_idx[k] = idx

    return unique, duplicates


def _rank_score(src: AcademicSource, query_tokens: set[str]) -> float:
    """Rank deduplicated academic sources by topical match, abstract availability, authority, and freshness."""
    title_toks = content_tokens(src.title, use_stemming=True)
    abs_toks = content_tokens(src.abstract or "", use_stemming=True)
    all_toks = title_toks | abs_toks

    overlap = len(query_tokens & all_toks) / max(1, len(query_tokens)) if query_tokens else 0.0
    title_hit = len(query_tokens & title_toks) / max(1, len(query_tokens)) if query_tokens else 0.0

    score = (overlap * 4.0) + (title_hit * 2.5)
    if src.abstract and len(src.abstract) >= 120:
        score += 1.5
    if src.source_category == "A":
        score += 0.9
    elif src.source_category == "C":
        score += 0.6
    elif src.source_category == "B":
        score += 0.2
    if src.doi:
        score += 0.3
    if src.open_access_status == "open_access" or src.full_text_url:
        score += 0.25
    if src.retraction_status == "retracted":
        score -= 2.5  # Keep visible if already matched, or strongly demote
    if src.citation_count and src.citation_count > 10:
        score += min(0.8, 0.15 * (src.citation_count ** 0.25))
    return score


def search_academic_sources(
    queries: list[str],
    providers: list[str],
    question: str = "",
    max_per_provider_query: int = 5,
    max_total: int = 12,
    discovery_role: str = "primary",
    progress_callback: Optional[Callable[[str, str, str, int], None]] = None,
) -> dict[str, Any]:
    """
    Search selected academic connectors in parallel with fault isolation,
    deduplicate across providers, and rank results by topical relevance & evidence readiness.
    """
    clean_queries = []
    seen_q: set[str] = set()
    for q in queries or []:
        c = (q or "").strip()
        if c and c.lower() not in seen_q:
            seen_q.add(c.lower())
            clean_queries.append(c)

    active_providers = [p for p in providers if p in ALL_CONNECTORS]
    if not clean_queries or not active_providers:
        return {
            "sources": [],
            "provider_logs": [],
            "provider_summary": {},
            "raw_count": 0,
            "duplicates_removed": 0,
            "failed_providers": [],
        }

    # Build (provider, query) tasks capped reasonably so public demo stays fast & polite
    tasks: list[tuple[str, str]] = []
    for prov in active_providers:
        # Use up to 2 focused queries per provider per pass to respect rate limits
        for q in clean_queries[:2]:
            tasks.append((prov, q))

    raw_sources: list[AcademicSource] = []
    provider_logs: list[dict[str, Any]] = []
    provider_summary: dict[str, dict[str, Any]] = {
        p: {
            "provider": p,
            "display_name": ALL_CONNECTORS[p].display_name,
            "status": "pending",
            "records_returned": 0,
            "queries_run": 0,
            "queries_failed": 0,
            "errors": [],
            "cached": False,
        }
        for p in active_providers
    }

    workers = min(5, len(tasks))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        future_map = {}
        for prov, q in tasks:
            connector = ALL_CONNECTORS[prov]
            if progress_callback:
                progress_callback(
                    f"search_{prov}",
                    f"Searching {connector.display_name}",
                    f"Querying {connector.display_name}: \"{q[:90]}\"",
                    0,
                )
            fut = pool.submit(connector.search, q, max_per_provider_query)
            future_map[fut] = (prov, q)

        completed = 0
        for fut in as_completed(future_map):
            prov, q = future_map[fut]
            completed += 1
            connector = ALL_CONNECTORS[prov]
            try:
                res: SourceSearchResult = fut.result()
            except Exception as exc:
                res = SourceSearchResult(provider=prov, query=q, ok=False, error=str(exc)[:220])

            provider_logs.append(res.to_log_dict())
            summary = provider_summary[prov]
            summary["queries_run"] += 1
            if res.cached:
                summary["cached"] = True

            if res.ok:
                for src in res.sources:
                    src.discovery_role = discovery_role
                    raw_sources.append(src)
                summary["records_returned"] += len(res.sources)
                if progress_callback:
                    progress_callback(
                        f"search_{prov}",
                        f"Completed {connector.display_name}",
                        f"{connector.display_name} returned {len(res.sources)} record(s) in {res.elapsed_ms}ms"
                        + (" (cached)" if res.cached else ""),
                        int((completed / max(1, len(tasks))) * 100),
                    )
            else:
                summary["queries_failed"] += 1
                if res.error:
                    summary["errors"].append(res.error)
                if progress_callback:
                    progress_callback(
                        f"search_{prov}",
                        f"{connector.display_name} warning",
                        f"{connector.display_name} failed for query: {res.error or 'unavailable'}",
                        int((completed / max(1, len(tasks))) * 100),
                    )

    failed_providers: list[str] = []
    for prov, summary in provider_summary.items():
        if summary["queries_failed"] == 0:
            summary["status"] = "completed"
        elif summary["records_returned"] > 0 or summary["queries_failed"] < summary["queries_run"]:
            summary["status"] = "partial"
        else:
            summary["status"] = "failed"
            failed_providers.append(prov)

    unique_sources, dup_count = deduplicate_sources(raw_sources)
    q_tokens = content_tokens(question or clean_queries[0], use_stemming=True)
    unique_sources.sort(key=lambda s: _rank_score(s, q_tokens), reverse=True)
    ranked = unique_sources[:max_total]

    return {
        "sources": ranked,
        "provider_logs": provider_logs,
        "provider_summary": provider_summary,
        "raw_count": len(raw_sources),
        "duplicates_removed": dup_count,
        "failed_providers": failed_providers,
    }
