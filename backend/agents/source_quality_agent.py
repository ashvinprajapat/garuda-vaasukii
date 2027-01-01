import re
from datetime import datetime
from typing import Any, Optional

from backend.services.config import get_settings
from backend.services.llm_service import LLMUsageTracker, generate_json
from backend.services.url_utils import extract_years, get_root_domain

GOV_SUFFIXES = (".gov", ".gov.in", ".gov.uk", ".gov.au", ".go.jp", ".nic.in", ".gc.ca", ".europa.eu")
EDU_SUFFIXES = (".edu", ".ac.in", ".edu.in", ".ac.uk", ".edu.au", ".res.in")

PRIMARY_RESEARCH_DOMAINS = {
    "nature.com", "science.org", "sciencedirect.com", "springer.com",
    "pubmed.ncbi.nlm.nih.gov", "ncbi.nlm.nih.gov", "arxiv.org", "biorxiv.org",
    "medrxiv.org", "thelancet.com", "bmj.com", "nejm.org", "jamanetwork.com",
    "ieee.org", "acm.org", "cell.com", "plos.org", "pnas.org", "frontiersin.org",
}

OFFICIAL_INSTITUTION_DOMAINS = {
    "who.int", "un.org", "ipcc.ch", "worldbank.org", "imf.org", "oecd.org",
    "nasa.gov", "noaa.gov", "nih.gov", "cdc.gov", "fda.gov", "epa.gov",
    "isro.gov.in", "rbi.org.in", "icmr.gov.in", "esa.int", "cern.ch", "nist.gov",
}

REPUTABLE_NEWS_DOMAINS = {
    "reuters.com", "apnews.com", "bbc.com", "bbc.co.uk", "npr.org",
    "theguardian.com", "economist.com", "ft.com", "nytimes.com",
    "washingtonpost.com", "thehindu.com", "indianexpress.com", "livemint.com",
    "dw.com", "aljazeera.com", "cnbc.com", "bloomberg.com", "pbs.org",
    "arstechnica.com", "scientificamerican.com", "newscientist.com",
}

MAJOR_REFERENCE_DOMAINS = {
    "britannica.com", "mayoclinic.org", "clevelandclinic.org",
    "hopkinsmedicine.org", "nhs.uk", "medlineplus.gov", "investopedia.com",
}

EXCLUDED_TERTIARY_DOMAINS = {
    "wikipedia.org",
}

TECHNICAL_DOCS_DOMAINS = {
    "docs.python.org", "developer.mozilla.org", "w3.org", "ietf.org",
    "kubernetes.io", "fastapi.tiangolo.com", "github.com", "openai.com",
    "ai.google.dev", "developers.google.com", "cloud.google.com",
}

COMMUNITY_UGC_DOMAINS = {
    "reddit.com", "quora.com", "medium.com", "pinterest.com",
    "answers.yahoo.com", "tumblr.com", "blogspot.com", "facebook.com",
    "x.com", "twitter.com", "tiktok.com", "instagram.com", "youtube.com",
    "brainly.in", "brainly.com", "chegg.com", "coursehero.com",
}

PREPRINT_DOMAINS = {
    "arxiv.org", "biorxiv.org", "medrxiv.org", "ssrn.com", "osf.io", "zenodo.org",
}

# Explicit Category A–F definitions required by GARUDA's trust rules
SOURCE_CATEGORY_LABELS = {
    "A": "Peer-reviewed journal or conference publication",
    "B": "Preprint / not independently peer-reviewed",
    "C": "Official government or institutional report",
    "D": "Academic repository or research record",
    "E": "General web source",
    "F": "User-generated content (excluded from evidence)",
}


def classify_source_type(url: str, domain: str, source: Optional[dict[str, Any]] = None) -> tuple[str, str, int, str]:
    """
    Return (source_type, category_A_to_F, score_delta, reason).
    Uses structured academic metadata when present before falling back to domain rules.
    """
    lower_url = (url or "").lower()
    d = (domain or "").lower()
    src = source or {}

    # Check user-generated / Wikipedia exclusions FIRST
    if d in COMMUNITY_UGC_DOMAINS or any(d.endswith("." + item) for item in COMMUNITY_UGC_DOMAINS):
        return "user_generated", "F", -35, "User-generated or social platform — excluded from academic evidence"
    if d in EXCLUDED_TERTIARY_DOMAINS or any(d.endswith("." + item) for item in EXCLUDED_TERTIARY_DOMAINS):
        return "user_generated", "F", -30, "Wikipedia/crowdsourced encyclopedia — excluded from primary evidence"

    # Guard against repository/preprint DOIs misclassified as peer-reviewed journal articles
    doi_lower = str(src.get("doi") or "").lower()
    if any(doi_lower.startswith(p) for p in ("10.1101/", "10.2139/ssrn.", "10.31219/osf.io", "10.31234/osf.io", "10.48550/arxiv.")):
        return "preprint", "B", 18, "Preprint DOI prefix — not independently peer-reviewed unless separately published"
    if doi_lower.startswith("10.5281/zenodo.") or doi_lower.startswith("10.6084/m9.figshare."):
        return "academic_repository", "D", 22, "Academic repository record (verify peer-review status independently)"

    # Prefer verified academic metadata from OpenAlex / Crossref / PubMed / Europe PMC / arXiv
    meta_type = str(src.get("source_type") or "").lower()
    meta_cat = str(src.get("source_category") or "").upper()
    if meta_cat == "B" or meta_type == "preprint" or d in PREPRINT_DOMAINS or any(d.endswith("." + item) for item in PREPRINT_DOMAINS):
        return "preprint", "B", 18, "Preprint — not independently peer-reviewed unless separately published"
    if meta_cat == "A" or meta_type == "peer_reviewed":
        return "peer_reviewed", "A", 35, "Journal or conference publication record (verify peer-review status if unconfirmed)"
    if meta_cat == "C" or meta_type == "official_report":
        return "official_report", "C", 32, "Official government or institutional report"
    if meta_cat == "D" or meta_type == "academic_repository":
        return "academic_repository", "D", 24, "Academic repository or scholarly metadata record"

    if d in OFFICIAL_INSTITUTION_DOMAINS or any(d.endswith(s) for s in GOV_SUFFIXES):
        return "official_report", "C", 35, "Official government or international institution"
    if d in PRIMARY_RESEARCH_DOMAINS or any(d.endswith("." + item) for item in PRIMARY_RESEARCH_DOMAINS):
        return "peer_reviewed", "A", 32, "Scholarly journal or research publisher domain"
    if any(d.endswith(s) for s in EDU_SUFFIXES):
        return "official_report", "C", 28, "Academic / university domain"
    if any(d == item or lower_url.startswith(f"https://{item}") for item in TECHNICAL_DOCS_DOMAINS):
        return "official_report", "C", 24, "Primary technical documentation or standards body"
    if d in REPUTABLE_NEWS_DOMAINS:
        return "general_web", "E", 16, "Established news organization (secondary web source)"
    if d in MAJOR_REFERENCE_DOMAINS:
        return "official_report", "C", 18, "Established institutional reference source (verify primary citations)"
    if d.endswith(".org"):
        return "general_web", "E", 8, "Organization domain (.org)"
    return "general_web", "E", 0, "General commercial or uncategorized web domain"


def assess_source(source: dict[str, Any]) -> dict[str, Any]:
    url = source.get("url", "")
    domain = source.get("domain") or get_root_domain(url)

    source_type, category, delta, reason = classify_source_type(url, domain, source=source)
    score = 50 + delta
    reasons = [reason]

    if url.startswith("https://"):
        score += 5
        reasons.append("HTTPS connection")
    elif url:
        score -= 5
        reasons.append("Non-HTTPS connection")

    authors = source.get("authors") or []
    author_label = source.get("author") or (", ".join(authors[:2]) + (" et al." if len(authors) > 2 else "") if authors else None)
    if author_label:
        score += 4
        reasons.append(f"Author(s) listed ({author_label[:50]})")

    if source.get("journal") or source.get("publisher"):
        score += 4
        venue = source.get("journal") or source.get("publisher")
        reasons.append(f"Venue/publisher: {str(venue)[:55]}")

    if source.get("doi") or source.get("pmid") or source.get("arxiv_id"):
        score += 5
        stable_id = source.get("doi") or source.get("pmid") or source.get("arxiv_id")
        reasons.append(f"Stable identifier present ({stable_id})")

    if source.get("published_date") or source.get("publication_year"):
        score += 3
        reasons.append(f"Publication date recorded ({source.get('published_date') or source.get('publication_year')})")

    peer_review_status = str(source.get("peer_review_status") or "unknown")
    if peer_review_status == "verified_peer_reviewed":
        score += 6
        reasons.append("Peer-review venue metadata verified")
    elif peer_review_status == "preprint_not_peer_reviewed":
        reasons.append("Preprint: NOT independently peer-reviewed")
    else:
        reasons.append("Peer-review status could not be independently confirmed from available metadata")

    retraction_status = str(source.get("retraction_status") or "unknown")
    if retraction_status == "retracted":
        score = min(score - 45, 20)
        reasons.append("WARNING: Source is flagged as RETRACTED — do not rely on findings")
    elif retraction_status == "corrected":
        score -= 5
        reasons.append("Notice: Correction/erratum exists for this publication")

    if source.get("open_access_status") == "open_access":
        reasons.append("Open-access status confirmed")

    score = max(5, min(100, score))

    if retraction_status == "retracted" or category == "F":
        rating = "low"
    elif score >= 80:
        rating = "high"
    elif score >= 60:
        rating = "medium"
    else:
        rating = "low"

    return {
        "url": url,
        "domain": domain,
        "source_type": source_type,
        "source_category": category,
        "source_category_label": SOURCE_CATEGORY_LABELS.get(category, "General web source"),
        "peer_review_status": peer_review_status,
        "retraction_status": retraction_status,
        "excluded_from_evidence": category == "F" or retraction_status == "retracted",
        "is_primary_or_authoritative": category in {"A", "C"} and retraction_status != "retracted",
        "credibility_score": score,
        "credibility_rating": rating,
        "reasons": reasons,
        "note": (
            "Metadata-based source-quality estimate only — NOT proof of truth. "
            "Being indexed in a trusted database does not guarantee every finding is reliable."
        ),
    }


def detect_outdated_information(
    source: dict[str, Any],
    max_age_days: int | None = None,
    time_sensitive: bool = False,
) -> dict[str, Any]:
    """
    Distinguish PUBLICATION/MODIFICATION dates (extracted from HTML metadata)
    from DATES MENTIONED INSIDE the article text!
    """
    settings = get_settings()
    if max_age_days is None:
        max_age_days = settings.max_age_days_current_events if time_sensitive else settings.max_age_days_evergreen

    today = datetime.now().date()
    pub_raw = source.get("published_date")
    mod_raw = source.get("modified_date")
    date_source = source.get("date_source")

    # Collect years mentioned inside body text separately for transparency.
    body_years = sorted(extract_years(source.get("content", "")))[-6:]

    # Prefer modified_date if it is newer than published_date, else published_date.
    chosen_raw = mod_raw or pub_raw
    if not chosen_raw and source.get("publication_year"):
        chosen_raw = str(source["publication_year"])
    chosen_kind = "modified_date" if mod_raw else ("published_date" if (pub_raw or source.get("publication_year")) else None)

    if not chosen_raw:
        # Notice: we DO NOT pretend a body mention like "2015-03-01" is the publication date!
        return {
            "url": source.get("url", ""),
            "status": "date_unknown",
            "published_date": None,
            "modified_date": None,
            "date_source": None,
            "detected_date": None,
            "years_mentioned_in_text": body_years,
            "note": (
                "No reliable publication metadata date found. "
                "Years mentioned in body text are listed separately and NOT treated as publication dates."
            ),
        }

    found_date = None
    raw_str = str(chosen_raw).strip()
    if re.match(r"^\d{4}-\d{2}-\d{2}", raw_str):
        try:
            found_date = datetime.strptime(raw_str[:10], "%Y-%m-%d").date()
        except ValueError:
            found_date = None
    elif re.match(r"^\d{4}-\d{2}$", raw_str):
        try:
            found_date = datetime.strptime(raw_str + "-01", "%Y-%m-%d").date()
        except ValueError:
            found_date = None
    elif re.match(r"^\d{4}$", raw_str):
        try:
            found_date = datetime(int(raw_str), 7, 1).date()
        except ValueError:
            found_date = None

    if found_date is None:
        return {
            "url": source.get("url", ""),
            "status": "date_unknown",
            "published_date": pub_raw,
            "modified_date": mod_raw,
            "date_source": date_source,
            "detected_date": None,
            "years_mentioned_in_text": body_years,
            "note": "Metadata date could not be parsed cleanly.",
        }

    age_days = (today - found_date).days
    if age_days < -1:
        status = "invalid_future_date"
    elif age_days > max_age_days:
        status = "possibly_outdated"
    else:
        status = "recent_enough"

    return {
        "url": source.get("url", ""),
        "status": status,
        "published_date": pub_raw,
        "modified_date": mod_raw,
        "effective_date_type": chosen_kind,
        "date_source": date_source,
        "detected_date": found_date.isoformat(),
        "age_days": age_days,
        "threshold_days": max_age_days,
        "years_mentioned_in_text": body_years,
        "note": (
            f"Based on page metadata ({date_source or chosen_kind}), not dates mentioned inside article body."
        ),
    }


def analyse_sources(
    sources: list[dict[str, Any]],
    time_sensitive: bool = False,
    question: str = "",
    scope_summary: str = "",
    use_llm: bool = False,
    tracker: Optional[LLMUsageTracker] = None,
) -> dict[str, Any]:
    """
    Hybrid source quality & freshness analysis:
    - Deterministic Python checks: domain tier, HTTPS, author, publication metadata vs body years.
    - Optional batched free-LLM review: primary vs aggregator/copycat clues, bias, citation quality, body-level outdated signals.
    """
    results = []
    domains = set()
    authoritative_count = 0
    outdated_count = 0

    for source in sources:
        cred = assess_source(source)
        fresh = detect_outdated_information(source, time_sensitive=time_sensitive)

        # Attach directly to source object for downstream agents & citations.
        source["domain"] = cred["domain"]
        source["credibility"] = cred
        source["freshness"] = fresh
        source["source_type"] = cred["source_type"]
        source["source_category"] = cred["source_category"]

        domains.add(cred["domain"])
        if cred["is_primary_or_authoritative"]:
            authoritative_count += 1
        if fresh["status"] == "possibly_outdated":
            outdated_count += 1

        results.append({
            "title": source.get("title", "Unknown"),
            "url": source.get("url", ""),
            "domain": cred["domain"],
            "credibility": cred,
            "freshness": fresh,
        })

    analysis_mode = "heuristic_fallback"
    if use_llm and sources:
        packets = []
        for idx, source in enumerate(sources[:8], 1):
            cred = source.get("credibility") or {}
            fresh = source.get("freshness") or {}
            excerpt = (source.get("content") or "")[:650].replace("\n", " ")
            packets.append(
                f"{idx}. [{source.get('source_id', f'S{idx}')}] {source.get('title', 'Unknown')}\n"
                f"   Domain: {cred.get('domain')} | Rule type: {cred.get('source_type')} | Score: {cred.get('credibility_score')}\n"
                f"   Pub date: {fresh.get('published_date') or 'unknown'} | Body years: {fresh.get('years_mentioned_in_text') or []}\n"
                f"   Excerpt: {excerpt}"
            )
        prompt = (
            f"Research Question: {question or 'General source credibility review'}\n"
            + (f"Intended Scope: {scope_summary}\n" if scope_summary else "")
            + "\nAssess source credibility using domain, originality, attribution, bias, and freshness signals.\n"
            "Identify whether each source is likely a PRIMARY source, an AGGREGATOR/SECONDARY summary repeating another source, "
            "or promotional/low-reliability content.\n"
            "Be conservative: do NOT assume a source is accurate without evidence.\n\n"
            + "\n\n".join(packets)
            + "\n\nReturn ONLY valid JSON:\n"
            '{"assessments": [{"index": 1, "originality": "primary | secondary_with_citations | aggregator_or_repost | promotional_or_uncertain", "bias_or_freshness_note": "short note", "cited_origin": "original body/source named if any, else empty string", "quality_adjustment": 0}]}'
        )
        llm_res = generate_json(
            prompt=prompt,
            system_prompt="You are GARUDA's Source Quality Agent. Combine evidence signals cautiously; never treat confidence as proof. Return strict JSON.",
            temperature=0.1,
            max_tokens=700,
            tracker=tracker,
            stage="source_quality",
        )
        if llm_res.ok and isinstance(llm_res.data, dict):
            analysis_mode = f"llm ({llm_res.provider}:{llm_res.model})"
            by_idx = {
                a["index"]: a for a in (llm_res.data.get("assessments") or [])
                if isinstance(a, dict) and isinstance(a.get("index"), int)
            }
            for idx, (source, res_entry) in enumerate(zip(sources, results), 1):
                item = by_idx.get(idx)
                if not item:
                    continue
                cred = source["credibility"]
                orig = str(item.get("originality") or "").strip().lower()
                if orig in {"primary", "secondary_with_citations", "aggregator_or_repost", "promotional_or_uncertain"}:
                    cred["originality"] = orig
                cited_origin = str(item.get("cited_origin") or "").strip()[:120]
                if cited_origin:
                    cred["cited_origin"] = cited_origin
                note = str(item.get("bias_or_freshness_note") or "").strip()[:200]
                if note:
                    cred["llm_review_note"] = note
                    cred["reasons"].append(f"LLM review: {note}")
                try:
                    adj = max(-15, min(10, int(item.get("quality_adjustment") or 0)))
                except (TypeError, ValueError):
                    adj = 0
                new_score = max(10, min(100, int(cred["credibility_score"]) + adj))
                cred["credibility_score"] = new_score
                cred["credibility_rating"] = "high" if new_score >= 80 else ("medium" if new_score >= 60 else "low")
                cred["note"] = f"Hybrid domain/metadata + {analysis_mode} estimate — not proof of factual accuracy."
                res_entry["credibility"] = cred

    return {
        "total_sources_analysed": len(results),
        "independent_domains": len(domains),
        "authoritative_sources": authoritative_count,
        "possibly_outdated_sources": outdated_count,
        "analysis_mode": analysis_mode,
        "results": results,
    }
