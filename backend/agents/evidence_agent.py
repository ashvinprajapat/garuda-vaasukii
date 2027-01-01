import re
from typing import Any, Optional

from backend.services.config import get_settings
from backend.services.llm_service import LLMUsageTracker, generate_json, sanitize_untrusted_text
from backend.services.url_utils import (
    content_tokens,
    detect_query_scope,
    evaluate_claim_scope,
    get_independence_key,
    get_root_domain,
)

NOISE_PATTERNS = [
    "skip to main content", "accept all cookies", "privacy policy",
    "terms of use", "cookie settings", "sign up for", "subscribe to",
    "follow us on", "share this page", "read more", "back to top",
    "all rights reserved", "javascript is disabled", "click here",
    "photo credit", "image credit", "advertisement", "table of contents",
    "correspondence:", "corresponding author", "author affiliations",
    "competing interests", "conflict of interest", "funding statement",
    "creative commons", "cc-by", "license:", "manuscript received",
    "accepted for publication", "published online",
]

PDF_HEADER_NOISE_RE = re.compile(
    r"(?:^\d+\s+original\s+article\b|^\s*key\s*words?\s*:|\b(?:ph\.?d\.?|m\.?d\.?|msc|mbbs)\b.*,|\b[\w.+-]+@[\w-]+\.[\w.-]+\b|\bissn\s*[:\d-]|\borcid\b)",
    re.IGNORECASE,
)

DATE_ONLY_PATTERN = re.compile(
    r"^(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+\d{1,2},?\s+\d{4}$",
    re.IGNORECASE,
)

HEDGE_WORDS = (
    "may ", "might ", "could ", "suggests", "suggest ", "possibly", "likely",
    "unlikely", "estimated", "approximately", "appears to", "according to some",
    "believed to", "potentially", "unclear", "preliminary",
)

INTERPRETATION_WORDS = (
    "should ", "must ", "ought", "best ", "worst ", "arguably", "in our view",
    "opinion", "experts argue", "critics say", "supporters argue", "important to",
    "recommend", "believe", "think ",
)

STATISTIC_PATTERN = re.compile(
    r"(?:\b\d+(?:\.\d+)?\s*%|\b\d+(?:\.\d+)?\s*(?:percent|cgpa|billion|million|thousand|km|kg|mg|gw|mw|degrees|years|patients|participants|cases)\b)",
    re.I,
)


def clean_sentence(text: str) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    text = re.sub(
        r"^(?:posted|published|updated|last updated):?\s*"
        r"(?:\d{1,2}\s+[A-Za-z]+\s+\d{4}|[A-Za-z]+\s+\d{1,2},?\s+\d{4})\s*[-|:]?\s*",
        "",
        text,
        flags=re.IGNORECASE,
    )
    # Strip structured-abstract section labels so prose reads naturally.
    text = re.sub(
        r"^(?:design\s*/\s*methodology\s*/\s*approach|research\s+limitations\s*/\s*implications|"
        r"practical\s+implications|social\s+implications|originality\s*/\s*value|"
        r"purpose|background|objective(?:s)?|aim(?:s)?|method(?:s|ology)?|"
        r"materials?\s+and\s+methods?|finding(?:s)?|result(?:s)?|"
        r"discussion|conclusion(?:s)?|implications?|significance|context|"
        r"introduction|abstract)\s*[:\-]?\s+",
        "",
        text,
        flags=re.IGNORECASE,
    )
    # Also remove trailing/embedded boilerplate headings occasionally glued by APIs.
    text = re.sub(
        r"\s+(?:Design/methodology/approach|Originality/value|Practical implications|"
        r"Research limitations/implications|Social implications)\s*$",
        "",
        text,
        flags=re.IGNORECASE,
    )
    return re.sub(r"\s+", " ", text).strip(" -|:")


def is_valid_evidence(sentence: str) -> bool:
    words = sentence.split()
    lower_text = sentence.lower()

    if len(words) < 8 or len(words) > 75:
        return False
    if len(sentence) > 520:
        return False
    if any(pattern in lower_text for pattern in NOISE_PATTERNS):
        return False
    if PDF_HEADER_NOISE_RE.search(sentence):
        return False
    if re.search(r"(?:^|\s)\d\s*,\s*\d(?:\s|$)", sentence) and ("university" in lower_text or "department" in lower_text or "institute" in lower_text):
        return False
    if not re.search(r"[a-zA-Z]{3,}", sentence):
        return False
    if lower_text.count("http") >= 2:
        return False
    if DATE_ONLY_PATTERN.fullmatch(sentence):
        return False
    if sentence.endswith(("?", ":")):
        return False
    return True


def normalize_claim(text: str) -> str:
    text = (text or "").lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def split_into_sentences(block: str) -> list[str]:
    block = re.sub(r"\s+", " ", block or "").strip()
    if not block:
        return []
    return re.split(r'(?<=[.!?])\s+(?=[A-Z0-9"\'])', block)


def classify_claim_type(sentence: str) -> str:
    lower = sentence.lower()
    if any(w in lower for w in HEDGE_WORDS):
        return "uncertain_or_hedged"
    if any(w in lower for w in INTERPRETATION_WORDS):
        return "interpretation"
    if STATISTIC_PATTERN.search(sentence):
        return "statistic"
    return "factual_statement"


def _score_sentence(
    sentence: str,
    query_tokens: set[str],
    section: str = "",
    scope: Optional[dict[str, object]] = None,
) -> float:
    s_tokens = content_tokens(f"{section} {sentence}", use_stemming=True)
    if not s_tokens:
        return 0.0
    overlap = len(s_tokens & query_tokens) / max(1, len(query_tokens)) if query_tokens else 0.0
    score = overlap * 2.5
    if STATISTIC_PATTERN.search(sentence):
        score += 0.65
    lower = sentence.lower()
    if any(k in lower for k in ("study", "found", "reported", "according", "data", "evidence", "approved", "showed", "research")):
        score += 0.4
    if 10 <= len(sentence.split()) <= 42:
        score += 0.25

    if scope and scope.get("is_admission_query"):
        if any(k in lower for k in ("eligibility", "eligible", "minimum", "aggregate", "class xii", "class 12", "10+2", "provisional", "relaxation", "entrance", "qualifying")):
            score += 0.55
        in_scope, _, is_target = evaluate_claim_scope(sentence, section, scope)
        if is_target:
            score += 1.4
        if not in_scope:
            score -= 1.8
    return score


def _heuristic_extract(sources: list[dict[str, Any]], question: str, max_per_source: int) -> list[dict[str, Any]]:
    query_tokens = content_tokens(question, use_stemming=True) if question else set()
    scope = detect_query_scope(question) if question else {}
    claims: list[dict[str, Any]] = []
    seen_per_source: set[tuple[str, str]] = set()
    claim_counter = 1

    # When a single source has structured criteria/admission rules, allow slightly more claims
    # so key requirements aren't dropped behind generic policies.
    effective_max = max(max_per_source, 8) if scope.get("is_admission_query") else max_per_source

    for src_idx, source in enumerate(sources, 1):
        source_id = source.get("source_id") or f"S{src_idx}"
        content = source.get("content", "")
        title = source.get("title", "Unknown Source")
        url = source.get("url", "")
        domain = source.get("domain") or get_root_domain(url)
        if not content:
            continue

        block_sections = source.get("block_sections")
        if block_sections:
            entries = [
                (str(item.get("section") or ""), str(item.get("text") or ""))
                for item in block_sections if isinstance(item, dict)
            ]
        else:
            entries = [("", b) for b in (source.get("content_blocks") or [content]) if isinstance(b, str)]

        candidates: list[tuple[float, str, str]] = []

        for section, block in entries:
            if not block:
                continue
            for raw_sentence in split_into_sentences(block):
                sentence = clean_sentence(raw_sentence)
                if not is_valid_evidence(sentence):
                    continue
                norm = normalize_claim(sentence)
                key = (url.lower(), norm)
                if key in seen_per_source:
                    continue
                seen_per_source.add(key)
                candidates.append((_score_sentence(sentence, query_tokens, section=section, scope=scope), section, sentence))

        candidates.sort(key=lambda item: item[0], reverse=True)
        selected = candidates[:effective_max]

        for score, section, sentence in selected:
            claims.append({
                "claim_id": f"C{claim_counter}",
                "claim": sentence,
                "supporting_excerpt": sentence,
                "supporting_passage": sentence,
                "section": section,
                "claim_type": classify_claim_type(sentence),
                "source_id": source_id,
                "source_title": title,
                "source_url": url,
                "source_domain": domain,
                "source_type": source.get("source_type", "general_web"),
                "source_category": source.get("source_category", "E"),
                "doi": source.get("doi"),
                "pmid": source.get("pmid"),
                "arxiv_id": source.get("arxiv_id"),
                "openalex_id": source.get("openalex_id"),
                "provider": source.get("provider"),
                "providers": source.get("providers") or [],
                "journal": source.get("journal"),
                "publisher": source.get("publisher"),
                "authors": source.get("authors") or [],
                "publication_year": source.get("publication_year"),
                "content_access": source.get("content_access", "metadata_only"),
                "independence_key": get_independence_key(source),
                "credibility_score": (source.get("credibility") or {}).get("credibility_score"),
                "published_date": source.get("published_date"),
                "discovery_role": source.get("discovery_role", "primary"),
                "relevance_score": round(score, 3),
                "evidence_status": "pending_verification",
                "extraction_method": "heuristic_sentence_scoring",
            })
            claim_counter += 1

    return claims


def _excerpt_is_grounded(excerpt: str, source_content: str) -> bool:
    """Deterministic anti-hallucination guard: confirm key words of an LLM excerpt appear in the source."""
    ex_tokens = content_tokens(excerpt, use_stemming=True)
    if not ex_tokens:
        return False
    src_tokens = content_tokens(source_content, use_stemming=True)
    if not src_tokens:
        return False
    overlap = len(ex_tokens & src_tokens) / len(ex_tokens)
    return overlap >= 0.65


def _format_source_for_llm(source: dict[str, Any], max_chars: int = 3200) -> str:
    """Preserve section headings inline so multi-programme pages keep exact context."""
    block_sections = source.get("block_sections")
    if block_sections:
        parts = []
        last_sec = None
        total = 0
        for item in block_sections:
            if not isinstance(item, dict):
                continue
            sec = str(item.get("section") or "").strip()
            txt = str(item.get("text") or "").strip()
            if not txt:
                continue
            piece = f"\n[SECTION: {sec}] {txt}" if sec and sec != last_sec else f"\n{txt}"
            if sec:
                last_sec = sec
            if total + len(piece) > max_chars:
                break
            parts.append(piece)
            total += len(piece)
        if parts:
            return "".join(parts).strip()
    return (source.get("content") or "")[:max_chars].replace("\n", " ")


def extract_evidence(
    sources: list[dict[str, Any]],
    question: str = "",
    use_llm: bool = True,
    tracker: Optional[LLMUsageTracker] = None,
    scope_summary: str = "",
    excluded_scope: Optional[list[str]] = None,
) -> dict[str, Any]:
    """
    Extract traceable factual claims from relevant sources.
    Uses a single batched free-LLM call (strictly grounded to real source IDs & excerpts)
    with a scored factual-sentence fallback capped per source.
    """
    if not sources:
        return {
            "total_claims": 0,
            "analysis_mode": "none",
            "claims": [],
        }

    # Ensure every source has a stable short ID (S1, S2, ...)
    for idx, source in enumerate(sources, 1):
        source.setdefault("source_id", f"S{idx}")

    settings = get_settings()
    max_per_source = settings.max_claims_per_source
    heuristic_claims = _heuristic_extract(sources, question, max_per_source=max_per_source)

    if not use_llm:
        return {
            "total_claims": len(heuristic_claims),
            "analysis_mode": "heuristic_fallback",
            "claims": heuristic_claims,
        }

    # Pack up to 6 sources with section headings preserved so LLM stays within free-tier budgets.
    source_map = {s["source_id"]: s for s in sources}
    source_packets = []
    for source in sources[:6]:
        sid = source["source_id"]
        excerpt = sanitize_untrusted_text(_format_source_for_llm(source, max_chars=3200), max_chars=3200)
        access_tag = source.get("content_access", "metadata_only")
        source_packets.append(
            f"[{sid}] {source.get('title', 'Unknown')} ({source.get('domain', '')}, published: {source.get('published_date') or 'unknown'}, access: {access_tag})\n"
            f"TEXT: {excerpt}"
        )

    scope_line = f"Intended Scope: {scope_summary}\n" if scope_summary else ""
    excl_line = f"Excluded/Unrelated Scope (SKIP these unless directly required): {', '.join(excluded_scope)}\n" if excluded_scope else ""

    prompt = (
        f"Research Question: {question or 'Extract key factual claims'}\n"
        f"{scope_line}{excl_line}\n"
        "Extract concrete, meaningful standalone claims directly supported by the source texts below.\n"
        "Rules:\n"
        "- Understand meaning and [SECTION: ...] context — do NOT mix up different programmes/degrees/sections.\n"
        "- Skip headings, navigation text, generic marketing, ads, and sidebar fee lists.\n"
        "- NEVER invent facts not present in the source text.\n"
        "- Every claim MUST reference a valid source_id from the list.\n"
        "- Include a short exact supporting_excerpt copied from that source's TEXT.\n"
        "- Label claim_type as one of: factual_statement, statistic, interpretation, assumption, uncertain_or_hedged.\n"
        "- Extract 2 to 5 highest-value claims per source (max 20 total).\n\n"
        + "\n\n".join(source_packets)
        + "\n\nReturn ONLY valid JSON:\n"
        '{"claims": [{"source_id": "S1", "section": "section heading or empty", "claim": "...", "supporting_excerpt": "...", "claim_type": "factual_statement"}]}'
    )

    llm_res = generate_json(
        prompt=prompt,
        system_prompt="You are GARUDA's Evidence Extraction Agent. Extract only meaningful, scope-relevant claims directly traceable to the provided excerpts. Return strict JSON.",
        temperature=0.1,
        max_tokens=1600,
        tracker=tracker,
        stage="evidence_extraction",
    )

    if llm_res.ok and isinstance(llm_res.data, dict):
        llm_claims = []
        raw_items = llm_res.data.get("claims") or []
        counter = 1
        rejected_ungrounded = 0

        for item in raw_items:
            if not isinstance(item, dict):
                continue
            sid = str(item.get("source_id") or "").strip().upper()
            src = source_map.get(sid)
            claim_text = clean_sentence(str(item.get("claim") or ""))
            excerpt = clean_sentence(str(item.get("supporting_excerpt") or claim_text))

            if not src or len(claim_text.split()) < 5:
                continue

            # Deterministic Python check: reject fabricated excerpts not supported by source text!
            if not _excerpt_is_grounded(excerpt, src.get("content", "")):
                rejected_ungrounded += 1
                continue

            ctype = str(item.get("claim_type") or "factual_statement").strip().lower()
            if ctype not in {"factual_statement", "statistic", "interpretation", "assumption", "uncertain_or_hedged"}:
                ctype = classify_claim_type(claim_text)

            llm_claims.append({
                "claim_id": f"C{counter}",
                "claim": claim_text,
                "supporting_excerpt": excerpt[:400],
                "supporting_passage": excerpt[:400],
                "section": str(item.get("section") or "").strip()[:120],
                "claim_type": ctype,
                "source_id": sid,
                "source_title": src.get("title", "Unknown Source"),
                "source_url": src.get("url", ""),
                "source_domain": src.get("domain") or get_root_domain(src.get("url", "")),
                "source_type": src.get("source_type", "general_web"),
                "source_category": src.get("source_category", "E"),
                "doi": src.get("doi"),
                "pmid": src.get("pmid"),
                "arxiv_id": src.get("arxiv_id"),
                "openalex_id": src.get("openalex_id"),
                "provider": src.get("provider"),
                "providers": src.get("providers") or [],
                "journal": src.get("journal"),
                "publisher": src.get("publisher"),
                "authors": src.get("authors") or [],
                "publication_year": src.get("publication_year"),
                "content_access": src.get("content_access", "metadata_only"),
                "independence_key": get_independence_key(src),
                "credibility_score": (src.get("credibility") or {}).get("credibility_score"),
                "published_date": src.get("published_date"),
                "discovery_role": src.get("discovery_role", "primary"),
                "evidence_status": "pending_verification",
                "extraction_method": f"llm ({llm_res.provider}:{llm_res.model})",
            })
            counter += 1

        if llm_claims:
            return {
                "total_claims": len(llm_claims),
                "rejected_ungrounded_claims": rejected_ungrounded,
                "analysis_mode": f"llm ({llm_res.provider}:{llm_res.model})",
                "claims": llm_claims,
            }

    return {
        "total_claims": len(heuristic_claims),
        "rejected_ungrounded_claims": 0,
        "analysis_mode": "heuristic_fallback",
        "claims": heuristic_claims,
    }
