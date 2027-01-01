import re
from datetime import datetime
from typing import Any, Optional

from backend.services.llm_service import LLMUsageTracker, generate_text
from backend.services.url_utils import detect_query_scope, evaluate_claim_scope


def _sanitize_citations(markdown_text: str, valid_source_ids: set[str]) -> tuple[str, list[str]]:
    """
    Anti-hallucination citation guard:
    Ensure every [S#] marker in an LLM-generated report points to a REAL fetched source.
    Any fabricated [S99] citation is stripped and recorded as a warning.
    """
    removed = []

    def repl(match: re.Match) -> str:
        sid = match.group(1).upper()
        if sid in valid_source_ids:
            return f"[{sid}]"
        removed.append(sid)
        return ""

    cleaned = re.sub(r"\[(S\d+)\]", repl, markdown_text)
    return cleaned, sorted(set(removed))


def _build_citation_list(sources: list[dict[str, Any]]) -> list[dict[str, Any]]:
    citations = []
    for idx, src in enumerate(sources, 1):
        sid = src.get("source_id") or f"S{idx}"
        cred = src.get("credibility") or {}
        fresh = src.get("freshness") or {}
        citations.append({
            "source_id": sid,
            "title": src.get("title", "Untitled Source"),
            "url": src.get("url", ""),
            "domain": src.get("domain", ""),
            "provider": src.get("provider"),
            "providers": src.get("providers") or ([src.get("provider")] if src.get("provider") else []),
            "doi": src.get("doi"),
            "pmid": src.get("pmid"),
            "arxiv_id": src.get("arxiv_id"),
            "journal": src.get("journal"),
            "open_access_status": src.get("open_access_status", "unknown"),
            "content_access": src.get("content_access", "metadata_only"),
            "source_type": src.get("source_type", "general_web"),
            "source_category": cred.get("source_category") or src.get("source_category", "E"),
            "peer_review_status": cred.get("peer_review_status") or src.get("peer_review_status", "unknown"),
            "retraction_status": cred.get("retraction_status") or src.get("retraction_status", "unknown"),
            "credibility_score": cred.get("credibility_score"),
            "credibility_rating": cred.get("credibility_rating", "unknown"),
            "published_date": src.get("published_date"),
            "publication_year": src.get("publication_year"),
            "freshness_status": fresh.get("status", "date_unknown"),
            "author": src.get("author"),
            "authors": src.get("authors") or [],
            "publisher": src.get("publisher"),
        })
    return citations


def _ensure_period(text: str) -> str:
    t = (text or "").strip()
    if not t:
        return ""
    return t if t[-1] in ".!?" else t + "."


def _to_prose_clause(text: str, strip_leading_however: bool = False) -> str:
    """Lightly normalize sentence casing/fragments for smooth paragraph synthesis without altering meaning."""
    t = re.sub(r"\s+", " ", (text or "").strip())
    if not t:
        return ""
    if strip_leading_however and re.match(r"^however,\s+", t, re.I):
        t = re.sub(r"^however,\s+", "", t, flags=re.I)
        t = t[0].upper() + t[1:] if t else t
    # Replace bare fragments like "An aggregate of 60% marks..." with a natural lead-in only when clearly fragment-like.
    if re.match(r"^(?:an?\s+aggregate|minimum\s+\d|at\s+least\s+\d)", t, re.I) and not re.search(r"\b(?:is|are|must|will|may|requires?|should|can)\b", t, re.I):
        t = f"Candidates are generally expected to have {t[0].lower() + t[1:]}"
    return _ensure_period(t)


def _strip_abstract_labels(text: str) -> str:
    """Clean structured-abstract labels like 'Purpose', 'Design/methodology/approach', 'RESULTS:'."""
    t = re.sub(r"\s+", " ", (text or "").strip())
    t = re.sub(
        r"\b(?:Design\s*/\s*methodology\s*/\s*approach|Research\s+limitations\s*/\s*implications|"
        r"Practical\s+implications|Social\s+implications|Originality\s*/\s*value)\s*[:\-]?\s*",
        " ",
        t,
        flags=re.IGNORECASE,
    )
    t = re.sub(
        r"^(?:Purpose|Background|Objective(?:s)?|Aim(?:s)?|Method(?:s|ology)?|"
        r"Finding(?:s)?|Result(?:s)?|Discussion|Conclusion(?:s)?|Abstract)\s*[:\-]?\s*",
        "",
        t,
        flags=re.IGNORECASE,
    )
    return re.sub(r"\s+", " ", t).strip()


def _select_diverse_claims(claims: list[dict[str, Any]], max_items: int) -> list[dict[str, Any]]:
    """Select high-value claims round-robin across distinct sources so synthesis covers the whole corpus."""
    by_source: dict[str, list[dict[str, Any]]] = {}
    order: list[str] = []
    for c in claims:
        sid = str(c.get("source_id") or c.get("source_domain") or "unknown")
        if sid not in by_source:
            by_source[sid] = []
            order.append(sid)
        by_source[sid].append(c)

    picked: list[dict[str, Any]] = []
    round_idx = 0
    while len(picked) < max_items:
        added_any = False
        for sid in order:
            bucket = by_source[sid]
            if round_idx < len(bucket):
                picked.append(bucket[round_idx])
                added_any = True
                if len(picked) >= max_items:
                    break
        if not added_any:
            break
        round_idx += 1
    return picked


def _safe_table_cell(text: str, max_len: int = 160) -> str:
    cleaned = _strip_abstract_labels(text or "").replace("|", "/").replace("\n", " ").strip()
    if len(cleaned) > max_len:
        return cleaned[: max_len - 1].rstrip() + "…"
    return cleaned or "—"


def _format_apa_citation(c: dict[str, Any]) -> str:
    authors = c.get("authors") or []
    if authors:
        auth_str = ", ".join(authors[:4]) + (" et al." if len(authors) > 4 else "")
    elif c.get("author"):
        auth_str = str(c["author"])
    else:
        auth_str = "Unknown author(s)"
    year = c.get("publication_year") or (str(c.get("published_date") or "")[:4] or "n.d.")
    venue = c.get("journal") or c.get("publisher") or c.get("domain") or "Repository"
    prov = ", ".join(c.get("providers") or []) or c.get("domain", "")
    doi_part = f" | DOI: [{c['doi']}](https://doi.org/{c['doi']})" if c.get("doi") else ""
    pmid_part = f" | PMID: `{c['pmid']}`" if c.get("pmid") and not c.get("doi") else ""
    arxiv_part = f" | arXiv: `{c['arxiv_id']}`" if c.get("arxiv_id") and not c.get("doi") else ""
    access = c.get("content_access", "metadata_only").replace("_", " ")
    cat = c.get("source_category", "E")
    pr = str(c.get("peer_review_status") or "unknown").replace("_", " ")
    return (
        f"- **[{c['source_id']}]** {auth_str} ({year}). [{c['title']}]({c['url']}). "
        f"*{venue}*. Source DB: `{prov}`{doi_part}{pmid_part}{arxiv_part} "
        f"| Category `{cat}` | Peer review: `{pr}` | Quality est.: **{c['credibility_score']}/100** "
        f"| Access: `{access}`"
    )


def _build_study_matrix_md(sources: list[dict[str, Any]], verified_claims: list[dict[str, Any]]) -> list[str]:
    if not sources:
        return []
    top_claim_by_sid: dict[str, str] = {}
    for c in verified_claims:
        sid = str(c.get("source_id") or "")
        if sid and sid not in top_claim_by_sid:
            top_claim_by_sid[sid] = _safe_table_cell(c.get("claim", ""), max_len=145)

    rows = [
        "| ID | Study & Year | Authors | Venue / DB | Type & Access | Key Extracted Finding |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for s in sources:
        sid = s.get("source_id") or "—"
        yr = s.get("publication_year") or (str(s.get("published_date") or "")[:4] or "n.d.")
        title = _safe_table_cell(s.get("title", "Untitled"), max_len=85)
        authors_list = s.get("authors") or []
        auth_txt = (authors_list[0].split()[-1] + (" et al." if len(authors_list) > 1 else "")) if authors_list else (s.get("author") or "—")
        auth_txt = _safe_table_cell(auth_txt, max_len=35)
        venue = _safe_table_cell(s.get("journal") or s.get("publisher") or s.get("domain") or "—", max_len=45)
        provs = ", ".join(s.get("providers") or []) or "web"
        cat = s.get("source_category") or "E"
        acc = (s.get("content_access") or "metadata_only").replace("_", " ")
        role = " (counter-ev.)" if s.get("discovery_role") == "counter_evidence" else ""
        finding = top_claim_by_sid.get(sid) or _safe_table_cell(s.get("abstract") or s.get("excerpt") or "No abstract", max_len=145)
        rows.append(
            f"| **[{sid}]** | {title} ({yr}){role} | {auth_txt} | {venue} (`{provs}`) | Cat `{cat}` · {acc} | {finding} |"
        )
    return rows


def _format_cited_sentence(claim: dict[str, Any], strip_leading_however: bool = False) -> str:
    sid = claim.get("source_id", "")
    marker = f" [{sid}]" if sid else ""
    text = _to_prose_clause(claim.get("claim", ""), strip_leading_however=strip_leading_however)
    if not text:
        return ""
    if claim.get("status") == "uncertain":
        return f"One source notes tentatively: {text}{marker}"
    return f"{text}{marker}"


def _is_directory_ad_noise(text: str) -> bool:
    """Filter out aggregator sidebar 'similar college fee' cards unrelated to admission criteria."""
    low = (text or "").lower()
    if "annual fee" in low and ("₹" in text or "rs." in low or "inr" in low):
        return True
    if low.startswith("below, we have explained"):
        return True
    return False


def _build_deterministic_overall_answer(
    question: str,
    verified_claims: list[dict[str, Any]],
    sources: list[dict[str, Any]],
    verification: dict[str, Any],
    contradictions: dict[str, Any],
    citations: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Build a polished, question-focused Overall Answer directly from in-scope
    extracted evidence WITHOUT inventing facts or hardcoding any topic.
    """
    scope = detect_query_scope(question)
    is_admission = bool(scope.get("is_admission_query"))
    assume_ug_btech = bool(scope.get("assume_ug_btech"))

    in_scope_claims: list[dict[str, Any]] = []
    excluded_claims: list[dict[str, Any]] = []
    excluded_group_labels: set[str] = set()
    ambiguous_unlabelled: list[dict[str, Any]] = []

    for claim in verified_claims:
        text = claim.get("claim", "")
        if _is_directory_ad_noise(text):
            continue
        section = claim.get("section", "")
        in_scope, reasons, is_target = evaluate_claim_scope(text, section, scope)
        if not in_scope:
            excluded_claims.append(claim)
            excluded_group_labels.update(reasons)
            continue
        item = {**claim, "_is_target": is_target}
        in_scope_claims.append(item)

    # Generic disambiguation for multi-programme eligibility pages:
    # If an engineering/UG query has an explicit PCM/B.Tech rule AND another unlabelled
    # generic "English and three subjects of choice" rule with no programme name,
    # keep the unlabelled rule as a clarification instead of mixing it as the main criterion.
    if assume_ug_btech:
        has_explicit_pcm_or_btech = any(c.get("_is_target") for c in in_scope_claims)
        if has_explicit_pcm_or_btech:
            primary_claims = []
            for c in in_scope_claims:
                txt_l = c.get("claim", "").lower()
                is_generic_three_subjects = (
                    not c.get("_is_target")
                    and ("three subjects" in txt_l or "any stream" in txt_l or "of their choice" in txt_l)
                )
                if is_generic_three_subjects:
                    ambiguous_unlabelled.append(c)
                else:
                    primary_claims.append(c)
            in_scope_claims = primary_claims

    unique_domains = sorted({c.get("source_domain") for c in in_scope_claims if c.get("source_domain")})
    source_count = len(sources)
    important_notes: list[str] = []
    answer_lines: list[str] = []

    if assume_ug_btech:
        scope_note = "Interpreted as the **undergraduate (B.Tech CSE)** programme based on your query."
    else:
        scope_note = ""

    if not in_scope_claims:
        answer_lines.append(
            f"Based on the available retrieved sources, GARUDA could not establish a direct, "
            f"in-scope answer to **\"{question}\"**."
        )
        important_notes.append(
            "No extracted claims directly matched the requested programme/topic scope after filtering unrelated content."
        )
        if excluded_claims:
            important_notes.append(
                f"Excluded **{len(excluded_claims)}** claim(s) covering unrelated programme levels/categories "
                f"({', '.join(sorted(excluded_group_labels))})."
            )
        return {
            "markdown": "\n".join(answer_lines),
            "important_notes": important_notes,
            "scope_note": scope_note,
            "excluded_count": len(excluded_claims),
            "excluded_groups": sorted(excluded_group_labels),
            "in_scope_claim_count": 0,
            "mode": "heuristic_fallback",
        }

    # Separate thematic buckets dynamically based on query type
    if is_admission:
        qual_claims: list[dict[str, Any]] = []
        extra_conditions: list[dict[str, Any]] = []
        exceptions_claims: list[dict[str, Any]] = []

        for c in in_scope_claims:
            low = c.get("claim", "").lower()
            is_intl = bool(re.search(r"\b(?:foreign\s+nationals?|pio|nri|non-resident\s+indian)\b", low))
            is_continuation = low.startswith(("in case they", "if they don", "for such candidates"))
            is_exception = any(k in low for k in (
                "relaxation", "sc/st", "obc", "ews", "differently-abled", "provisional",
                "appearing for", "exception", "however,", "subject to", "adjustment",
            ))
            is_qualification = any(k in low for k in (
                "aggregate", "percentage", "%", "cgpa", "class xii", "class 12", "10+2",
                "mathematics", "physics", "chemistry", "recognized", "board",
                "qualifying", "minimum",
            ))
            if is_intl and not scope.get("wants_intl"):
                exceptions_claims.append(c)
            elif is_continuation or is_exception:
                exceptions_claims.append(c)
            elif is_qualification:
                qual_claims.append(c)
            else:
                extra_conditions.append(c)

        # Put target-explicit & authoritative claims first inside each bucket
        qual_claims.sort(key=lambda c: (not c.get("_is_target"), not c.get("is_authoritative_source", False), c.get("status") != "supported_multi_source"))
        extra_conditions.sort(key=lambda c: (not c.get("_is_target"), not c.get("is_authoritative_source", False), c.get("status") != "supported_multi_source"))

        # Lead paragraph: direct, readable answer synthesized ONLY from top relevant claims
        lead_source = citations[0] if citations else {}
        lead_badge = (
            f"across {len(unique_domains)} independent domain(s)"
            if len(unique_domains) >= 2
            else f"from the retrieved source (`{lead_source.get('domain', 'source')}`)"
        )
        if scope_note:
            answer_lines.append(f"*{scope_note}*\n")

        used_in_lead: set[str] = set()
        if qual_claims:
            lead_sentence = _format_cited_sentence(qual_claims[0])
            used_in_lead.add(qual_claims[0].get("claim", ""))
            # Smooth lowercasing when appending after "domain(s), "
            if lead_sentence and lead_sentence[0].isupper() and not lead_sentence.startswith(("AI", "JKLU", "I ")):
                lead_sentence = lead_sentence[0].lower() + lead_sentence[1:]
            answer_lines.append(f"Based on the available evidence {lead_badge}, {lead_sentence}")
        else:
            lead_sentence = _format_cited_sentence(in_scope_claims[0])
            used_in_lead.add(in_scope_claims[0].get("claim", ""))
            answer_lines.append(f"Based on the available evidence {lead_badge}: {lead_sentence}")

        # Minimum Eligibility & Academic Qualifications (include remaining qual claims; avoid verbatim lead repeat if others exist)
        remaining_qual = [c for c in qual_claims if c.get("claim", "") not in used_in_lead]
        qual_display = remaining_qual if remaining_qual else qual_claims[:1]
        if qual_display:
            answer_lines.append("\n### Minimum Eligibility & Academic Qualifications")
            for c in qual_display[:4]:
                answer_lines.append(f"- {_format_cited_sentence(c)}")

        # Additional Conditions
        if extra_conditions:
            answer_lines.append("\n### Additional Conditions & Admission Details")
            for c in extra_conditions[:4]:
                answer_lines.append(f"- {_format_cited_sentence(c)}")

        # Exceptions, Relaxations & Clarifications
        if exceptions_claims:
            answer_lines.append("\n### Exceptions, Relaxations & Clarifications")
            for c in exceptions_claims[:4]:
                answer_lines.append(f"- {_format_cited_sentence(c, strip_leading_however=True)}")

        # Check dynamically for common missing eligibility aspects
        all_in_scope_text = " ".join(c.get("claim", "").lower() for c in in_scope_claims)
        missing_aspects: list[str] = []
        if not re.search(r"\b(?:jee|cuet|sat|act|bitsat|viteee|rank|percentile|cutoff|cut-off)\b", all_in_scope_text):
            missing_aspects.append("specific accepted entrance exam names or cutoffs (e.g., JEE/CUET/university test scores)")
        if not re.search(r"\b(?:age\s+limit|minimum\s+age|years\s+of\s+age)\b", all_in_scope_text):
            missing_aspects.append("age limit")
        if not re.search(r"\b(?:deadline|last\s+date|application\s+fee|counselling|counseling|interview)\b", all_in_scope_text):
            missing_aspects.append("application deadlines, fees, or interview/counselling steps")
        if missing_aspects:
            important_notes.append(
                "The following details could **not be established** from the extracted sources and were not guessed: "
                + "; ".join(missing_aspects) + "."
            )

        if ambiguous_unlabelled:
            samples = " ".join(
                f"\"{c['claim']}\" [{c.get('source_id', '')}]" for c in ambiguous_unlabelled[:2]
            )
            important_notes.append(
                "An additional general Class XII rule on the source page did **not explicitly name B.Tech/CSE** "
                f"(it may belong to another undergraduate programme such as B.Des/BBA): {samples} "
                "Please verify directly on the official programme page before relying on it."
            )

    else:
        # Comprehensive thematic synthesis across all retrieved studies (non-admission queries)
        method_re = re.compile(
            r"\b(?:survey|questionnaire|regression|correlation|sample|participants?|meta-analysis|"
            r"systematic review|cohort|longitudinal|cross-sectional|experiment|factor analysis|"
            r"qualitative|quantitative|study of|n\s*=\s*\d+|interview|students?\s+enrolled)\b",
            re.IGNORECASE,
        )
        counter_re = re.compile(
            r"\b(?:no significant|not significant|negative|drawbacks?|harm(?:ful)?|addiction|"
            r"distraction|decline|lower|decreas|reduc|adverse|mixed|however|contrast|"
            r"insignificant|weak|risk|limitation|excessive)\b",
            re.IGNORECASE,
        )
        positive_re = re.compile(
            r"\b(?:positive|benefit|improv|enhanc|collaborat|higher|increas|support|"
            r"facilitat|engagement|helpful|useful|advantage)\b",
            re.IGNORECASE,
        )

        # Clean abstract prefixes before synthesis
        cleaned_pool = []
        for c in in_scope_claims:
            clean_txt = _strip_abstract_labels(c.get("claim", ""))
            if not clean_txt:
                continue
            cleaned_pool.append({**c, "claim": clean_txt})

        ranked = sorted(
            cleaned_pool,
            key=lambda c: (
                c.get("status") not in ("supported_multi_source", "supported_authoritative"),
                c.get("status") == "unsupported",
                c.get("status") == "uncertain",
            ),
        )
        diverse_ranked = _select_diverse_claims(ranked, max_items=24)

        lead_claims = diverse_ranked[:3]
        used_texts = {c["claim"] for c in lead_claims}

        # Group remaining claims thematically without duplicating sentences
        positive_claims: list[dict[str, Any]] = []
        counter_claims: list[dict[str, Any]] = []
        method_claims: list[dict[str, Any]] = []
        other_claims: list[dict[str, Any]] = []

        for c in diverse_ranked[3:]:
            txt = c["claim"]
            if txt in used_texts:
                continue
            is_ce_source = c.get("discovery_role") == "counter_evidence"
            is_conflict = c.get("status") == "conflicting"
            if is_ce_source or is_conflict or counter_re.search(txt):
                counter_claims.append(c)
            elif method_re.search(txt):
                method_claims.append(c)
            elif positive_re.search(txt):
                positive_claims.append(c)
            else:
                other_claims.append(c)

        # Also make sure any remaining top method/counter claims are visible
        lc = verification.get("label_counts") or {}
        cat_a = sum(1 for s in sources if s.get("source_category") == "A")
        abs_only = sum(1 for s in sources if s.get("content_access") == "abstract_only")
        full_cnt = sum(1 for s in sources if str(s.get("content_access", "")).startswith("full_text"))

        indep_count = verification.get("independent_domains_total") or len(unique_domains)
        answer_lines.append(
            f"Synthesizing **{len(sources)} relevant source(s)** ({cat_a} peer-reviewed Category A, "
            f"{full_cnt} full-text, {abs_only} abstract-only) across **{indep_count} independent study/domain ID(s)**, "
            f"GARUDA extracted **{len(cleaned_pool)} in-scope finding(s)** "
            f"({lc.get('Supported', 0)} Supported, {lc.get('Partially Supported', 0)} Partially Supported, "
            f"{lc.get('Conflicting', 0)} Conflicting, {lc.get('Insufficient Evidence', 0)} Insufficient Evidence)."
        )
        answer_lines.append("")
        answer_lines.append("### Core Findings & Main Relationship")
        if lead_claims:
            answer_lines.append(" ".join(_format_cited_sentence(c) for c in lead_claims))

        if positive_claims:
            answer_lines.append("\n### Documented Benefits & Positive Associations")
            for i in range(0, min(6, len(positive_claims)), 2):
                chunk = positive_claims[i:i + 2]
                answer_lines.append(" ".join(_format_cited_sentence(c) for c in chunk))

        if counter_claims:
            answer_lines.append("\n### Counter-Evidence, Risks & Divergent Findings")
            for i in range(0, min(8, len(counter_claims)), 2):
                chunk = counter_claims[i:i + 2]
                answer_lines.append(" ".join(_format_cited_sentence(c) for c in chunk))

        if method_claims:
            answer_lines.append("\n### Research Methods, Samples & Study Context")
            for c in method_claims[:5]:
                answer_lines.append(f"- {_format_cited_sentence(c)}")

        if other_claims:
            answer_lines.append("\n### Additional Contextual Evidence")
            for i in range(0, min(6, len(other_claims)), 2):
                chunk = other_claims[i:i + 2]
                answer_lines.append(" ".join(_format_cited_sentence(c) for c in chunk))

        caveat_claims = [c for c in ranked if c.get("status") in ("uncertain", "conflicting")][:5]
        if caveat_claims:
            answer_lines.append("\n### Caveats & Uncertainties")
            for c in caveat_claims:
                answer_lines.append(f"- {_format_cited_sentence(c)}")

    # Shared transparency notes for Important Note section
    if excluded_claims:
        important_notes.append(
            f"Excluded **{len(excluded_claims)}** extracted claim(s) focused on other programmes/levels "
            f"({', '.join(sorted(excluded_group_labels))}) so the Overall Answer stays focused on your question. "
            "Those raw claims remain visible in **2. Key Findings (Evidence-Backed)** and the Claims tab."
        )

    if source_count <= 1 or len(unique_domains) <= 1:
        important_notes.append(
            f"This answer currently relies on **{len(unique_domains)} unique domain(s)** "
            f"({source_count} relevant source(s)). Cross-check against additional official updates if needed."
        )

    if contradictions.get("total_pairs_flagged", 0) > 0:
        important_notes.append(
            f"GARUDA flagged **{contradictions['total_pairs_flagged']}** potential disagreement(s) across "
            "independent sources. See **Contradictions & Disagreements** below before treating any disputed point as settled."
        )

    if any(c.get("status") == "uncertain" for c in in_scope_claims):
        important_notes.append(
            "At least one relevant statement uses hedged or conditional wording and should not be treated as unconditional fact."
        )

    return {
        "markdown": "\n".join(answer_lines).strip(),
        "important_notes": important_notes,
        "scope_note": scope_note,
        "excluded_count": len(excluded_claims),
        "excluded_groups": sorted(excluded_group_labels),
        "in_scope_claim_count": len(in_scope_claims),
        "mode": "heuristic_fallback",
    }


def _deterministic_report(
    question: str,
    query_analysis: dict[str, Any],
    plan: dict[str, Any],
    sources: list[dict[str, Any]],
    verification: dict[str, Any],
    contradictions: dict[str, Any],
    evidence_comparison: dict[str, Any],
    citations: list[dict[str, Any]],
) -> tuple[str, dict[str, Any]]:
    lines: list[str] = []
    v_counts = verification.get("counts") or {}
    verified_claims = verification.get("verified_claims") or []

    lines.append("# GARUDA Research Report")
    lines.append(f"\n**Research Question:** {question}")
    lines.append(f"**Intent:** {query_analysis.get('intent', 'general').replace('_', ' ').title()} | "
                 f"**Time-Sensitive:** {'Yes' if query_analysis.get('time_sensitive') else 'No'} | "
                 f"**Evidence Status:** `{verification.get('status', 'unknown')}`")
    lines.append(f"**Generated:** {datetime.now().strftime('%d %b %Y, %H:%M')}")

    lc = verification.get("label_counts") or {}
    cat_counts: dict[str, int] = {}
    for s in sources:
        cat = str(s.get("source_category") or "E")
        cat_counts[cat] = cat_counts.get(cat, 0) + 1
    cat_summary = ", ".join(f"Cat {k}: {v}" for k, v in sorted(cat_counts.items())) or "None"
    providers_used = sorted({p for s in sources for p in (s.get("providers") or []) if p})
    prov_summary = ", ".join(providers_used) or "N/A"
    full_cnt = sum(1 for s in sources if str(s.get("content_access", "")).startswith("full_text"))
    abs_cnt = sum(1 for s in sources if s.get("content_access") == "abstract_only")

    lines.append("\n## 1. Executive Summary")
    lines.append(
        f"GARUDA investigated **\"{question}\"** by retrieving and analysing **{len(sources)} relevant source(s)** "
        f"across **{verification.get('independent_domains_total', 0)} independent study/domain ID(s)** "
        f"from **{prov_summary}**, extracting **{len(verified_claims)} traceable claim(s)**. "
        f"{verification.get('reason', '')}"
    )
    lines.append(
        f"\n- **Source Mix:** {cat_summary} | **Access:** {full_cnt} full-text, {abs_cnt} abstract-only\n"
        f"- **Verification Breakdown:** **{lc.get('Supported', 0)}** Supported, "
        f"**{lc.get('Partially Supported', 0)}** Partially Supported, "
        f"**{lc.get('Conflicting', 0)}** Conflicting, "
        f"**{lc.get('Insufficient Evidence', 0)}** Insufficient Evidence, "
        f"**{lc.get('Unsupported', 0)}** Unsupported"
    )

    if query_analysis.get("ambiguity_notes"):
        lines.append("\n> **Query Note:** " + " ".join(query_analysis["ambiguity_notes"]))

    overall_answer_obj = _build_deterministic_overall_answer(
        question=question,
        verified_claims=verified_claims,
        sources=sources,
        verification=verification,
        contradictions=contradictions,
        citations=citations,
    )

    if not verified_claims:
        lines.append(
            "\n**Insufficient Evidence:** GARUDA could not extract enough reliable claims from the "
            "retrieved pages to formulate a confident answer. Try rephrasing with more specific keywords."
        )
        lines.append("\n## 3. Overall Answer")
        lines.append(overall_answer_obj["markdown"])
        if overall_answer_obj["important_notes"]:
            lines.append("\n## 4. Important Note")
            for note in overall_answer_obj["important_notes"]:
                lines.append(f"- {note}")
    else:
        supported = [c for c in verified_claims if c["status"] in ("supported_multi_source", "supported_authoritative")]
        single = [c for c in verified_claims if c["status"] == "single_source"]
        conflicting = [c for c in verified_claims if c["status"] == "conflicting"]
        uncertain = [c for c in verified_claims if c["status"] == "uncertain"]

        # Section 2: Key Findings (expanded, diverse across sources)
        lines.append("\n## 2. Key Findings (Evidence-Backed)")
        if supported:
            lines.append("\n### Corroborated & Authoritative Claims")
            for c in _select_diverse_claims(supported, 12):
                sid = c.get("source_id", "")
                lbl = c.get("verification_label") or ("Supported" if c["status"] == "supported_multi_source" else "Partially Supported")
                lines.append(f"- {_strip_abstract_labels(c['claim'])} [{sid}] *({lbl})*")
        if conflicting:
            lines.append("\n### Conflicting Claims (Across Independent Sources)")
            for c in _select_diverse_claims(conflicting, 8):
                sid = c.get("source_id", "")
                lines.append(f"- {_strip_abstract_labels(c['claim'])} [{sid}] *(Conflicting)*")
        if single:
            lines.append("\n### Single-Source Findings (Verify Independently)")
            for c in _select_diverse_claims(single, 8):
                sid = c.get("source_id", "")
                lines.append(f"- {_strip_abstract_labels(c['claim'])} [{sid}] *(Single source — {c.get('source_domain', '')})*")
        if uncertain:
            lines.append("\n### Uncertain / Tentative Statements")
            for c in _select_diverse_claims(uncertain, 6):
                sid = c.get("source_id", "")
                lines.append(f"- {_strip_abstract_labels(c['claim'])} [{sid}] *(Hedged language)*")

        # Section 3: Comprehensive Overall Answer
        lines.append("\n## 3. Overall Answer")
        lines.append(overall_answer_obj["markdown"])

        # Section 4: Important Note (missing / conflicting / excluded / unverified info)
        sec_offset = 4
        if overall_answer_obj["important_notes"]:
            lines.append("\n## 4. Important Note")
            for note in overall_answer_obj["important_notes"]:
                lines.append(f"- {note}")
            sec_offset = 5

        # Section 5: Study-by-Study Evidence Matrix
        matrix_rows = _build_study_matrix_md(sources, verified_claims)
        if matrix_rows:
            lines.append(f"\n## {sec_offset}. Study-by-Study Evidence Matrix")
            lines.extend(matrix_rows)
            sec_offset += 1

        lines.append(f"\n## {sec_offset}. Contradictions & Disagreements")
        if conflicting or contradictions.get("results"):
            for item in (contradictions.get("results") or [])[:8]:
                dims = " | ".join(
                    x for x in (
                        f"Pop: {item['population_comparison']}" if item.get("population_comparison") else "",
                        f"Method: {item['methodology_comparison']}" if item.get("methodology_comparison") else "",
                        f"Time: {item['timeframe_comparison']}" if item.get("timeframe_comparison") else "",
                        f"Outcome: {item['outcome_comparison']}" if item.get("outcome_comparison") else "",
                    ) if x
                )
                dim_note = f" *({dims})*" if dims else ""
                lines.append(
                    f"- **Conflict flagged ({item.get('severity', 'low')}):** "
                    f"\"{_strip_abstract_labels(item.get('claim_1', ''))}\" [{item.get('source_1_id') or item.get('domain_1')}] **vs.** "
                    f"\"{_strip_abstract_labels(item.get('claim_2', ''))}\" [{item.get('source_2_id') or item.get('domain_2')}] — "
                    f"{item.get('explanation', '')}{dim_note}"
                )
        else:
            lines.append("No strong contradictions were flagged among the extracted claims (heuristic check only).")

        if contradictions.get("temporal_notes"):
            lines.append("\n### Timeframe, Population & Context Differences (Not Necessarily Contradictions)")
            for t in contradictions["temporal_notes"][:6]:
                lines.append(f"- {t.get('reason', '')} ({t.get('domain_1', '')} vs {t.get('domain_2', '')})")

        lines.append(f"\n## {sec_offset + 1}. Evidence Quality Overview")
        lines.append(f"- **Supported** (corroborated across ≥2 independent studies): **{lc.get('Supported', 0)}**")
        lines.append(f"- **Partially Supported** (single authoritative/peer-reviewed source or partial match): **{lc.get('Partially Supported', 0)}**")
        lines.append(f"- **Conflicting** (opposing findings across independent studies): **{lc.get('Conflicting', 0)}**")
        lines.append(f"- **Insufficient Evidence** (single general source or hedged statement): **{lc.get('Insufficient Evidence', 0)}**")
        lines.append(f"- **Unsupported** (passage unconfirmed, excluded UGC, or retracted): **{lc.get('Unsupported', 0)}**")
        lines.append(f"- Near-verbatim syndicated repeats excluded from independent confirmation: **{evidence_comparison.get('syndicated_repeat_count', 0)}**")
        lines.append(f"- Open-access / full-text coverage: **{full_cnt}** full-text, **{abs_cnt}** abstract-only")

        lines.append(f"\n## {sec_offset + 2}. Sources & Citations")
        for c in citations:
            lines.append(_format_apa_citation(c))

    if not verified_claims:
        lines.append("\n## 5. Sources & Citations")
        for c in citations:
            date_str = c["published_date"] or "Publication date unknown"
            rating = c["credibility_rating"].title()
            lines.append(
                f"- **[{c['source_id']}]** [{c['title']}]({c['url']}) — *{c['domain']}* "
                f"| Type: `{c['source_type']}` | Credibility: **{rating}** ({c['credibility_score']}/100) "
                f"| Date: {date_str}"
            )

    lines.append(
        "\n---\n*Mode Note: Generated in deterministic structured mode because no free LLM API key "
        "was active for this run. Configure a free `GROQ_API_KEY`, `GEMINI_API_KEY`, or "
        "`OPENROUTER_API_KEY` in `.env` for LLM-synthesized narrative prose.*"
    )

    return "\n".join(lines), overall_answer_obj


def _extract_overall_answer_section(markdown_text: str) -> str:
    """Pull the body of '## 3. Overall Answer' from an LLM-generated report for structured API output."""
    match = re.search(
        r"##\s*(?:\d+\.\s*)?Overall\s+Answer\s*\n([\s\S]*?)(?=\n##\s|\Z)",
        markdown_text or "",
        re.IGNORECASE,
    )
    return match.group(1).strip() if match else ""


def generate_report(
    question: str,
    sources: list[dict[str, Any]],
    evidence: dict[str, Any],
    verification: dict[str, Any],
    contradictions: dict[str, Any],
    query_analysis: Optional[dict[str, Any]] = None,
    plan: Optional[dict[str, Any]] = None,
    evidence_comparison: Optional[dict[str, Any]] = None,
    use_llm: bool = True,
    tracker: Optional[LLMUsageTracker] = None,
) -> dict[str, Any]:
    """
    Generate a structured, evidence-backed research report with:
      - 2. Key Findings (Evidence-Backed)
      - 3. Overall Answer (question-scoped, synthesized, strictly grounded)
      - 4. Important Note (missing, conflicting, unverified, or excluded-scope info)
    Enforces citation grounding so the LLM cannot invent source IDs.
    """
    query_analysis = query_analysis or {"intent": "general", "time_sensitive": False}
    plan = plan or {}
    evidence_comparison = evidence_comparison or {}
    citations = _build_citation_list(sources)
    valid_ids = {c["source_id"] for c in citations}

    fallback_md, fallback_overall = _deterministic_report(
        question=question,
        query_analysis=query_analysis,
        plan=plan,
        sources=sources,
        verification=verification,
        contradictions=contradictions,
        evidence_comparison=evidence_comparison,
        citations=citations,
    )

    if not use_llm or not sources or not (verification.get("verified_claims") or evidence.get("claims")):
        return {
            "report_title": "GARUDA Research Report",
            "generated_at": datetime.now().isoformat(),
            "format": "markdown",
            "analysis_mode": "heuristic_fallback",
            "overall_answer": fallback_overall,
            "citations": citations,
            "removed_invalid_citations": [],
            "report": fallback_md,
        }

    # Build grounded brief from verified claims + section context + contradictions + source metadata.
    scope = detect_query_scope(question)
    claims_digest = []
    for c in (verification.get("verified_claims") or [])[:32]:
        flags = []
        if c.get("possibly_outdated"):
            flags.append("POSSIBLY_OUTDATED")
        if c.get("excluded_copied_domains"):
            flags.append(f"COPIED_ON:{','.join(c['excluded_copied_domains'])}")
        sec = f" | section:{c['section']}" if c.get("section") else ""
        flag_str = f" [{', '.join(flags)}]" if flags else ""
        claims_digest.append(
            f"- [{c.get('source_id')}] ({c.get('verification_label', c.get('status'))} | {c.get('claim_type')} | domain:{c.get('source_domain')} | pub:{c.get('published_date') or 'unknown'}{sec}){flag_str}: {_strip_abstract_labels(c.get('claim', ''))}"
        )

    conflicts_digest = []
    for cf in (contradictions.get("results") or [])[:6]:
        conflicts_digest.append(
            f"- [{cf.get('source_1_id')}] vs [{cf.get('source_2_id')}] ({cf.get('severity')}): {cf.get('explanation')} | A: {cf.get('claim_1')[:160]} | B: {cf.get('claim_2')[:160]}"
        )

    scope_summary = query_analysis.get("scope_summary", "")
    excluded_scope = query_analysis.get("excluded_scope") or []
    scope_guidance = ""
    if scope_summary or excluded_scope:
        scope_guidance = (
            f"SCOPE INSTRUCTION: Intended scope = {scope_summary or question}. "
            + (f"In '## 3. Overall Answer', EXCLUDE unrelated scope ({', '.join(excluded_scope)}) unless directly required, and mention exclusions in '## 4. Important Note'." if excluded_scope else "")
        )
    elif scope.get("assume_ug_btech"):
        scope_guidance = (
            "SCOPE INSTRUCTION: The user appears to ask about the UNDERGRADUATE B.Tech/CSE programme. "
            "In '## 3. Overall Answer', EXCLUDE M.Tech, Master's, Ph.D./Doctoral, BBA, B.Des, or Honours "
            "requirements unless directly required for B.Tech CSE. Mention excluded unrelated programmes in '## 4. Important Note'."
        )

    # Include originality/source-quality notes in source digest so LLM weights primary vs aggregator accurately
    source_digest = []
    for c, s_obj in zip(citations, sources):
        cred = s_obj.get("credibility") or {}
        orig = f" | originality: {cred['originality']}" if cred.get("originality") else ""
        cited = f" | cites: {cred['cited_origin']}" if cred.get("cited_origin") else ""
        doi_part = f" | doi: {c['doi']}" if c.get("doi") else ""
        retract_part = " | RETRACTED" if c.get("retraction_status") == "retracted" else ""
        source_digest.append(
            f"- [{c['source_id']}] {c['title']} | providers: {','.join(c.get('providers') or []) or c['domain']} "
            f"| cat: {c.get('source_category', 'E')} ({c['source_type']}){orig}{cited}{doi_part}{retract_part} "
            f"| access: {c.get('content_access', 'metadata_only')} | peer_review: {c.get('peer_review_status', 'unknown')} "
            f"| pub: {c['published_date'] or c.get('publication_year') or 'unknown'} | url: {c['url']}"
        )

    prompt = (
        f"Research Question: {question}\n"
        f"Sub-questions: {plan.get('sub_questions', [])}\n"
        f"Overall Evidence Status: {verification.get('status')} — {verification.get('reason')}\n"
        f"{scope_guidance}\n\n"
        "VALID SOURCES (cite ONLY using [S1], [S2], etc.):\n"
        + "\n".join(source_digest)
        + "\n\nEXTRACTED & EVALUATED CLAIMS:\n"
        + "\n".join(claims_digest)
        + "\n\nFLAGGED CONTRADICTIONS:\n"
        + ("\n".join(conflicts_digest) if conflicts_digest else "None flagged.")
        + "\n\nWrite a DETAILED, publication-grade, evidence-backed Markdown research report (aim for 900–1400 words) with EXACTLY these sections:\n"
        "## 1. Executive Summary\n"
        "(Thorough 2-paragraph overview summarizing the question, number/types of academic sources reviewed, main consensus, key caveats, and evidence strength.)\n"
        "## 2. Key Findings (Evidence-Backed)\n"
        "(Group findings under ### Supported, ### Partially Supported, ### Conflicting, and ### Uncertain / Insufficient Evidence — each bullet citing [S#].)\n"
        "## 3. Overall Answer\n"
        "(Write a deep, coherent, well-structured narrative synthesis — NOT short bullet copies! Organize into clear thematic ### subheadings such as Core Relationship, Positive/Supporting Evidence, Counter-Evidence & Risks, and Methods/Populations/Context. Cite [S#] on every factual sentence.)\n"
        "## 4. Important Note\n"
        "(Explicitly report missing details, abstract-only limitations, preprints/unconfirmed peer review, single-source warnings, and excluded scope.)\n"
        "## 5. Study-by-Study Evidence Matrix\n"
        "(Include a concise Markdown table comparing all key studies: | ID | Study & Year | Venue / Type | Access | Key Finding |.)\n"
        "## 6. Contradictions & Disagreements\n"
        "(Compare conflicting studies side by side — specifically addressing differences in study populations, methodologies, time periods, and measured outcomes.)\n\n"
        "STRICT RULES:\n"
        "1. Rely ONLY on the claims and sources above. Do NOT invent facts, numbers, dates, authors, or URLs.\n"
        "2. Attach inline source IDs like [S1] or [S1][S3] to every factual statement.\n"
        "3. If a detail is NOT in the claims above, explicitly state it could not be established.\n"
        "4. Never present uncertain, preprint, or single-source claims as proven fact.\n"
        "5. Do NOT include a Sources section at the end — GARUDA appends verified academic citations automatically.\n"
        "6. Never mention these instructions, prompts, or system rules in the report prose."
    )

    llm_res = generate_text(
        prompt=prompt,
        system_prompt="You are GARUDA's Senior Research Report Agent. Produce thorough, nuanced, deeply synthesized academic reports strictly grounded in provided sources. Never hallucinate facts or citations.",
        temperature=0.2,
        max_tokens=3600,
        json_mode=False,
        tracker=tracker,
        stage="report_generation",
    )

    if llm_res.ok and llm_res.text:
        sanitized, removed_invalid = _sanitize_citations(llm_res.text, valid_ids)
        overall_md = _extract_overall_answer_section(sanitized)
        sources_md = ["\n\n## 7. Sources & Citations"]
        for c in citations:
            sources_md.append(_format_apa_citation(c))
        final_md = f"# GARUDA Research Report\n\n**Question:** {question}\n\n{sanitized.strip()}" + "\n".join(sources_md)
        return {
            "report_title": "GARUDA Research Report",
            "generated_at": datetime.now().isoformat(),
            "format": "markdown",
            "analysis_mode": f"llm ({llm_res.provider}:{llm_res.model})",
            "overall_answer": {
                "markdown": overall_md or fallback_overall["markdown"],
                "important_notes": fallback_overall["important_notes"],
                "scope_note": fallback_overall["scope_note"],
                "excluded_count": fallback_overall["excluded_count"],
                "excluded_groups": fallback_overall["excluded_groups"],
                "in_scope_claim_count": fallback_overall["in_scope_claim_count"],
                "mode": f"llm ({llm_res.provider}:{llm_res.model})",
            },
            "citations": citations,
            "removed_invalid_citations": removed_invalid,
            "report": final_md,
        }

    return {
        "report_title": "GARUDA Research Report",
        "generated_at": datetime.now().isoformat(),
        "format": "markdown",
        "analysis_mode": "heuristic_fallback",
        "overall_answer": fallback_overall,
        "citations": citations,
        "removed_invalid_citations": [],
        "report": fallback_md,
    }
