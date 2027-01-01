import re
from typing import Any, Optional

from backend.services.llm_service import LLMUsageTracker, generate_json, sanitize_untrusted_text
from backend.services.url_utils import (
    content_tokens,
    get_independence_key,
    get_root_domain,
    overlap_similarity,
)


def _map_verification_label(status: str, excerpt_support: str = "", retracted: bool = False) -> str:
    """
    Map internal verification status to the canonical 5-label taxonomy:
      Supported | Partially Supported | Conflicting | Unsupported | Insufficient Evidence
    """
    if retracted or excerpt_support == "unsupported_by_excerpt" or status == "unsupported":
        return "Unsupported"
    if status == "conflicting":
        return "Conflicting"
    if status == "supported_multi_source" and excerpt_support not in ("partially_supported", "unsupported_by_excerpt"):
        return "Supported"
    if status in ("supported_authoritative", "supported_multi_source"):
        return "Partially Supported"
    if status in ("single_source", "uncertain"):
        return "Partially Supported" if excerpt_support == "supported" else "Insufficient Evidence"
    return "Insufficient Evidence"


def _verify_passage_exists(passage: str, source_content: str) -> bool:
    """Deterministic check that cited passage tokens actually appear in source text."""
    p_toks = content_tokens(passage, use_stemming=True)
    if not p_toks or not source_content:
        return False
    s_toks = content_tokens(source_content, use_stemming=True)
    if not s_toks:
        return False
    return (len(p_toks & s_toks) / len(p_toks)) >= 0.65


def _matched_stemmed_tokens(claim_tokens: set[str], text_raw: str) -> list[str]:
    source_tokens = content_tokens(text_raw, use_stemming=True)
    return sorted(t for t in claim_tokens if t in source_tokens)


def verify_claim(claim: str, sources: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Verify a single claim against provided sources.
    IMPORTANT:
    - Uses whole-word matching (fixes substring false positives).
    - Counts INDEPENDENT root domains, not duplicate pages from the same site.
    - NEVER labels a claim 'verified' solely from keyword matching!
    """
    if not claim or not claim.strip():
        raise ValueError("Claim cannot be empty")

    if not sources:
        return {
            "claim": claim,
            "status": "insufficient_evidence",
            "confidence": "low",
            "independent_domain_count": 0,
            "reason": "No sources were provided to verify this claim.",
            "supporting_sources": [],
            "conflicting_sources": [],
        }

    claim_tokens = content_tokens(claim, use_stemming=True)
    if not claim_tokens:
        return {
            "claim": claim,
            "status": "insufficient_evidence",
            "confidence": "low",
            "independent_domain_count": 0,
            "reason": "Claim contained insufficient verifiable content terms.",
            "supporting_sources": [],
            "conflicting_sources": [],
        }

    supporting = []
    supporting_domains = set()
    authoritative_domains = set()
    conflicting = []

    for source in sources:
        content_raw = source.get("content", "")
        content_lower = content_raw.lower()
        title = source.get("title", "Unknown")
        url = source.get("url", "")
        domain = source.get("domain") or get_root_domain(url)
        src_type = source.get("source_type", "general_web")

        matched = _matched_stemmed_tokens(claim_tokens, content_raw)
        coverage = len(matched) / len(claim_tokens) if claim_tokens else 0.0

        # Require meaningful term coverage, not just 2 incidental words.
        if coverage >= 0.55 and len(matched) >= min(2, len(claim_tokens)):
            supporting.append({
                "title": title,
                "url": url,
                "domain": domain,
                "source_type": src_type,
                "matched_terms": matched,
                "term_coverage": round(coverage, 2),
                "is_independent_domain": domain not in supporting_domains,
            })
            if domain:
                supporting_domains.add(domain)
                if src_type in {"official_government", "primary_research", "academic_institution", "technical_docs"}:
                    authoritative_domains.add(domain)

    indep_count = len(supporting_domains)
    if indep_count >= 2 and authoritative_domains:
        status = "corroborated_needs_context"
        confidence = "moderate"
        reason = (
            f"Terms matched across {indep_count} independent domains (including "
            f"{len(authoritative_domains)} authoritative domain(s)). Keyword match alone "
            "is not proof — review exact supporting excerpts."
        )
    elif indep_count >= 2:
        status = "needs_review"
        confidence = "low_to_moderate"
        reason = (
            f"Related terms appear in {indep_count} independent domains. "
            "Verify exact meaning and check for primary sources."
        )
    elif indep_count == 1:
        status = "single_source_only"
        confidence = "low"
        reason = "Only one independent domain matched this claim; cross-checking is required."
    else:
        status = "insufficient_evidence"
        confidence = "low"
        reason = "Insufficient evidence across provided sources."

    return {
        "claim": claim,
        "status": status,
        "confidence": confidence,
        "independent_domain_count": indep_count,
        "authoritative_domain_count": len(authoritative_domains),
        "reason": reason,
        "supporting_sources": supporting,
        "conflicting_sources": conflicting,
        "note": "Term-overlap verification is conservative and never marks a claim 'verified' without semantic evidence review.",
    }


def verify_claims(
    question: str,
    claims: list[dict[str, Any]],
    sources: list[dict[str, Any]],
    comparison_result: Optional[dict[str, Any]] = None,
    contradiction_result: Optional[dict[str, Any]] = None,
    use_llm: bool = False,
    tracker: Optional[LLMUsageTracker] = None,
    scope_summary: str = "",
) -> dict[str, Any]:
    """
    Verify EVERY extracted claim using:
    - Root-domain independence
    - Exclusion of copied/syndicated repeats & shared-original-source echoes
    - Source authority tier & publication freshness
    - Detected contradictions
    - Optional batched free-LLM semantic check (excerpt-to-claim support,
      fact vs assumption vs interpretation distinction; NEVER treats LLM confidence as proof!)
    """
    comparisons = (comparison_result or {}).get("comparisons") or []
    contradictions = (contradiction_result or {}).get("results") or []

    # Map claim text/id -> corroborating independent domains, copied repeats, conflicts
    corroborated_by: dict[str, set[str]] = {}
    syndicated_with: dict[str, set[str]] = {}
    conflicts_by_claim: dict[str, list[dict[str, Any]]] = {}

    for comp in comparisons:
        rel = comp.get("relationship")
        c1, c2 = comp.get("claim_1", ""), comp.get("claim_2", "")
        d1, d2 = comp.get("domain_1", ""), comp.get("domain_2", "")
        s1_tag = comp.get("source_1_id") or d1
        s2_tag = comp.get("source_2_id") or d2
        if rel == "corroborating":
            corroborated_by.setdefault(c1, set()).add(s2_tag)
            corroborated_by.setdefault(c2, set()).add(s1_tag)
        elif rel == "possible_syndicated_repeat":
            syndicated_with.setdefault(c1, set()).add(d2)
            syndicated_with.setdefault(c2, set()).add(d1)

    for contra in contradictions:
        c1, c2 = contra.get("claim_1", ""), contra.get("claim_2", "")
        conflicts_by_claim.setdefault(c1, []).append({
            "against_source": contra.get("source_2"),
            "against_domain": contra.get("domain_2"),
            "against_claim": c2,
            "reason": contra.get("explanation") or "; ".join(contra.get("conflict_reasons") or []),
            "status": contra.get("status"),
        })
        conflicts_by_claim.setdefault(c2, []).append({
            "against_source": contra.get("source_1"),
            "against_domain": contra.get("domain_1"),
            "against_claim": c1,
            "reason": contra.get("explanation") or "; ".join(contra.get("conflict_reasons") or []),
            "status": contra.get("status"),
        })

    src_by_url = {s.get("url"): s for s in sources}
    src_by_id = {str(s.get("source_id") or "").upper(): s for s in sources if s.get("source_id")}
    verified_items = []
    counts = {
        "supported_multi_source": 0,
        "supported_authoritative": 0,
        "single_source": 0,
        "conflicting": 0,
        "uncertain": 0,
        "unsupported": 0,
    }
    label_counts = {
        "Supported": 0,
        "Partially Supported": 0,
        "Conflicting": 0,
        "Unsupported": 0,
        "Insufficient Evidence": 0,
    }

    for item in claims:
        text = item.get("claim", "")
        passage = item.get("supporting_passage") or item.get("supporting_excerpt") or text
        domain = item.get("source_domain") or get_root_domain(item.get("source_url", ""))
        sid_upper = str(item.get("source_id") or "").upper()
        src = src_by_id.get(sid_upper) or src_by_url.get(item.get("source_url", ""), {})
        cred = src.get("credibility") or {}
        fresh = src.get("freshness") or {}
        is_auth = bool(cred.get("is_primary_or_authoritative"))
        is_retracted = str(cred.get("retraction_status") or src.get("retraction_status") or "").lower() == "retracted"
        is_excluded_ugc = bool(cred.get("excluded_from_evidence")) and not is_retracted
        is_outdated = fresh.get("status") == "possibly_outdated"

        # Deterministic identity & passage existence check
        source_id_valid = bool(src) and (not sid_upper or sid_upper in src_by_id)
        passage_valid = True if not src.get("content") else _verify_passage_exists(passage, src.get("content", ""))
        citation_valid = bool(source_id_valid and passage_valid)

        my_tag = item.get("source_id") or domain
        other_corrob_domains = {d for d in corroborated_by.get(text, set()) if d and d != my_tag and d != domain}
        copied_domains = {d for d in syndicated_with.get(text, set()) if d and d != domain}
        item_conflicts = conflicts_by_claim.get(text, [])
        independent_support = 1 + len(other_corrob_domains)

        if is_retracted or not passage_valid:
            status = "unsupported"
            reason = (
                "Source publication is flagged as RETRACTED."
                if is_retracted
                else "Cited supporting passage could not be deterministically confirmed inside source text."
            )
        elif is_excluded_ugc:
            status = "unsupported"
            reason = "User-generated or crowdsourced content is excluded from academic evidence."
        elif item_conflicts:
            status = "conflicting"
            reason = f"Conflicts with {len(item_conflicts)} claim(s) from independent source(s)."
        elif item.get("claim_type") == "uncertain_or_hedged":
            status = "uncertain"
            reason = "Source uses hedged or tentative language."
        elif independent_support >= 2:
            status = "supported_multi_source"
            reason = f"Corroborated across {independent_support} independent source(s)/study ID(s)."
        elif is_auth:
            status = "supported_authoritative"
            reason = "Single peer-reviewed/authoritative source (awaiting independent replication)."
        else:
            status = "single_source"
            reason = "Reported by a single source; independent cross-check recommended."

        if copied_domains:
            reason += f" Note: near-identical text on {', '.join(sorted(copied_domains))} was NOT counted as independent confirmation."
        if is_outdated:
            reason += f" Warning: source metadata date ({fresh.get('detected_date')}) may be outdated."

        v_label = _map_verification_label(status, retracted=is_retracted)
        item["evidence_status"] = status
        item["verification_label"] = v_label
        counts[status] = counts.get(status, 0) + 1

        pub_details = {
            "authors": src.get("authors") or item.get("authors") or [],
            "journal": src.get("journal") or item.get("journal"),
            "publisher": src.get("publisher") or item.get("publisher"),
            "publication_date": src.get("published_date") or item.get("published_date"),
            "publication_year": src.get("publication_year") or item.get("publication_year"),
            "doi": src.get("doi") or item.get("doi"),
            "pmid": src.get("pmid") or item.get("pmid"),
            "arxiv_id": src.get("arxiv_id") or item.get("arxiv_id"),
            "provider": src.get("provider") or item.get("provider"),
            "content_access": src.get("content_access") or item.get("content_access", "metadata_only"),
            "peer_review_status": cred.get("peer_review_status") or src.get("peer_review_status", "unknown"),
        }

        verified_items.append({
            "claim_id": item.get("claim_id"),
            "claim": text,
            "supporting_passage": passage[:450],
            "section": item.get("section", ""),
            "claim_type": item.get("claim_type", "factual_statement"),
            "status": status,
            "verification_label": v_label,
            "citation_valid": citation_valid,
            "independent_domains": sorted({domain} | other_corrob_domains),
            "independent_domain_count": independent_support,
            "excluded_copied_domains": sorted(copied_domains),
            "is_authoritative_source": is_auth,
            "source_id": item.get("source_id"),
            "source_title": item.get("source_title"),
            "source_url": item.get("source_url"),
            "source_domain": domain,
            "provider": pub_details["provider"],
            "doi": pub_details["doi"],
            "publication_details": pub_details,
            "published_date": item.get("published_date"),
            "possibly_outdated": is_outdated,
            "conflicts": item_conflicts,
            "reason": reason,
        })

    # Optional batched LLM semantic verification of top claims against their exact excerpts.
    analysis_mode = "heuristic_fallback"
    if use_llm and verified_items:
        lines = []
        for idx, vi in enumerate(verified_items[:16], 1):
            src = src_by_url.get(vi.get("source_url", ""), {})
            excerpt = ""
            # Match original claim excerpt if available
            for raw_c in claims:
                if raw_c.get("claim_id") == vi.get("claim_id"):
                    excerpt = (raw_c.get("supporting_excerpt") or raw_c.get("claim") or "")[:240]
                    break
            orig_note = (src.get("credibility") or {}).get("cited_origin") or ""
            orig_tag = f" | cites:{orig_note}" if orig_note else ""
            lines.append(
                f"{idx}. {vi.get('claim_id')} [{vi.get('source_id')}|{vi.get('source_domain')}|rule_status:{vi.get('status')}{orig_tag}]\n"
                f"   CLAIM: {sanitize_untrusted_text(vi.get('claim', ''), 360)}\n"
                f"   EXCERPT: {sanitize_untrusted_text(excerpt, 280)}"
            )
        scope_line = f"Intended Scope: {scope_summary}\n" if scope_summary else ""
        prompt = (
            f"Research Question: {question}\n{scope_line}\n"
            "Verify each claim strictly against its EXCERPT.\n"
            "Check:\n"
            "1. Does the excerpt genuinely support the claim without exaggeration? (supported / partially_supported / unsupported_by_excerpt)\n"
            "2. Is it a fact, assumption, interpretation, or uncertain statement?\n"
            "3. Does it sound like it's only relevant to an unrelated/excluded programme or topic?\n"
            "4. Does it appear to echo the same original source as another claim? (shared_origin: true/false)\n"
            "NEVER mark a single-source or hedged claim as proven fact.\n\n"
            + "\n\n".join(lines)
            + "\n\nReturn ONLY valid JSON:\n"
            '{"checks": [{"claim_id": "C1", "excerpt_support": "supported", "epistemic_type": "fact | interpretation | assumption | uncertain", "in_scope": true, "shared_origin": false, "note": "brief explanation"}]}'
        )
        llm_res = generate_json(
            prompt=prompt,
            system_prompt="You are GARUDA's Verification Agent. Judge strict excerpt support and epistemic type conservatively. Never treat LLM confidence as proof. Return strict JSON.",
            temperature=0.1,
            max_tokens=900,
            tracker=tracker,
            stage="claim_verification",
        )
        if llm_res.ok and isinstance(llm_res.data, dict):
            analysis_mode = f"llm ({llm_res.provider}:{llm_res.model})"
            by_cid = {
                str(ch.get("claim_id") or "").strip().upper(): ch
                for ch in (llm_res.data.get("checks") or [])
                if isinstance(ch, dict)
            }
            # Recompute counts conservatively after LLM review
            counts = {k: 0 for k in counts}
            for vi in verified_items:
                ch = by_cid.get(str(vi.get("claim_id") or "").upper())
                if ch:
                    support_level = str(ch.get("excerpt_support") or "").strip().lower()
                    epistemic = str(ch.get("epistemic_type") or "").strip().lower()
                    vi["excerpt_support"] = support_level or "not_checked"
                    if epistemic in {"fact", "interpretation", "assumption", "uncertain"}:
                        vi["epistemic_type"] = epistemic
                    vi["llm_in_scope"] = bool(ch.get("in_scope", True))
                    vi["shared_origin_warning"] = bool(ch.get("shared_origin", False))
                    note_txt = str(ch.get("note") or "").strip()[:200]
                    if note_txt:
                        vi["reason"] = f"{vi['reason']} LLM check: {note_txt}"

                    # Downgrade — never blindly upgrade to "proven fact"!
                    if support_level in {"unsupported_by_excerpt", "partially_supported"} and vi["status"] != "conflicting":
                        vi["status"] = "unsupported" if support_level == "unsupported_by_excerpt" else "uncertain"
                    elif epistemic in {"assumption", "uncertain"} and vi["status"] not in ("conflicting", "unsupported"):
                        vi["status"] = "uncertain"
                    elif vi["shared_origin_warning"] and vi["status"] == "supported_multi_source":
                        vi["status"] = "single_source"
                        vi["reason"] += " Downgraded: sources appear to repeat the same original source."
                    vi["verification_label"] = _map_verification_label(vi["status"], excerpt_support=support_level)
                counts[vi["status"]] = counts.get(vi["status"], 0) + 1

    for vi in verified_items:
        lbl = vi.get("verification_label") or _map_verification_label(vi.get("status", ""))
        vi["verification_label"] = lbl
        label_counts[lbl] = label_counts.get(lbl, 0) + 1

    # Compute honest overall question-level summary (count unique publications/domains)
    unique_sources = {get_independence_key(s) for s in sources if get_independence_key(s)}
    if not sources or not claims:
        overall_status = "insufficient_evidence"
        overall_reason = "Not enough readable, relevant sources or claims were extracted to answer confidently."
    elif counts["conflicting"] > 0:
        overall_status = "conflicting_evidence"
        overall_reason = (
            f"Sources disagree on {counts['conflicting']} extracted claim(s). "
            "Review both sides and publication dates carefully."
        )
    elif counts["supported_multi_source"] >= 1:
        overall_status = "partially_corroborated"
        overall_reason = (
            f"{counts['supported_multi_source']} claim(s) show corroboration across independent studies/domains "
            f"(out of {len(unique_sources)} unique source(s) analysed)."
        )
    elif counts["supported_authoritative"] >= 1:
        overall_status = "authoritative_single_source"
        overall_reason = (
            f"Supported by authoritative source(s), though independent cross-source corroboration "
            "across multiple domains is limited."
        )
    else:
        overall_status = "preliminary_needs_review"
        overall_reason = (
            "Claims come primarily from single/non-institutional sources without cross-domain corroboration."
        )

    return {
        "claim": question,
        "status": overall_status,
        "reason": overall_reason,
        "counts": counts,
        "label_counts": label_counts,
        "independent_domains_total": len(unique_sources),
        "analysis_mode": analysis_mode,
        "supporting_sources": [
            {
                "source_id": s.get("source_id"),
                "title": s.get("title"),
                "url": s.get("url"),
                "domain": s.get("domain"),
                "source_type": s.get("source_type"),
                "credibility_rating": (s.get("credibility") or {}).get("credibility_rating"),
                "published_date": s.get("published_date"),
            }
            for s in sources
        ],
        "conflicting_sources": [
            c for c in contradictions
        ],
        "verified_claims": verified_items,
        "note": (
            "GARUDA never marks an LLM statement or single keyword match as 'verified fact'. "
            "Statuses reflect independent domain corroboration, source authority, freshness, and conflicts."
        ),
    }
