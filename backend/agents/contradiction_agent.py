import re
from typing import Any, Optional

from backend.services.llm_service import LLMUsageTracker, generate_json, sanitize_untrusted_text
from backend.services.url_utils import (
    content_tokens,
    extract_numbers,
    extract_years,
    get_independence_key,
    get_root_domain,
    overlap_similarity,
)

NEGATION_WORDS = {
    "not", "no", "never", "without", "neither", "unable", "unlikely",
    "cannot", "can't", "doesn't", "didn't", "isn't", "aren't", "wasn't", "won't",
}

OPPOSITE_PAIRS = [
    ("increase", "decrease"),
    ("increases", "decreases"),
    ("increased", "decreased"),
    ("increase", "reduce"),
    ("increased", "reduced"),
    ("increases", "reduces"),
    ("effective", "ineffective"),
    ("safe", "unsafe"),
    ("approved", "rejected"),
    ("improved", "worsened"),
    ("higher", "lower"),
    ("positive", "negative"),
    ("benefit", "harm"),
    ("beneficial", "harmful"),
    ("true", "false"),
    ("confirmed", "debunked"),
    ("supports", "contradicts"),
    ("cause", "prevent"),
    ("causes", "prevents"),
    ("rise", "fall"),
    ("grow", "shrink"),
    ("legal", "illegal"),
    ("banned", "permitted"),
]


def get_words(text: str) -> set[str]:
    return content_tokens(text, use_stemming=True)


def has_negation(text: str) -> bool:
    words = set(re.findall(r"\b[\w']+\b", (text or "").lower()))
    return bool(words & NEGATION_WORDS)


def has_opposite_meaning(text1: str, text2: str) -> tuple[bool, str]:
    words1 = set(re.findall(r"[a-zA-Z]+", (text1 or "").lower()))
    words2 = set(re.findall(r"[a-zA-Z]+", (text2 or "").lower()))
    for word_a, word_b in OPPOSITE_PAIRS:
        if (word_a in words1 and word_b in words2) or (word_b in words1 and word_a in words2):
            return True, f"Opposing terms: '{word_a}' vs '{word_b}'"
    return False, ""


def detect_contradictions(
    claims: list[dict[str, Any]],
    question: str = "",
    use_llm: bool = True,
    tracker: Optional[LLMUsageTracker] = None,
    scope_summary: str = "",
    comparison_result: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """
    Detect contradictions across independent root domains.
    Distinguishes timeframe changes (e.g., 2020 stat vs 2025 stat) from real conflicts,
    and optionally asks the free LLM to verify candidate pairs.
    """
    candidates: list[dict[str, Any]] = []
    temporal_notes: list[dict[str, Any]] = []
    compared_pairs = 0
    seen_pairs: set[tuple[str, str]] = set()

    limited_claims = claims[:40]
    for i in range(len(limited_claims)):
        for j in range(i + 1, len(limited_claims)):
            first = limited_claims[i]
            second = limited_claims[j]

            text1 = first.get("claim", "").strip()
            text2 = second.get("claim", "").strip()
            if not text1 or not text2 or text1.lower() == text2.lower():
                continue

            domain1 = first.get("source_domain") or get_root_domain(first.get("source_url", ""))
            domain2 = second.get("source_domain") or get_root_domain(second.get("source_url", ""))
            indep1 = first.get("independence_key") or get_independence_key(first)
            indep2 = second.get("independence_key") or get_independence_key(second)
            if indep1 and indep2 and indep1 == indep2:
                continue

            pair_key = tuple(sorted([text1.lower(), text2.lower()]))
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)

            words1 = get_words(text1)
            words2 = get_words(text2)
            if len(words1) < 4 or len(words2) < 4:
                continue

            common_words = words1 & words2
            similarity = overlap_similarity(words1, words2)
            if similarity < 0.45 or len(common_words) < 3:
                continue

            compared_pairs += 1

            years1 = extract_years(text1)
            years2 = extract_years(text2)
            numbers1 = extract_numbers(text1, exclude_years=True)
            numbers2 = extract_numbers(text2, exclude_years=True)
            different_years = bool(years1 and years2 and years1 != years2)

            reasons: list[str] = []
            if numbers1 and numbers2 and numbers1 != numbers2:
                if different_years:
                    temporal_notes.append({
                        "claim_1": text1,
                        "claim_2": text2,
                        "source_1": first.get("source_url"),
                        "source_2": second.get("source_url"),
                        "domain_1": domain1,
                        "domain_2": domain2,
                        "years_1": sorted(years1),
                        "years_2": sorted(years2),
                        "reason": "Numbers differ across different years — likely a temporal update rather than a contradiction.",
                    })
                else:
                    reasons.append(f"Different numerical values ({sorted(numbers1)[:3]} vs {sorted(numbers2)[:3]})")

            opp, opp_detail = has_opposite_meaning(text1, text2)
            if opp:
                reasons.append(opp_detail)

            if has_negation(text1) != has_negation(text2) and similarity >= 0.50:
                reasons.append("Negation difference detected")

            if reasons:
                candidates.append({
                    "claim_1_id": first.get("claim_id"),
                    "claim_2_id": second.get("claim_id"),
                    "claim_1": text1,
                    "claim_2": text2,
                    "source_1_id": first.get("source_id"),
                    "source_2_id": second.get("source_id"),
                    "source_1": first.get("source_url"),
                    "source_2": second.get("source_url"),
                    "domain_1": domain1,
                    "domain_2": domain2,
                    "published_date_1": first.get("published_date"),
                    "published_date_2": second.get("published_date"),
                    "similarity_score": round(similarity, 2),
                    "conflict_reasons": reasons,
                    "severity": "medium" if len(reasons) >= 2 or opp else "low",
                    "status": "possible_conflict_needs_review",
                    "explanation": "; ".join(reasons),
                })

    # Seed any semantic conflicts already discovered by Evidence Comparison Agent (handles different wording!)
    for comp in (comparison_result or {}).get("possible_conflicts") or []:
        t1 = (comp.get("claim_1") or "").strip()
        t2 = (comp.get("claim_2") or "").strip()
        if not t1 or not t2:
            continue
        pair_key = tuple(sorted([t1.lower(), t2.lower()]))
        if pair_key in seen_pairs:
            continue
        seen_pairs.add(pair_key)
        candidates.append({
            "claim_1_id": comp.get("claim_1_id"),
            "claim_2_id": comp.get("claim_2_id"),
            "claim_1": t1,
            "claim_2": t2,
            "source_1_id": comp.get("source_1_id"),
            "source_2_id": comp.get("source_2_id"),
            "source_1": comp.get("source_1"),
            "source_2": comp.get("source_2"),
            "domain_1": comp.get("domain_1"),
            "domain_2": comp.get("domain_2"),
            "published_date_1": None,
            "published_date_2": None,
            "similarity_score": comp.get("similarity", 0.0),
            "conflict_reasons": comp.get("reasons") or ["Semantic disagreement detected across sources"],
            "severity": "medium",
            "status": "possible_conflict_needs_review",
            "explanation": comp.get("llm_explanation") or "; ".join(comp.get("reasons") or ["Semantic conflict candidate"]),
        })

    candidates.sort(key=lambda c: (c["severity"] == "medium", c["similarity_score"]), reverse=True)
    candidates = candidates[:15]

    analysis_mode = "heuristic_fallback"
    confirmed_or_likely = list(candidates)

    # Use one batched LLM call to review heuristic candidates OR scan cross-domain claims for subtle conflicts!
    unique_sources = {
        (c.get("independence_key") or get_independence_key(c))
        for c in limited_claims
        if (c.get("independence_key") or get_independence_key(c))
    }
    if use_llm and (candidates or len(unique_sources) >= 2):
        scope_line = f"Intended Scope: {scope_summary}\n" if scope_summary else ""
        if candidates:
            claim_lines = []
            for idx, item in enumerate(candidates[:8], 1):
                claim_lines.append(
                    f"PAIR {idx}:\n"
                    f"  A [{item['source_1_id']}|{item['domain_1']}|pub:{item.get('published_date_1') or 'unknown'}]: {sanitize_untrusted_text(item['claim_1'], 400)}\n"
                    f"  B [{item['source_2_id']}|{item['domain_2']}|pub:{item.get('published_date_2') or 'unknown'}]: {sanitize_untrusted_text(item['claim_2'], 400)}"
                )
            prompt = (
                f"Research Question: {question}\n{scope_line}\n"
                "Review each pair of statements from independent studies/sources. "
                "Explicitly compare: (1) study populations, (2) methodology, (3) time periods, (4) measured outcomes.\n"
                "Do NOT label two studies contradictory simply because they report different numbers from different years, populations, or metrics.\n\n"
                + "\n\n".join(claim_lines)
                + "\n\nReturn ONLY valid JSON:\n"
                '{"reviews": [{"pair": 1, "verdict": "genuine_conflict | context_or_timeframe_difference | not_a_conflict", "severity": "high | medium | low", "population_comparison": "short note", "methodology_comparison": "short note", "timeframe_comparison": "short note", "outcome_comparison": "short note", "explanation": "clear 1-sentence reason"}]}'
            )
            llm_res = generate_json(
                prompt=prompt,
                system_prompt="You are GARUDA's Contradiction Detection Agent. Be conservative: do not mark different scopes, rounding/units, or different years as contradictions. Return strict JSON.",
                temperature=0.1,
                max_tokens=700,
                tracker=tracker,
                stage="contradiction_review",
            )
            if llm_res.ok and isinstance(llm_res.data, dict):
                analysis_mode = f"llm ({llm_res.provider}:{llm_res.model})"
                kept = []
                reviews_by_idx = {
                    r["pair"]: r for r in (llm_res.data.get("reviews") or [])
                    if isinstance(r, dict) and isinstance(r.get("pair"), int)
                }
                for idx, item in enumerate(candidates, 1):
                    rev = reviews_by_idx.get(idx)
                    if not rev:
                        kept.append(item)
                        continue
                    verdict = str(rev.get("verdict") or "").strip().lower()
                    explanation = str(rev.get("explanation") or item["explanation"]).strip()[:280]
                    if verdict == "not_a_conflict":
                        continue
                    if verdict == "context_or_timeframe_difference":
                        temporal_notes.append({
                            "claim_1": item["claim_1"],
                            "claim_2": item["claim_2"],
                            "source_1": item["source_1"],
                            "source_2": item["source_2"],
                            "domain_1": item["domain_1"],
                            "domain_2": item["domain_2"],
                            "population_comparison": str(rev.get("population_comparison") or "")[:160],
                            "methodology_comparison": str(rev.get("methodology_comparison") or "")[:160],
                            "timeframe_comparison": str(rev.get("timeframe_comparison") or "")[:160],
                            "outcome_comparison": str(rev.get("outcome_comparison") or "")[:160],
                            "reason": explanation,
                        })
                        continue
                    item["status"] = "likely_contradiction"
                    item["severity"] = str(rev.get("severity") or item["severity"]).lower()
                    item["population_comparison"] = str(rev.get("population_comparison") or "")[:160]
                    item["methodology_comparison"] = str(rev.get("methodology_comparison") or "")[:160]
                    item["timeframe_comparison"] = str(rev.get("timeframe_comparison") or "")[:160]
                    item["outcome_comparison"] = str(rev.get("outcome_comparison") or "")[:160]
                    item["explanation"] = explanation
                    kept.append(item)
                confirmed_or_likely = kept
        else:
            # No keyword-overlap candidate was found; scan top independent claims semantically!
            claim_by_id = {str(c.get("claim_id")): c for c in limited_claims[:16] if c.get("claim_id")}
            lines = [
                f"- {c.get('claim_id')} [{c.get('source_id')}|{c.get('source_domain') or get_root_domain(c.get('source_url', ''))}|pub:{c.get('published_date') or 'unknown'}]: {c.get('claim', '')}"
                for c in limited_claims[:16]
                if c.get("claim_id")
            ]
            prompt = (
                f"Research Question: {question}\n{scope_line}\n"
                "Scan these claims from independent domains for any GENUINE semantic contradictions "
                "(even if worded differently). Return an empty list if sources broadly agree or address different aspects/years.\n\n"
                + "\n".join(lines)
                + "\n\nReturn ONLY valid JSON:\n"
                '{"conflicts": [{"claim_1_id": "C1", "claim_2_id": "C5", "severity": "medium", "explanation": "brief reason"}]}'
            )
            llm_res = generate_json(
                prompt=prompt,
                system_prompt="You are GARUDA's Contradiction Detection Agent. Flag only genuine disagreements on the same subject and scope. Return strict JSON.",
                temperature=0.1,
                max_tokens=600,
                tracker=tracker,
                stage="contradiction_review",
            )
            if llm_res.ok and isinstance(llm_res.data, dict):
                analysis_mode = f"llm ({llm_res.provider}:{llm_res.model})"
                for item in llm_res.data.get("conflicts") or []:
                    if not isinstance(item, dict):
                        continue
                    c1 = claim_by_id.get(str(item.get("claim_1_id") or "").strip().upper())
                    c2 = claim_by_id.get(str(item.get("claim_2_id") or "").strip().upper())
                    if not c1 or not c2:
                        continue
                    d1 = c1.get("source_domain") or get_root_domain(c1.get("source_url", ""))
                    d2 = c2.get("source_domain") or get_root_domain(c2.get("source_url", ""))
                    k1 = c1.get("independence_key") or get_independence_key(c1)
                    k2 = c2.get("independence_key") or get_independence_key(c2)
                    if not k1 or not k2 or k1 == k2:
                        continue
                    confirmed_or_likely.append({
                        "claim_1_id": c1.get("claim_id"),
                        "claim_2_id": c2.get("claim_id"),
                        "claim_1": c1.get("claim", ""),
                        "claim_2": c2.get("claim", ""),
                        "source_1_id": c1.get("source_id"),
                        "source_2_id": c2.get("source_id"),
                        "source_1": c1.get("source_url"),
                        "source_2": c2.get("source_url"),
                        "domain_1": d1,
                        "domain_2": d2,
                        "published_date_1": c1.get("published_date"),
                        "published_date_2": c2.get("published_date"),
                        "similarity_score": 0.0,
                        "conflict_reasons": ["Semantic contradiction detected by LLM"],
                        "severity": str(item.get("severity") or "medium").lower(),
                        "status": "likely_contradiction",
                        "explanation": str(item.get("explanation") or "").strip()[:280],
                    })

    note = (
        f"Contradiction review assisted by {analysis_mode}. Human verification is still advised for high-stakes decisions."
        if analysis_mode.startswith("llm")
        else "Heuristic conflict candidates only (no LLM active). Verify context, scope, and dates before treating as confirmed contradictions."
    )

    return {
        "total_pairs_compared": compared_pairs,
        "total_pairs_flagged": len(confirmed_or_likely),
        "temporal_differences_separated": len(temporal_notes),
        "results": confirmed_or_likely,
        "temporal_notes": temporal_notes[:8],
        "analysis_mode": analysis_mode,
        "note": note,
    }
