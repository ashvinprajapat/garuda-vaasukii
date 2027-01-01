import re
from itertools import combinations
from typing import Any, Optional

from backend.services.llm_service import LLMUsageTracker, generate_json, sanitize_untrusted_text
from backend.services.url_utils import (
    content_tokens,
    extract_numbers,
    extract_years,
    get_independence_key,
    get_root_domain,
    jaccard_similarity,
)

NEGATIONS = {
    "not", "no", "never", "without", "cannot", "can't", "isn't",
    "wasn't", "doesn't", "didn't", "aren't", "won't", "neither", "unlikely", "unable",
}


def tokenize(text: str) -> set[str]:
    return content_tokens(text, use_stemming=True)


def _has_negation(text: str) -> bool:
    words = set(re.findall(r"\b[\w']+\b", (text or "").lower()))
    return bool(words & NEGATIONS)


def compare_evidence(
    claims: list[dict[str, Any]],
    question: str = "",
    use_llm: bool = False,
    tracker: Optional[LLMUsageTracker] = None,
) -> dict[str, Any]:
    """
    Compare claims across sources:
    - Excludes comparisons within the SAME root domain (not independent!).
    - Flags near-verbatim copied/syndicated repeats so they are NOT counted as independent confirmation.
    - Separates agreements, temporal shifts (different years), and possible conflicts.
    """
    comparisons: list[dict[str, Any]] = []
    agreements: list[dict[str, Any]] = []
    syndicated_repeats: list[dict[str, Any]] = []
    possible_conflicts: list[dict[str, Any]] = []
    temporal_shifts: list[dict[str, Any]] = []

    for first, second in combinations(claims[:40], 2):
        url1 = first.get("source_url", "")
        url2 = second.get("source_url", "")
        domain1 = first.get("source_domain") or get_root_domain(url1)
        domain2 = second.get("source_domain") or get_root_domain(url2)
        indep1 = first.get("independence_key") or get_independence_key(first)
        indep2 = second.get("independence_key") or get_independence_key(second)

        # Do not compare claims from the same underlying publication or same web root domain.
        if not indep1 or not indep2 or indep1 == indep2:
            continue

        text1 = first.get("claim", "").strip()
        text2 = second.get("claim", "").strip()
        if not text1 or not text2:
            continue

        words1 = tokenize(text1)
        words2 = tokenize(text2)
        similarity = jaccard_similarity(words1, words2)

        if similarity < 0.28:
            continue

        # Detect syndicated / copy-pasted text repeating the same sentence across domains.
        is_copied_repeat = similarity >= 0.80 or text1.lower() == text2.lower()

        years1 = extract_years(text1)
        years2 = extract_years(text2)
        nums1 = extract_numbers(text1, exclude_years=True)
        nums2 = extract_numbers(text2, exclude_years=True)
        neg1 = _has_negation(text1)
        neg2 = _has_negation(text2)

        conflict_reasons = []
        relationship = "corroborating"

        if is_copied_repeat:
            relationship = "possible_syndicated_repeat"
        else:
            different_years = bool(years1 and years2 and years1 != years2)
            if nums1 and nums2 and nums1 != nums2:
                if different_years:
                    relationship = "temporal_difference"
                    conflict_reasons.append(f"Different values across different years ({sorted(years1)} vs {sorted(years2)})")
                else:
                    conflict_reasons.append("Different numerical values")
            if neg1 != neg2:
                conflict_reasons.append("Negation difference detected")

            if conflict_reasons and relationship != "temporal_difference":
                relationship = "possible_conflict"

        entry = {
            "claim_1_id": first.get("claim_id"),
            "claim_2_id": second.get("claim_id"),
            "claim_1": text1,
            "claim_2": text2,
            "source_1_id": first.get("source_id"),
            "source_2_id": second.get("source_id"),
            "source_1": url1,
            "source_2": url2,
            "domain_1": domain1,
            "domain_2": domain2,
            "similarity": round(similarity, 3),
            "relationship": relationship,
            "independent_confirmation": relationship == "corroborating",
            "status": (
                "possible_conflict_needs_review"
                if relationship == "possible_conflict"
                else (
                    "copied_or_syndicated_not_independent"
                    if relationship == "possible_syndicated_repeat"
                    else (
                        "temporal_shift_check_dates"
                        if relationship == "temporal_difference"
                        else "corroborating_across_domains"
                    )
                )
            ),
            "reasons": conflict_reasons,
        }

        comparisons.append(entry)
        if relationship == "possible_conflict":
            possible_conflicts.append(entry)
        elif relationship == "possible_syndicated_repeat":
            syndicated_repeats.append(entry)
        elif relationship == "temporal_difference":
            temporal_shifts.append(entry)
        else:
            agreements.append(entry)

    # Sort most informative pairs first
    possible_conflicts.sort(key=lambda x: x["similarity"], reverse=True)
    agreements.sort(key=lambda x: x["similarity"], reverse=True)
    comparisons = (possible_conflicts + temporal_shifts + syndicated_repeats + agreements)[:30]

    summary_note = (
        "Root-domain independence checked. Near-verbatim repeats across different sites are flagged "
        "as possible syndicated copies and NOT counted as independent confirmation."
    )
    analysis_mode = "heuristic_fallback"

    unique_sources = {
        (c.get("independence_key") or get_independence_key(c))
        for c in claims[:40]
        if (c.get("independence_key") or get_independence_key(c))
    }

    if use_llm and len(unique_sources) >= 2 and claims:
        claim_by_id = {str(c.get("claim_id")): c for c in claims[:20] if c.get("claim_id")}
        claim_lines = [
            f"- {c.get('claim_id')} [{c.get('source_id')}|{c.get('source_domain') or get_root_domain(c.get('source_url', ''))}|pub:{c.get('published_date') or 'unknown'}]: {sanitize_untrusted_text(c.get('claim', ''), 400)}"
            for c in claims[:18]
            if c.get("claim_id")
        ]
        prompt = (
            f"Question: {question}\n\n"
            "Compare claims from DIFFERENT independent domains below.\n"
            "Find meaningful relationships EVEN WHEN WORDING DIFFERS (do not rely on matching keywords!).\n"
            "Labels:\n"
            "- corroborating: genuinely agrees on the same fact from independent sources\n"
            "- possible_conflict: disagrees on a number, requirement, or conclusion in the same scope/timeframe\n"
            "- temporal_difference: differs because the claims refer to different years/dates\n"
            "- possible_syndicated_repeat: copies/paraphrases the same sentence OR repeats the same single original source\n"
            "Skip unrelated pairs. Ignore pairs from the same domain.\n\n"
            + "\n".join(claim_lines)
            + "\n\nReturn ONLY valid JSON:\n"
            '{"pairs": [{"claim_1_id": "C1", "claim_2_id": "C5", "relationship": "corroborating", "explanation": "brief semantic reason"}]}'
        )
        llm_res = generate_json(
            prompt=prompt,
            system_prompt="You are GARUDA's Semantic Evidence Comparison Agent. Compare meaning across differently worded claims from independent domains. Return strict JSON.",
            temperature=0.1,
            max_tokens=900,
            tracker=tracker,
            stage="evidence_comparison",
        )
        if llm_res.ok and isinstance(llm_res.data, dict):
            analysis_mode = f"llm ({llm_res.provider}:{llm_res.model})"
            existing_by_key = {
                tuple(sorted([str(c.get("claim_1_id") or ""), str(c.get("claim_2_id") or "")])): c
                for c in comparisons
            }
            valid_rels = {"corroborating", "possible_conflict", "temporal_difference", "possible_syndicated_repeat"}

            for item in llm_res.data.get("pairs") or []:
                if not isinstance(item, dict):
                    continue
                id1 = str(item.get("claim_1_id") or "").strip().upper()
                id2 = str(item.get("claim_2_id") or "").strip().upper()
                rel = str(item.get("relationship") or "").strip().lower()
                if not id1 or not id2 or id1 == id2 or rel not in valid_rels:
                    continue
                c1 = claim_by_id.get(id1)
                c2 = claim_by_id.get(id2)
                if not c1 or not c2:
                    continue
                d1 = c1.get("source_domain") or get_root_domain(c1.get("source_url", ""))
                d2 = c2.get("source_domain") or get_root_domain(c2.get("source_url", ""))
                k1 = c1.get("independence_key") or get_independence_key(c1)
                k2 = c2.get("independence_key") or get_independence_key(c2)
                if not k1 or not k2 or k1 == k2:
                    continue

                key = tuple(sorted([id1, id2]))
                explanation = str(item.get("explanation") or "").strip()[:240]
                if key in existing_by_key:
                    entry = existing_by_key[key]
                    entry["relationship"] = rel
                    entry["independent_confirmation"] = (rel == "corroborating")
                    entry["llm_explanation"] = explanation
                else:
                    new_entry = {
                        "claim_1_id": id1,
                        "claim_2_id": id2,
                        "claim_1": c1.get("claim", ""),
                        "claim_2": c2.get("claim", ""),
                        "source_1_id": c1.get("source_id"),
                        "source_2_id": c2.get("source_id"),
                        "source_1": c1.get("source_url", ""),
                        "source_2": c2.get("source_url", ""),
                        "domain_1": d1,
                        "domain_2": d2,
                        "similarity": round(jaccard_similarity(tokenize(c1.get("claim", "")), tokenize(c2.get("claim", ""))), 3),
                        "relationship": rel,
                        "independent_confirmation": (rel == "corroborating"),
                        "status": f"llm_{rel}",
                        "reasons": [explanation] if explanation else [],
                        "llm_explanation": explanation,
                    }
                    comparisons.append(new_entry)
                    existing_by_key[key] = new_entry

            # Rebuild buckets after semantic comparison
            agreements = [c for c in comparisons if c["relationship"] == "corroborating"]
            possible_conflicts = [c for c in comparisons if c["relationship"] == "possible_conflict"]
            temporal_shifts = [c for c in comparisons if c["relationship"] == "temporal_difference"]
            syndicated_repeats = [c for c in comparisons if c["relationship"] == "possible_syndicated_repeat"]
            summary_note = f"Semantic cross-domain comparison performed by {analysis_mode} (including paraphrased claims)."

    return {
        "total_pairs_compared": len(comparisons),
        "corroborating_count": len(agreements),
        "syndicated_repeat_count": len(syndicated_repeats),
        "temporal_difference_count": len(temporal_shifts),
        "possible_conflict_count": len(possible_conflicts),
        "comparisons": comparisons,
        "corroborations": agreements[:12],
        "syndicated_repeats": syndicated_repeats[:10],
        "temporal_shifts": temporal_shifts[:10],
        "possible_conflicts": possible_conflicts[:12],
        "analysis_mode": analysis_mode,
        "note": summary_note,
    }
