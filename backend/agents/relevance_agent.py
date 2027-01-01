from typing import Any, Optional

from backend.services.llm_service import LLMUsageTracker, generate_json, sanitize_untrusted_text
from backend.services.url_utils import content_tokens


def assess_relevance(question: str, source: dict[str, Any]) -> dict[str, Any]:
    """
    Assess relevance using stemmed topic tokens (preserving research intent words
    like 'cure', 'risks', 'benefits', 'causes') with title weighting.
    """
    topic_words = content_tokens(question, use_stemming=True)
    title_words = content_tokens(source.get("title", ""), use_stemming=True)
    body_text = " ".join([
        source.get("snippet", ""),
        source.get("meta_description", ""),
        (source.get("content", "") or "")[:6000],
    ])
    body_words = content_tokens(body_text, use_stemming=True)
    all_source_words = title_words | body_words

    if not topic_words:
        return {
            "title": source.get("title", "Unknown"),
            "url": source.get("url", ""),
            "relevance_score": 0.0,
            "matched_topics": [],
            "missing_topics": [],
            "relevant": False,
            "method": "heuristic_fallback",
            "reason": "Query had no searchable terms.",
            "status": "rejected",
        }

    matched = topic_words & all_source_words
    title_matched = topic_words & title_words

    coverage = len(matched) / len(topic_words)
    title_bonus = 0.15 * (len(title_matched) / len(topic_words))
    score = min(1.0, coverage + title_bonus)

    # Also reject extremely thin pages (< 120 chars of extracted text).
    content_len = len((source.get("content") or "").strip())
    is_thin = content_len < 120

    relevant = (not is_thin) and bool(matched) and coverage >= 0.40

    if is_thin:
        reason = "Extracted content is too short/thin to be reliable."
    elif relevant:
        reason = f"Matched {len(matched)}/{len(topic_words)} topic terms (title hits: {len(title_matched)})."
    else:
        reason = f"Low topic match ({len(matched)}/{len(topic_words)} terms matched)."

    return {
        "title": source.get("title", "Unknown"),
        "url": source.get("url", ""),
        "relevance_score": round(score, 3),
        "coverage_ratio": round(coverage, 3),
        "matched_topics": sorted(matched),
        "missing_topics": sorted(topic_words - matched),
        "relevant": relevant,
        "method": "heuristic_fallback",
        "reason": reason,
        "status": "relevant" if relevant else "rejected",
    }


def filter_relevant_sources(
    question: str,
    sources: list[dict[str, Any]],
    use_llm: bool = True,
    tracker: Optional[LLMUsageTracker] = None,
    scope_summary: str = "",
    excluded_scope: Optional[list[str]] = None,
) -> dict[str, Any]:
    """
    Filter relevant vs irrelevant sources. Uses a single batched free-LLM call
    when available to assess semantic relevance (handling synonyms & scope),
    else improved stemmed keyword scoring.
    """
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    heuristic_results: list[dict[str, Any]] = []

    for idx, source in enumerate(sources, 1):
        res = assess_relevance(question, source)
        res["_idx"] = idx
        heuristic_results.append(res)

    method_used = "heuristic_fallback"

    if use_llm and sources:
        source_summaries = []
        for idx, source in enumerate(sources, 1):
            snippet = sanitize_untrusted_text((source.get("content") or "")[:1200].replace("\n", " "), 1200)
            sections = sorted({
                str(b.get("section") or "").strip()
                for b in (source.get("block_sections") or [])
                if isinstance(b, dict) and str(b.get("section") or "").strip()
            })[:8]
            sec_line = f"\n   Headings: {', '.join(sections)}" if sections else ""
            source_summaries.append(
                f"{idx}. Title: {source.get('title', 'Unknown')}\n"
                f"   URL: {source.get('url', '')}{sec_line}\n"
                f"   Excerpt: {snippet}"
            )
        scope_line = f"Intended Scope: {scope_summary}\n" if scope_summary else ""
        excl_line = f"Excluded/Unrelated Scope: {', '.join(excluded_scope)}\n" if excluded_scope else ""
        prompt = (
            f"Research Question: {question}\n"
            f"{scope_line}{excl_line}\n"
            "Evaluate SEMANTIC relevance of each source to the user's actual intent.\n"
            "Rules:\n"
            "- Do NOT reject a relevant source just because it uses synonyms or different terminology (e.g., 'joining criteria' = 'admission eligibility').\n"
            "- Reject login walls, generic homepages, pure ads, or pages solely about excluded/unrelated programmes.\n\n"
            + "\n\n".join(source_summaries)
            + "\n\nReturn ONLY valid JSON:\n"
            '{"assessments": [{"index": 1, "relevant": true, "score": 0.85, "reason": "short semantic explanation"}]}'
        )
        llm_res = generate_json(
            prompt=prompt,
            system_prompt="You are GARUDA's Semantic Relevance Agent. Judge meaning and intent, not keyword overlap. Return valid JSON only.",
            temperature=0.1,
            max_tokens=700,
            tracker=tracker,
            stage="relevance_filtering",
        )
        if llm_res.ok and isinstance(llm_res.data, dict):
            by_idx = {}
            for item in llm_res.data.get("assessments") or []:
                if isinstance(item, dict) and isinstance(item.get("index"), int):
                    by_idx[item["index"]] = item
            if by_idx:
                method_used = f"llm ({llm_res.provider}:{llm_res.model})"
                for idx, res in enumerate(heuristic_results, 1):
                    override = by_idx.get(idx)
                    if override:
                        llm_score = override.get("score")
                        try:
                            score_val = max(0.0, min(1.0, float(llm_score)))
                        except (TypeError, ValueError):
                            score_val = res["relevance_score"]
                        rel_val = bool(override.get("relevant", score_val >= 0.45))
                        # Never accept an empty/ultra-thin page even if title sounds relevant.
                        if len((sources[idx - 1].get("content") or "").strip()) < 100:
                            rel_val = False
                            score_val = min(score_val, 0.2)
                        res["relevant"] = rel_val
                        res["relevance_score"] = round(score_val, 3)
                        res["status"] = "relevant" if rel_val else "rejected"
                        res["method"] = method_used
                        if override.get("reason"):
                            res["reason"] = str(override["reason"]).strip()[:180]

    for source, res in zip(sources, heuristic_results):
        res.pop("_idx", None)
        source["relevance"] = res
        if res["relevant"]:
            accepted.append(source)
        else:
            rejected.append(res)

    # Sort accepted sources by relevance score descending
    accepted.sort(key=lambda s: s.get("relevance", {}).get("relevance_score", 0), reverse=True)

    note = (
        "Semantic relevance evaluated using configured free LLM."
        if method_used.startswith("llm")
        else "Stemmed keyword + title relevance estimate (no LLM active)."
    )

    return {
        "relevant_sources": accepted,
        "rejected_sources": rejected,
        "total_checked": len(sources),
        "total_relevant": len(accepted),
        "total_rejected": len(rejected),
        "analysis_mode": method_used,
        "note": note,
    }