from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Any, Callable, Optional

from backend.agents.contradiction_agent import detect_contradictions
from backend.agents.evidence_agent import extract_evidence
from backend.agents.evidence_comparison_agent import compare_evidence
from backend.agents.extraction_agent import extract_academic_source, extract_webpage
from backend.agents.planner import create_research_plan
from backend.agents.query_agent import understand_query
from backend.agents.relevance_agent import filter_relevant_sources
from backend.agents.report_agent import generate_report
from backend.agents.search_agent import search_institutional_web
from backend.agents.source_quality_agent import analyse_sources
from backend.agents.verification_agent import verify_claims
from backend.services.config import get_settings
from backend.services.llm_service import LLMUsageTracker, get_llm_status
from backend.services.url_utils import canonicalize_url, get_root_domain
from backend.sources.base import AcademicSource
from backend.sources.registry import (
    deduplicate_sources,
    search_academic_sources,
    select_sources_for_query,
)

ProgressCallback = Optional[Callable[[dict[str, Any]], None]]


def _emit(
    callback: ProgressCallback,
    stage: str,
    label: str,
    percent: int,
    detail: str = "",
    data: Any = None,
) -> None:
    if callback is None:
        return
    event: dict[str, Any] = {
        "stage": stage,
        "label": label,
        "percent": percent,
        "detail": detail,
        "timestamp": datetime.now().isoformat(),
    }
    if data is not None:
        event["data"] = data
    callback(event)


def _fetch_single_web_source(result: dict[str, Any]) -> tuple[Optional[dict[str, Any]], Optional[dict[str, Any]]]:
    url = result.get("url", "")
    try:
        extracted = extract_webpage(url, resolve_dns=True)
        content = (extracted.get("content") or "").strip()
        if not content:
            return None, {"url": url, "title": result.get("title", "Unknown"), "reason": "No readable text found"}
        source_obj = {
            "title": extracted.get("title") or result.get("title") or "Untitled",
            "url": extracted.get("final_url") or url,
            "original_url": url,
            "canonical_url": extracted.get("canonical_url") or canonicalize_url(url),
            "domain": extracted.get("domain") or get_root_domain(url),
            "snippet": result.get("snippet", ""),
            "meta_description": extracted.get("meta_description", ""),
            "content": content,
            "content_blocks": extracted.get("content_blocks", []),
            "block_sections": extracted.get("block_sections", []),
            "content_length": extracted.get("content_length", len(content)),
            "content_access": "full_text_html",
            "published_date": extracted.get("published_date"),
            "modified_date": extracted.get("modified_date"),
            "date_source": extracted.get("date_source"),
            "author": extracted.get("author"),
            "authors": [extracted["author"]] if extracted.get("author") else [],
            "publisher": extracted.get("publisher"),
            "provider": "duckduckgo",
            "providers": ["duckduckgo"],
            "open_access_status": "open_access",
            "discovery_role": "secondary_web",
            "matched_query": result.get("matched_query", ""),
            "cached": extracted.get("cached", False),
        }
        return source_obj, None
    except Exception as error:
        return None, {
            "url": url,
            "title": result.get("title", "Unknown"),
            "reason": str(error)[:220],
        }


def _extract_academic_batch(
    academic_records: list[AcademicSource],
    allow_full_text_fetch: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    extracted: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    if not academic_records:
        return extracted, failed

    workers = min(4, len(academic_records))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        future_map = {
            pool.submit(extract_academic_source, rec.to_dict(), allow_full_text_fetch): rec
            for rec in academic_records
        }
        for fut in as_completed(future_map):
            rec = future_map[fut]
            try:
                src_obj = fut.result()
                if (src_obj.get("content") or "").strip():
                    extracted.append(src_obj)
                else:
                    failed.append({
                        "url": rec.best_url(),
                        "title": rec.title,
                        "provider": rec.provider,
                        "reason": "Metadata-only record (no abstract or open-access full text returned by provider)",
                    })
            except Exception as err:
                failed.append({
                    "url": rec.best_url(),
                    "title": rec.title,
                    "provider": rec.provider,
                    "reason": str(err)[:220],
                })
    return extracted, failed


def _compact_sources_for_response(sources: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Trim large full-page text arrays before sending JSON to the browser."""
    compact = []
    for s in sources:
        content = s.get("content") or ""
        abstract = s.get("abstract") or ""
        compact.append({
            "source_id": s.get("source_id"),
            "title": s.get("title"),
            "url": s.get("url"),
            "landing_page_url": s.get("landing_page_url") or s.get("url"),
            "full_text_url": s.get("full_text_url"),
            "domain": s.get("domain"),
            "provider": s.get("provider"),
            "providers": s.get("providers") or ([s.get("provider")] if s.get("provider") else []),
            "provider_ids": s.get("provider_ids") or {},
            "doi": s.get("doi"),
            "pmid": s.get("pmid"),
            "pmcid": s.get("pmcid"),
            "arxiv_id": s.get("arxiv_id"),
            "openalex_id": s.get("openalex_id"),
            "journal": s.get("journal"),
            "publisher": s.get("publisher"),
            "authors": s.get("authors") or [],
            "author": s.get("author"),
            "institutions": s.get("institutions") or [],
            "citation_count": s.get("citation_count"),
            "open_access_status": s.get("open_access_status", "unknown"),
            "license_information": s.get("license_information"),
            "content_access": s.get("content_access", "metadata_only"),
            "peer_review_status": (s.get("credibility") or {}).get("peer_review_status") or s.get("peer_review_status", "unknown"),
            "retraction_status": (s.get("credibility") or {}).get("retraction_status") or s.get("retraction_status", "unknown"),
            "source_type": s.get("source_type"),
            "source_category": s.get("source_category"),
            "discovery_role": s.get("discovery_role", "primary"),
            "snippet": s.get("snippet", ""),
            "abstract": abstract[:1400] if abstract else None,
            "excerpt": (abstract[:420] or s.get("meta_description") or content[:420]).replace("\n", " ").strip(),
            "content_length": s.get("content_length", len(content)),
            "published_date": s.get("published_date"),
            "publication_year": s.get("publication_year"),
            "modified_date": s.get("modified_date"),
            "date_source": s.get("date_source"),
            "matched_query": s.get("matched_query", ""),
            "cached": s.get("cached", False),
            "relevance": s.get("relevance"),
            "credibility": s.get("credibility"),
            "freshness": s.get("freshness"),
        })
    return compact


def _build_replan_query(cleaned_question: str, topics: list[str]) -> str:
    """Create a broader academic search query when initial pass yields insufficient evidence."""
    if len(topics) >= 2:
        return " ".join(topics[:4])
    words = [w for w in cleaned_question.rstrip("?").split() if len(w) > 3]
    return " ".join(words[:5]) or cleaned_question


def run_research(
    question: str,
    max_sources: Optional[int] = None,
    use_llm: bool = True,
    progress_callback: ProgressCallback = None,
) -> dict[str, Any]:
    """
    Execute GARUDA's full academic-first multi-agent research workflow:
      Query Understanding -> Planning -> Source Selection -> Parallel Academic Search
      -> Deduplication & Ranking -> Extraction -> (Bounded Re-plan if needed)
      -> Relevance & Quality -> Evidence Extraction -> Comparison
      -> Counter-Evidence Search -> Contradiction Detection -> Claim Verification -> Report.
    """
    if not question or not question.strip():
        raise ValueError("Research question cannot be empty")

    settings = get_settings()
    fetch_limit = max(2, min(12, max_sources or settings.max_sources_to_fetch))
    max_replans = settings.max_replan_iterations
    started_at = datetime.now()
    tracker = LLMUsageTracker()

    llm_status = get_llm_status()
    llm_active = bool(use_llm and llm_status["mode"] == "llm_assisted")

    # 1. Query Understanding Agent
    _emit(progress_callback, "query_agent", "Understanding research question", 6,
          "Cleaning phrasing, detecting research intent, subject area, and timeframe.")
    query_analysis = understand_query(question.strip(), use_llm=llm_active, tracker=tracker)
    cleaned_question = query_analysis["cleaned_query"]
    time_sensitive = bool(query_analysis.get("time_sensitive"))
    subject_area = query_analysis.get("subject_area", "general")
    scope_summary = query_analysis.get("scope_summary", "")
    excluded_scope = query_analysis.get("excluded_scope") or []

    # 2. Research Planner Agent
    _emit(progress_callback, "planner", "Preparing search queries", 14,
          f"Intent: {query_analysis['intent'].replace('_', ' ')} | Subject: {subject_area.replace('_', ' ')}. Generating sub-questions & counter-queries.",
          data={"query_analysis": query_analysis})
    plan = create_research_plan(
        cleaned_question,
        query_analysis=query_analysis,
        use_llm=llm_active,
        tracker=tracker,
    )
    search_queries = (plan.get("search_queries") or [cleaned_question])[:settings.max_search_queries]
    counter_queries = (plan.get("counter_evidence_queries") or [])[:2]

    # 3. Source Selection (smart subject-area routing)
    routing = select_sources_for_query(
        cleaned_question,
        subject_area=subject_area,
        intent=query_analysis.get("intent", ""),
    )
    selected_providers: list[str] = routing["providers"]
    _emit(progress_callback, "source_selection", "Selecting academic databases", 20,
          routing["rationale"],
          data={"routing": routing})

    # 4. Parallel Academic Search (with per-provider SSE events & fault isolation)
    def _on_provider_progress(stage: str, label: str, detail: str, local_pct: int) -> None:
        scaled = 22 + int((local_pct / 100.0) * 20)
        _emit(progress_callback, stage, label, scaled, detail)

    acad_result = search_academic_sources(
        queries=search_queries,
        providers=selected_providers,
        question=cleaned_question,
        max_per_provider_query=settings.max_results_per_query,
        max_total=fetch_limit + 4,
        discovery_role="primary",
        progress_callback=_on_provider_progress,
    )

    academic_records: list[AcademicSource] = list(acad_result["sources"])
    provider_summary: dict[str, dict[str, Any]] = dict(acad_result["provider_summary"])
    all_provider_logs: list[dict[str, Any]] = list(acad_result["provider_logs"])
    total_duplicates_removed = acad_result["duplicates_removed"]
    raw_academic_count = acad_result["raw_count"]
    failed_providers = list(acad_result["failed_providers"])

    # Secondary institutional web discovery ONLY when policy/institutional (needs .gov/.edu)
    # or when academic APIs returned fewer than 4 records. Avoids slow DuckDuckGo retries on rich academic hits!
    web_candidates: list[dict[str, Any]] = []
    web_logs: list[dict[str, Any]] = []
    excluded_ugc_count = 0
    needs_web = (
        routing.get("subject_area") == "policy_institutional"
        or len(academic_records) < 4
    )
    if settings.enable_secondary_web and routing["include_secondary_web"] and needs_web:
        _emit(progress_callback, "search_agent", "Checking official institutional web reports", 44,
              "Secondary discovery via DuckDuckGo (excluding Wikipedia, Reddit, Quora, blogs).")
        web_res = search_institutional_web(
            queries=search_queries[:2],
            max_results_per_query=4,
            max_total=3 if academic_records else min(5, fetch_limit),
        )
        web_candidates = web_res.get("results", [])
        web_logs = web_res.get("query_logs", [])
        excluded_ugc_count = web_res.get("excluded_ugc_count", 0)

    _emit(progress_callback, "deduplication", "Combining & deduplicating research records", 48,
          f"Merged {raw_academic_count} academic record(s) into {len(academic_records)} unique publication(s) ({total_duplicates_removed} duplicate(s) removed).")

    # 5. Document Extraction (OA XML / OA PDF / Abstract-only + secondary HTML)
    _emit(progress_callback, "extraction_agent", "Extracting abstracts & accessible full text", 52,
          f"Processing {min(len(academic_records), fetch_limit)} academic record(s) and {len(web_candidates)} institutional web source(s).")

    extracted_sources: list[dict[str, Any]] = []
    failed_sources: list[dict[str, Any]] = []

    acad_extracted, acad_failed = _extract_academic_batch(
        academic_records[:fetch_limit],
        allow_full_text_fetch=True,
    )
    extracted_sources.extend(acad_extracted)
    failed_sources.extend(acad_failed)

    if web_candidates:
        workers = min(3, len(web_candidates))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_fetch_single_web_source, item) for item in web_candidates]
            for fut in as_completed(futs):
                src_obj, err_obj = fut.result()
                if src_obj:
                    extracted_sources.append(src_obj)
                elif err_obj:
                    failed_sources.append(err_obj)

    # 6. Bounded Re-Planning Loop if initial evidence is insufficient
    replan_iterations = 0
    seen_canon = {s.get("canonical_url") for s in extracted_sources if s.get("canonical_url")}
    while len(extracted_sources) < 3 and replan_iterations < max_replans:
        replan_iterations += 1
        broader_q = _build_replan_query(cleaned_question, query_analysis.get("topics") or [])
        _emit(progress_callback, "replanning", f"Refining search plan (iteration {replan_iterations}/{max_replans})", 58,
              f"Initial retrieval returned {len(extracted_sources)} usable source(s). Broadening query to \"{broader_q}\".")
        replan_providers = list(dict.fromkeys(selected_providers + ["openalex", "crossref"]))
        extra_res = search_academic_sources(
            queries=[broader_q],
            providers=replan_providers,
            question=cleaned_question,
            max_per_provider_query=settings.max_results_per_query,
            max_total=fetch_limit,
            discovery_role="replan",
        )
        all_provider_logs.extend(extra_res["provider_logs"])
        combined_records, extra_dups = deduplicate_sources(academic_records + extra_res["sources"])
        total_duplicates_removed += extra_dups
        existing_ids = {r.source_id for r in academic_records}
        new_records = [r for r in combined_records if r.source_id not in existing_ids]
        academic_records = combined_records
        if new_records:
            new_ext, new_fail = _extract_academic_batch(new_records[:fetch_limit], allow_full_text_fetch=False)
            for s in new_ext:
                c = s.get("canonical_url")
                if c and c in seen_canon:
                    continue
                if c:
                    seen_canon.add(c)
                extracted_sources.append(s)
            failed_sources.extend(new_fail)
        else:
            break

    # 7. Relevance Filtering
    _emit(progress_callback, "relevance_agent", "Filtering relevant research sources", 64,
          f"Evaluating relevance of {len(extracted_sources)} extracted source(s).")
    relevance_analysis = filter_relevant_sources(
        cleaned_question,
        extracted_sources,
        use_llm=llm_active,
        tracker=tracker,
        scope_summary=scope_summary,
        excluded_scope=excluded_scope,
    )
    relevant_sources = relevance_analysis["relevant_sources"]

    # Assign stable sequential IDs (S1, S2, ...) AFTER relevance filtering
    for idx, src in enumerate(relevant_sources, 1):
        src["source_id"] = f"S{idx}"

    # 8. Source Quality & Trust Assessment (Categories A-F, peer-review & retraction status)
    _emit(progress_callback, "source_quality_agent", "Assessing source quality & peer-review status", 71,
          f"Classifying {len(relevant_sources)} source(s) using Categories A–F, DOI/venue metadata, and retraction checks.")
    source_analysis = analyse_sources(
        relevant_sources,
        time_sensitive=time_sensitive,
        question=cleaned_question,
        scope_summary=scope_summary,
        use_llm=llm_active,
        tracker=tracker,
    )

    # 9. Evidence Extraction
    _emit(progress_callback, "evidence_agent", "Extracting evidence passages", 77,
          "Extracting traceable claims linked to exact passages, sections, and publication metadata.")
    evidence = extract_evidence(
        relevant_sources,
        question=cleaned_question,
        use_llm=llm_active,
        tracker=tracker,
        scope_summary=scope_summary,
        excluded_scope=excluded_scope,
    )
    claims = evidence.get("claims", [])

    # 10. Counter-Evidence Search (actively search for opposing/null findings!)
    counter_evidence_summary = {
        "queries_executed": [],
        "new_sources_added": 0,
        "provider_logs": [],
    }
    if counter_queries and len(relevant_sources) < 12:
        _emit(progress_callback, "counter_evidence", "Searching for counter-evidence", 82,
              f"Actively checking academic databases for null, negative, or conflicting findings: \"{counter_queries[0][:80]}\".")
        ce_res = search_academic_sources(
            queries=counter_queries[:1],
            providers=selected_providers[:2],  # Focus on top 2 primary DBs for speed
            question=counter_queries[0],
            max_per_provider_query=3,
            max_total=3,
            discovery_role="counter_evidence",
        )
        counter_evidence_summary["queries_executed"] = counter_queries[:1]
        counter_evidence_summary["provider_logs"] = ce_res["provider_logs"]
        all_provider_logs.extend(ce_res["provider_logs"])

        existing_keys = {
            (r.doi or r.pmid or r.arxiv_id or r.openalex_id or canonicalize_url(r.best_url()))
            for r in academic_records
        }
        ce_new_records = []
        for rec in ce_res["sources"]:
            k = rec.doi or rec.pmid or rec.arxiv_id or rec.openalex_id or canonicalize_url(rec.best_url())
            if k and k not in existing_keys:
                existing_keys.add(k)
                ce_new_records.append(rec)

        if ce_new_records:
            ce_ext, _ = _extract_academic_batch(ce_new_records[:2], allow_full_text_fetch=False)
            if ce_ext:
                ce_rel = filter_relevant_sources(
                    cleaned_question,
                    ce_ext,
                    use_llm=False,  # Keep free-tier LLM budget tight
                )["relevant_sources"]
                if ce_rel:
                    for src in ce_rel:
                        src["source_id"] = f"S{len(relevant_sources) + 1}"
                        src["discovery_role"] = "counter_evidence"
                        relevant_sources.append(src)
                    analyse_sources(ce_rel, time_sensitive=time_sensitive, question=cleaned_question, use_llm=False)
                    ce_ev = extract_evidence(ce_rel, question=cleaned_question, use_llm=False)
                    for idx_c, c_item in enumerate(ce_ev.get("claims", []), len(claims) + 1):
                        c_item["claim_id"] = f"C{idx_c}"
                        claims.append(c_item)
                    evidence["claims"] = claims
                    evidence["total_claims"] = len(claims)
                    counter_evidence_summary["new_sources_added"] = len(ce_rel)

    # 11. Evidence Comparison (independent publication check)
    _emit(progress_callback, "evidence_comparison_agent", "Comparing findings across independent studies", 87,
          f"Comparing {len(claims)} claim(s) across independent publications and excluding syndicated copies.")
    evidence_comparison = compare_evidence(
        claims,
        question=cleaned_question,
        use_llm=llm_active,
        tracker=tracker,
    )

    # 12. Contradiction Detection (population / method / timeframe / outcome comparison)
    _emit(progress_callback, "contradiction_agent", "Detecting contradictions & methodological differences", 91,
          "Separating genuine conflicts from differences in study population, methodology, or time period.")
    contradictions = detect_contradictions(
        claims,
        question=cleaned_question,
        use_llm=llm_active,
        tracker=tracker,
        scope_summary=scope_summary,
        comparison_result=evidence_comparison,
    )

    # 13. Claim Verification (deterministic citation & passage checks + 5 exact labels)
    _emit(progress_callback, "verification_agent", "Verifying claims & citations", 95,
          "Validating source IDs, passage existence, peer-review status, and assigning evidence labels.")
    verification = verify_claims(
        question=cleaned_question,
        claims=claims,
        sources=relevant_sources,
        comparison_result=evidence_comparison,
        contradiction_result=contradictions,
        use_llm=llm_active,
        tracker=tracker,
        scope_summary=scope_summary,
    )

    # 14. Report Generation
    _emit(progress_callback, "report_agent", "Preparing final cited report", 98,
          "Synthesizing structured report with validated original-source links and honest limitations.")
    report = generate_report(
        question=cleaned_question,
        sources=relevant_sources,
        evidence=evidence,
        verification=verification,
        contradictions=contradictions,
        query_analysis=query_analysis,
        plan=plan,
        evidence_comparison=evidence_comparison,
        use_llm=llm_active,
        tracker=tracker,
    )

    elapsed_seconds = round((datetime.now() - started_at).total_seconds(), 2)
    llm_usage = tracker.summary()
    overall_mode = "llm_assisted" if llm_usage["calls_succeeded"] > 0 else "heuristic_fallback"

    abstract_only_count = sum(1 for s in relevant_sources if s.get("content_access") == "abstract_only")
    full_text_count = sum(1 for s in relevant_sources if str(s.get("content_access", "")).startswith("full_text"))
    preprint_count = sum(1 for s in relevant_sources if s.get("source_category") == "B")

    limitations: list[str] = [
        "Source-quality scores reflect metadata estimates (venue, DOI, date, peer-review status) — NOT proof of truth.",
        "Always open the original publication links to verify high-stakes academic, medical, legal, or policy claims.",
    ]
    if abstract_only_count > 0:
        limitations.append(
            f"{abstract_only_count} source(s) were analysed from abstract only because open-access full text was unavailable ({full_text_count} full-text source(s) retrieved)."
        )
    if preprint_count > 0:
        limitations.append(
            f"{preprint_count} source(s) are preprints (Category B) and have not been confirmed as independently peer-reviewed."
        )
    if failed_providers:
        limitations.append(
            f"Some academic source API(s) failed during this run and were skipped safely: {', '.join(failed_providers)}."
        )
    if overall_mode == "heuristic_fallback":
        limitations.append(
            "No configured LLM API key succeeded for this run; deterministic heuristic mode was used for planning, comparison, verification, and report generation."
        )
    if llm_usage["errors"]:
        limitations.append(f"LLM fallback occurred during at least one step: {llm_usage['errors'][0]}")
    if not relevant_sources:
        limitations.append("No retrieved records passed relevance filtering; report reflects insufficient evidence.")
    if report.get("removed_invalid_citations"):
        limitations.append(
            f"Citation guard stripped invalid LLM citation marker(s): {', '.join(report['removed_invalid_citations'])}."
        )

    payload = {
        "project": "GARUDA",
        "version": "2.1.0",
        "question": cleaned_question,
        "original_question": question.strip(),
        "status": "research_completed",
        "analysis_mode": overall_mode,
        "elapsed_seconds": elapsed_seconds,
        "llm_status": llm_status,
        "llm_usage": llm_usage,
        "query_analysis": query_analysis,
        "research_plan": plan,
        "source_routing": routing,
        "academic_providers": provider_summary,
        "counter_evidence_summary": counter_evidence_summary,
        "replan_iterations": replan_iterations,
        "search_summary": {
            "queries_executed": search_queries,
            "counter_evidence_queries": counter_evidence_summary["queries_executed"],
            "query_logs": web_logs,
            "provider_logs": all_provider_logs,
            "providers_queried": selected_providers,
            "providers_failed": failed_providers,
            "raw_academic_records": raw_academic_count,
            "duplicates_removed": total_duplicates_removed,
            "excluded_ugc_count": excluded_ugc_count,
            "total_results": len(academic_records) + len(web_candidates),
            "unique_domains_found": verification.get("independent_domains_total", 0),
            "successfully_extracted": len(extracted_sources),
            "relevant_sources_used": len(relevant_sources),
            "abstract_only_count": abstract_only_count,
            "full_text_count": full_text_count,
            "rejected_irrelevant": len(relevance_analysis.get("rejected_sources", [])),
            "failed_extractions": len(failed_sources),
        },
        "sources": _compact_sources_for_response(relevant_sources),
        "source_analysis": source_analysis,
        "relevance_analysis": {
            "total_checked": relevance_analysis["total_checked"],
            "total_relevant": relevance_analysis["total_relevant"],
            "total_rejected": relevance_analysis["total_rejected"],
            "rejected_sources": relevance_analysis["rejected_sources"],
            "analysis_mode": relevance_analysis["analysis_mode"],
            "note": relevance_analysis["note"],
        },
        "evidence": evidence,
        "evidence_comparison": evidence_comparison,
        "contradictions": contradictions,
        "failed_sources": failed_sources,
        "verification": verification,
        "final_report": report,
        "limitations": limitations,
    }

    _emit(progress_callback, "completed", "Research completed", 100,
          f"Finished in {elapsed_seconds}s across {len(relevant_sources)} relevant source(s) ({total_duplicates_removed} duplicate(s) merged).")
    return payload
