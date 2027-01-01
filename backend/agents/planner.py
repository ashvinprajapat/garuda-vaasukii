from typing import Any, Optional

from backend.services.llm_service import LLMUsageTracker, generate_json


def _default_sub_questions(question: str, intent: str, topics: list[str]) -> list[str]:
    clean = question.strip().rstrip("?")
    topic_label = ", ".join(topics[:2]) if topics else clean

    if intent == "comparison":
        return [
            f"What are the verified strengths and evidence supporting each option in: {clean}?",
            f"What are the documented trade-offs, costs, or limitations in: {clean}?",
            f"Under what conditions or contexts does expert consensus favor one over the other?",
        ]
    if intent == "scientific":
        return [
            f"What does peer-reviewed or institutional research conclude about: {clean}?",
            f"What is the strength of evidence (clinical trials, meta-analyses, sample sizes)?",
            f"Are there known limitations, side effects, or disputed findings regarding {topic_label}?",
        ]
    if intent == "controversial":
        return [
            f"What evidence supports the main claim in: {clean}?",
            f"What credible evidence contradicts or challenges the main claim?",
            f"What is the current consensus among independent authoritative sources?",
        ]
    if intent == "current_events":
        return [
            f"What are the most recent verified facts and timeline regarding: {clean}?",
            f"What do official or primary statements say about {topic_label}?",
            f"Are any details still developing, unconfirmed, or disputed across reports?",
        ]
    if intent == "factual":
        return [
            f"What is the direct answer to '{clean}' according to authoritative/primary sources?",
            f"Do independent sources agree on the exact figure, date, or definition?",
        ]
    return [
        f"What are the core verified facts answering: {clean}?",
        f"What mechanisms, causes, or context help explain {topic_label}?",
        f"Are there important caveats, disagreements, or outdated claims to watch out for?",
    ]


def _default_tasks(sub_questions: list[str], search_queries: list[str], time_sensitive: bool) -> list[dict[str, Any]]:
    freshness_note = "Prioritize sources from the last 120 days." if time_sensitive else "Prefer authoritative sources; flag sources older than 2 years."
    return [
        {
            "task_id": 1,
            "agent": "query_agent",
            "action": "Clean query, detect research intent, topics, and time sensitivity",
        },
        {
            "task_id": 2,
            "agent": "planner",
            "action": f"Break question into {len(sub_questions)} sub-questions and {len(search_queries)} search queries",
        },
        {
            "task_id": 3,
            "agent": "search_agent",
            "action": f"Search diverse web sources using: {'; '.join(search_queries)}",
        },
        {
            "task_id": 4,
            "agent": "extraction_agent",
            "action": "Fetch readable text and separate publication date metadata from body dates",
        },
        {
            "task_id": 5,
            "agent": "relevance_agent",
            "action": "Filter out off-topic or thin pages before evidence analysis",
        },
        {
            "task_id": 6,
            "agent": "source_quality_agent",
            "action": f"Assess credibility tier, source type, domain independence. {freshness_note}",
        },
        {
            "task_id": 7,
            "agent": "evidence_agent",
            "action": "Extract individual factual claims with traceable source links and claim type",
        },
        {
            "task_id": 8,
            "agent": "evidence_comparison_agent",
            "action": "Group corroborating claims and flag syndicated/copied text vs independent confirmation",
        },
        {
            "task_id": 9,
            "agent": "contradiction_agent",
            "action": "Detect conflicting numbers, negations, or stances while accounting for timeframe shifts",
        },
        {
            "task_id": 10,
            "agent": "verification_agent",
            "action": "Assign evidence status (supported / limited / conflicting / uncertain) using independent sources",
        },
        {
            "task_id": 11,
            "agent": "report_agent",
            "action": "Synthesize structured research report with verified clickable citations",
        },
    ]


def create_research_plan(
    question: str,
    query_analysis: Optional[dict[str, Any]] = None,
    use_llm: bool = True,
    tracker: Optional[LLMUsageTracker] = None,
) -> dict[str, Any]:
    """
    Creates a dynamic, question-specific research plan for GARUDA.
    Preserves compatibility with the original /plan endpoint.
    """
    if not question or not question.strip():
        raise ValueError("Research question cannot be empty")

    clean_q = question.strip()
    intent = (query_analysis or {}).get("intent", "explainer")
    subject_area = (query_analysis or {}).get("subject_area", "general")
    time_sensitive = bool((query_analysis or {}).get("time_sensitive", False))
    topics = (query_analysis or {}).get("topics") or []
    scope_summary = (query_analysis or {}).get("scope_summary", "")
    excluded_scope = (query_analysis or {}).get("excluded_scope") or []
    base_queries = (query_analysis or {}).get("suggested_search_queries") or [clean_q]
    counter_queries = (query_analysis or {}).get("counter_evidence_queries") or [
        f"{clean_q.rstrip('?')} conflicting evidence limitations"
    ]

    sub_questions = _default_sub_questions(clean_q, intent, topics)
    search_queries = list(base_queries)[:3]
    verification_criteria = [
        "Prefer peer-reviewed journals, verified repositories, and official institutional reports over general web pages.",
        "Exclude Wikipedia and user-generated forums (Reddit, Quora, social media) from evidence conclusions.",
        "Deduplicate records across databases using DOI, PMID, arXiv ID, OpenAlex ID, or normalized title+author+year.",
        "Actively search for counter-evidence and compare populations, methods, time periods, and outcomes before flagging conflicts.",
    ]
    mode = "heuristic_fallback"

    if use_llm:
        prompt = (
            f"Create a concise academic research plan for this question.\n"
            f"Question: {clean_q}\n"
            f"Detected intent: {intent}\n"
            f"Subject area: {subject_area}\n"
            f"Intended scope: {scope_summary or clean_q}\n"
            f"Exclude unrelated scope: {excluded_scope}\n"
            f"Time sensitive: {time_sensitive}\n"
            f"Initial search queries: {base_queries}\n\n"
            "Return ONLY valid JSON with these keys:\n"
            "{\n"
            '  "sub_questions": ["3 specific, non-overlapping sub-questions strictly within the intended scope"],\n'
            '  "search_queries": ["3 concise academic search queries using scholarly terminology"],\n'
            '  "counter_evidence_queries": ["2 concise search queries targeting opposing, null, or critical findings"],\n'
            '  "verification_criteria": ["2 to 4 concrete things to verify for this specific topic"]\n'
            "}"
        )
        llm_res = generate_json(
            prompt=prompt,
            system_prompt="You are GARUDA's Research Planner Agent. Break complex questions into focused, verifiable sub-questions. Return strict JSON.",
            temperature=0.2,
            max_tokens=550,
            tracker=tracker,
            stage="research_planning",
        )
        if llm_res.ok and isinstance(llm_res.data, dict):
            d = llm_res.data
            llm_subs = [str(s).strip() for s in (d.get("sub_questions") or []) if str(s).strip()][:4]
            llm_qs = [str(q).strip() for q in (d.get("search_queries") or []) if str(q).strip()][:3]
            llm_cqs = [str(q).strip() for q in (d.get("counter_evidence_queries") or []) if str(q).strip()][:2]
            llm_crit = [str(c).strip() for c in (d.get("verification_criteria") or []) if str(c).strip()][:4]
            if llm_subs:
                sub_questions = llm_subs
            if llm_qs:
                search_queries = llm_qs
            if llm_cqs:
                counter_queries = llm_cqs
            if llm_crit:
                verification_criteria = llm_crit
            mode = f"llm ({llm_res.provider}:{llm_res.model})"

    tasks = _default_tasks(sub_questions, search_queries, time_sensitive)

    return {
        "question": clean_q,
        "intent": intent,
        "subject_area": subject_area,
        "time_sensitive": time_sensitive,
        "freshness_priority": "high" if time_sensitive else "standard",
        "sub_questions": sub_questions,
        "search_queries": search_queries,
        "counter_evidence_queries": counter_queries,
        "verification_criteria": verification_criteria,
        "total_tasks": len(tasks),
        "analysis_mode": mode,
        "status": "plan_created",
        "tasks": tasks,
    }
