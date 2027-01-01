import re
from typing import Any, Optional

from backend.services.llm_service import LLMUsageTracker, generate_json
from backend.services.url_utils import content_tokens, detect_query_scope
from backend.sources.registry import classify_subject_area

# Small deterministic typo/shorthand map for common imperfect queries.
COMMON_FIXES = {
    "whats": "what is",
    "what's": "what is",
    "whos": "who is",
    "who's": "who is",
    "hows": "how does",
    "how's": "how is",
    "whys": "why is",
    "dont": "don't",
    "doesnt": "doesn't",
    "cant": "can't",
    "wont": "won't",
    "isnt": "isn't",
    "arent": "aren't",
    "diff": "difference",
    "vs": "versus",
    "gov": "government",
    "env": "environment",
    "ev": "electric vehicle",
    "evs": "electric vehicles",
    "ai": "artificial intelligence",
    "llm": "large language model",
    "recieve": "receive",
    "seperate": "separate",
    "definately": "definitely",
    "becuase": "because",
    "teh": "the",
    "wich": "which",
    "effectiv": "effective",
    "benifits": "benefits",
    "benefites": "benefits",
    "symtoms": "symptoms",
    "climat": "climate",
    "vaccin": "vaccine",
    "vacine": "vaccine",
    "scince": "science",
    "reasearch": "research",
    "temprature": "temperature",
    "latset": "latest",
    "curnt": "current",
}

CURRENT_EVENT_KEYWORDS = {
    "latest", "recent", "current", "today", "now", "2024", "2025", "2026",
    "news", "update", "updates", "released", "launch", "launched", "election",
    "price", "market", "status", "this year", "this month", "currently",
}

SCIENTIFIC_KEYWORDS = {
    "study", "studies", "research", "clinical", "trial", "vaccine", "medicine",
    "medical", "health", "disease", "virus", "cancer", "treatment", "therapy",
    "drug", "dna", "gene", "quantum", "physics", "chemistry", "biology",
    "climate", "warming", "carbon", "energy", "battery", "space", "planet",
    "nasa", "peer-reviewed", "evidence", "efficacy", "side effect", "symptoms",
}

COMPARISON_KEYWORDS = {
    "vs", "versus", "compare", "comparison", "difference", "better", "worse",
    "pros and cons", "advantages", "disadvantages", "or ",
}

CONTROVERSIAL_KEYWORDS = {
    "safe", "harmful", "cause", "myth", "true or false", "fact check",
    "really", "actually", "debate", "controversy", "controversial", "ban",
    "effective", "ineffective", "worth it", "healthy", "unhealthy", "dangerous",
    "good or bad", "help or hurt",
}


def _heuristic_cleanup(original: str) -> str:
    text = re.sub(r"\s+", " ", original).strip()
    # Preserve inner question marks/commas only if meaningful; strip stray outer noise.
    text = text.strip(" .!;,")
    # Remove repeated punctuation like "???" -> "?"
    text = re.sub(r"\?{2,}", "?", text)
    text = re.sub(r"!{2,}", "", text)

    tokens = text.split()
    fixed = []
    for token in tokens:
        lower = token.lower().strip("?,;:")
        suffix = token[len(token.rstrip("?,;:")):]
        # Avoid expanding "ai"/"ev" inside already-formal phrasing if it reads awkwardly;
        # keep original word in query text for searchability except obvious typos.
        if lower in {"whats", "what's", "whos", "who's", "teh", "wich", "recieve", "seperate",
                     "definately", "becuase", "effectiv", "benifits", "benefites", "symtoms",
                     "climat", "vaccin", "vacine", "scince", "reasearch", "temprature",
                     "latset", "curnt", "dont", "doesnt", "cant", "wont", "isnt", "arent"}:
            fixed.append(COMMON_FIXES[lower] + suffix)
        else:
            fixed.append(token)
    cleaned = " ".join(fixed).strip()
    return cleaned or original


def _heuristic_intent(cleaned: str) -> tuple[str, bool, list[str]]:
    lower = cleaned.lower()
    time_sensitive = any(kw in lower for kw in CURRENT_EVENT_KEYWORDS)
    ambiguity_notes = []

    words = cleaned.split()
    tokens = content_tokens(cleaned, use_stemming=False)

    if len(words) <= 2 and "?" not in cleaned:
        ambiguity_notes.append(
            "Short or underspecified query — results cover broad overview; try adding context (who, where, timeframe)."
        )
        return "ambiguous", time_sensitive, ambiguity_notes

    if any(kw in lower for kw in (" or ", " vs ", "versus", "compare", "comparison", "difference between")):
        return "comparison", time_sensitive, ambiguity_notes

    if any(kw in lower for kw in CONTROVERSIAL_KEYWORDS):
        return "controversial", time_sensitive, ambiguity_notes

    if time_sensitive:
        return "current_events", True, ambiguity_notes

    if any(kw in lower for kw in SCIENTIFIC_KEYWORDS):
        return "scientific", time_sensitive, ambiguity_notes

    if lower.startswith(("who ", "when ", "where ", "how many ", "how much ", "what year", "which year", "what is ", "what are ", "is ", "are ", "was ", "were ")):
        return "factual", time_sensitive, ambiguity_notes

    if len(tokens) >= 6:
        return "complex_research", time_sensitive, ambiguity_notes

    return "explainer", time_sensitive, ambiguity_notes


def _extract_key_topics(cleaned: str) -> list[str]:
    # Prefer capitalized phrases (likely proper nouns / entities) + content words
    proper_phrases = re.findall(r"\b(?:[A-Z][a-zA-Z0-9\-]+(?:\s+[A-Z][a-zA-Z0-9\-]+)*)\b", cleaned)
    ignore_caps = {"What", "Why", "How", "When", "Where", "Which", "Who", "Does", "Do", "Is", "Are", "Can", "Tell", "Explain", "Compare", "Latest"}
    topics = []
    seen = set()

    for phrase in proper_phrases:
        if phrase in ignore_caps or len(phrase) < 2:
            continue
        key = phrase.lower()
        if key not in seen:
            seen.add(key)
            topics.append(phrase)

    for tok in sorted(content_tokens(cleaned, use_stemming=False)):
        if tok not in seen and len(tok) > 2:
            seen.add(tok)
            topics.append(tok)

    return topics[:8]


def _academic_keyword_query(cleaned: str) -> str:
    """Strip conversational question words for sharper academic database queries."""
    tokens = content_tokens(cleaned, use_stemming=False)
    ordered = []
    seen: set[str] = set()
    for word in re.findall(r"[A-Za-z0-9\-]+", cleaned):
        lw = word.lower()
        if lw in tokens and lw not in seen and lw not in {"relate", "related", "effect", "affect", "impact"}:
            seen.add(lw)
            ordered.append(word)
    if len(ordered) >= 2:
        return " ".join(ordered[:8])
    return cleaned.rstrip("?")


def _heuristic_counter_queries(cleaned: str, subject_area: str) -> list[str]:
    base = _academic_keyword_query(cleaned)
    if subject_area in ("education_social_science", "psychology", "economics"):
        return [
            f"{base} no significant effect null findings",
            f"{base} limitations conflicting evidence",
        ]
    if subject_area == "biomedical_health":
        return [
            f"{base} no association meta-analysis adverse",
            f"{base} conflicting results systematic review",
        ]
    return [
        f"{base} limitations criticisms",
        f"{base} conflicting evidence no effect",
    ]


def _heuristic_search_queries(cleaned: str, intent: str, time_sensitive: bool) -> list[str]:
    base = cleaned.rstrip("?")
    kw_base = _academic_keyword_query(cleaned)
    queries = [kw_base or base]

    if intent == "scientific":
        queries.append(f"{kw_base} systematic review")
        queries.append(f"{kw_base} empirical study")
    elif intent == "controversial":
        queries.append(f"{kw_base} meta-analysis")
        queries.append(f"{kw_base} conflicting findings")
    elif intent == "current_events" or time_sensitive:
        queries.append(f"{kw_base} official report")
        queries.append(base)
    elif intent == "comparison":
        queries.append(f"{kw_base} comparative study")
    else:
        queries.append(base)

    # Deduplicate while preserving order
    unique = []
    seen = set()
    for q in queries:
        k = q.strip().lower()
        if k and k not in seen:
            seen.add(k)
            unique.append(q.strip())
    return unique[:3]


def understand_query(
    question: str,
    use_llm: bool = True,
    tracker: Optional[LLMUsageTracker] = None,
) -> dict[str, Any]:
    """
    Understand natural-language (including imperfect) research queries.
    Uses a free LLM when configured, with clean deterministic fallback.
    """
    if not question or not question.strip():
        raise ValueError("Question cannot be empty")

    original = question.strip()
    heuristic_cleaned = _heuristic_cleanup(original)
    intent, time_sensitive, ambiguity_notes = _heuristic_intent(heuristic_cleaned)
    topics = _extract_key_topics(heuristic_cleaned)
    subject_area = classify_subject_area(heuristic_cleaned, intent=intent)
    queries = _heuristic_search_queries(heuristic_cleaned, intent, time_sensitive)
    counter_queries = _heuristic_counter_queries(heuristic_cleaned, subject_area)

    base_scope = detect_query_scope(heuristic_cleaned)
    heuristic_excluded = sorted((base_scope.get("excluded_groups") or {}).keys())
    if base_scope.get("assume_ug_btech"):
        heuristic_scope_summary = "Undergraduate B.Tech / CSE programme criteria"
    else:
        heuristic_scope_summary = f"Directly answer: {heuristic_cleaned}"

    base_result: dict[str, Any] = {
        "original_query": original,
        "cleaned_query": heuristic_cleaned,
        "intent": intent,
        "subject_area": subject_area,
        "time_sensitive": time_sensitive,
        "scope_summary": heuristic_scope_summary,
        "excluded_scope": heuristic_excluded,
        "topics": topics,
        "ambiguity_notes": ambiguity_notes,
        "suggested_search_queries": queries,
        "counter_evidence_queries": counter_queries,
        "analysis_mode": "heuristic_fallback",
        "status": "processed",
    }

    if not use_llm:
        return base_result

    prompt = (
        "Analyze this user research question (it may contain typos, slang, or informal wording).\n"
        f"Question: {original}\n\n"
        "Understand what the user ACTUALLY means — not just literal keywords.\n"
        "For example, 'minimum joining criteria for btech cse admission' means "
        "undergraduate B.Tech Computer Science admission eligibility, "
        "excluding M.Tech, MBA, Honours, or unrelated programmes.\n\n"
        "Return ONLY valid JSON with these exact keys:\n"
        "{\n"
        '  "cleaned_query": "clear grammatically corrected research question",\n'
        '  "intent": "one of: factual, scientific, current_events, comparison, controversial, complex_research, explainer, ambiguous",\n'
        '  "subject_area": "one of: education_social_science, biomedical_health, computer_science_physics, policy_institutional, general_science, general",\n'
        '  "time_sensitive": true or false,\n'
        '  "scope_summary": "1 crisp sentence describing the exact intended topic/level/scope",\n'
        '  "excluded_scope": ["related-sounding topics/programmes/degrees to EXCLUDE so results stay accurate; empty list if none"],\n'
        '  "topics": ["up to 6 key entities/concepts"],\n'
        '  "ambiguity_notes": ["any missing context or ambiguity, empty list if clear"],\n'
        '  "suggested_search_queries": ["3 concise, diverse academic/web search queries using domain terminology"],\n'
        '  "counter_evidence_queries": ["2 concise search queries specifically targeting null, negative, or contradictory findings"]\n'
        "}"
    )

    llm_res = generate_json(
        prompt=prompt,
        system_prompt="You are GARUDA's Query Understanding Agent. Understand semantic intent, scope, and synonyms without changing the user's meaning. Never invent facts. Return strict JSON.",
        temperature=0.1,
        max_tokens=550,
        tracker=tracker,
        stage="query_understanding",
    )

    if llm_res.ok and isinstance(llm_res.data, dict):
        d = llm_res.data
        cleaned_llm = str(d.get("cleaned_query") or heuristic_cleaned).strip()
        valid_intents = {
            "factual", "scientific", "current_events", "comparison",
            "controversial", "complex_research", "explainer", "ambiguous",
        }
        intent_llm = str(d.get("intent") or intent).strip().lower()
        if intent_llm not in valid_intents:
            intent_llm = intent

        llm_queries = [
            str(q).strip() for q in (d.get("suggested_search_queries") or [])
            if str(q).strip()
        ][:3]
        if not llm_queries:
            llm_queries = queries

        llm_topics = [
            str(t).strip() for t in (d.get("topics") or [])
            if str(t).strip()
        ][:8]

        llm_notes = [
            str(n).strip() for n in (d.get("ambiguity_notes") or [])
            if str(n).strip()
        ][:4]

        llm_excluded = [
            str(e).strip() for e in (d.get("excluded_scope") or [])
            if str(e).strip()
        ][:8]

        scope_summary = str(d.get("scope_summary") or heuristic_scope_summary).strip()[:240]
        valid_areas = {
            "education_social_science", "biomedical_health", "computer_science_physics",
            "policy_institutional", "general_science", "general",
        }
        llm_area = str(d.get("subject_area") or subject_area).strip().lower()
        if llm_area not in valid_areas:
            llm_area = subject_area

        llm_counter = [
            str(q).strip() for q in (d.get("counter_evidence_queries") or [])
            if str(q).strip()
        ][:2]

        return {
            "original_query": original,
            "cleaned_query": cleaned_llm,
            "intent": intent_llm,
            "subject_area": llm_area,
            "time_sensitive": bool(d.get("time_sensitive", time_sensitive)),
            "scope_summary": scope_summary,
            "excluded_scope": llm_excluded or heuristic_excluded,
            "topics": llm_topics or topics,
            "ambiguity_notes": llm_notes,
            "suggested_search_queries": llm_queries,
            "counter_evidence_queries": llm_counter or counter_queries,
            "analysis_mode": f"llm ({llm_res.provider}:{llm_res.model})",
            "status": "processed",
        }

    return base_result
