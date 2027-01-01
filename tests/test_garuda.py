import json
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from backend.agents.contradiction_agent import detect_contradictions
from backend.agents.evidence_comparison_agent import compare_evidence
from backend.agents.extraction_agent import _extract_page_metadata
from backend.agents.planner import create_research_plan
from backend.agents.query_agent import understand_query
from backend.agents.relevance_agent import assess_relevance
from backend.agents.report_agent import _sanitize_citations
from backend.agents.source_quality_agent import analyse_sources, detect_outdated_information
from backend.agents.verification_agent import verify_claim, verify_claims
from backend.main import app
from backend.services.llm_service import _extract_json_from_text, _provider_catalog, get_llm_status
from backend.services.url_utils import canonicalize_url, get_root_domain, is_safe_public_url
from bs4 import BeautifulSoup


client = TestClient(app)


# ==================== URL, SSRF & INDEPENDENCE ====================
def test_canonicalize_strips_tracking_and_www():
    u1 = canonicalize_url("http://www.Example.com/article/?utm_source=x&fbclid=123#top")
    u2 = canonicalize_url("https://m.example.com/article")
    assert u1 == u2 == "https://example.com/article"


def test_root_domain_handles_multipart_tlds():
    assert get_root_domain("https://news.bbc.co.uk/story") == "bbc.co.uk"
    assert get_root_domain("https://pib.gov.in/press") == "pib.gov.in"
    assert get_root_domain("https://blog.example.com/post") == "example.com"


def test_ssrf_blocks_private_and_local_targets():
    assert is_safe_public_url("http://localhost:8000/secret")[0] is False
    assert is_safe_public_url("http://127.0.0.1/admin")[0] is False
    assert is_safe_public_url("http://192.168.1.5/")[0] is False
    assert is_safe_public_url("file:///etc/passwd")[0] is False
    assert is_safe_public_url("https://who.int/health-topics")[0] is True


# ==================== DATE SEPARATION ====================
def test_metadata_pub_date_separated_from_body_years():
    html = """
    <html><head>
      <meta property="article:published_time" content="2026-10-15T10:00:00Z" />
      <meta name="author" content="Dr. Rao" />
    </head><body>
      <article>
        <p>Historical data from 2012-03-01 and 2015 showed lower adoption than 2026.</p>
      </article>
    </body></html>
    """
    soup = BeautifulSoup(html, "html.parser")
    meta = _extract_page_metadata(soup, "https://example.org/2026/study")
    assert meta["published_date"] == "2026-10-15"
    assert meta["author"] == "Dr. Rao"

    # Source quality must use metadata date (recent), NOT 2012-03-01 inside body!
    fresh = detect_outdated_information({
        "url": "https://example.org/2026/study",
        "published_date": meta["published_date"],
        "date_source": meta["date_source"],
        "content": "Historical data from 2012-03-01 and 2015 showed lower adoption.",
    }, max_age_days=365)
    assert fresh["status"] == "recent_enough"
    assert "2012" in fresh["years_mentioned_in_text"]
    assert fresh["published_date"] == "2026-10-15"


def test_body_date_not_misused_when_metadata_missing():
    fresh = detect_outdated_information({
        "url": "https://example.org/article",
        "published_date": None,
        "content": "The treaty signed on 1995-05-01 (and updated 2014-01-02) remains important.",
    })
    assert fresh["status"] == "date_unknown"
    assert fresh["published_date"] is None
    assert "2014" in fresh["years_mentioned_in_text"]


# ==================== QUERY & PLANNER ====================
def test_query_agent_cleans_imperfect_query_and_detects_intent():
    res = understand_query("whats teh latest vaccin news???", use_llm=False)
    assert "what is" in res["cleaned_query"].lower()
    assert "vaccine" in res["cleaned_query"].lower()
    assert res["time_sensitive"] is True
    assert res["intent"] == "current_events"

    short = understand_query("quantum", use_llm=False)
    assert short["intent"] == "ambiguous"
    assert len(short["ambiguity_notes"]) >= 1

    plan = create_research_plan(res["cleaned_query"], query_analysis=res, use_llm=False)
    assert len(plan["sub_questions"]) >= 2
    assert len(plan["search_queries"]) >= 2


# ==================== RELEVANCE (INTENT WORDS KEPT) ====================
def test_relevance_preserves_intent_words():
    src = {
        "title": "Diabetes Overview",
        "content": "A comprehensive guide covering history and statistics of blood sugar worldwide. " * 4,
    }
    res = assess_relevance("diabetes cure treatment risks", src)
    assert "cure" in res["missing_topics"]
    assert "treat" in res["missing_topics"]
    assert "risk" in res["missing_topics"]
    assert res["relevant"] is False


# ==================== SYNDICATED COPY & TEMPORAL SHIFT ====================
def test_syndicated_copy_not_counted_as_independent():
    same_sentence = "Global solar power installations reached record levels across Asia and Europe according to annual industry data."
    claims = [
        {"claim_id": "C1", "claim": same_sentence, "source_url": "https://site-a.com/1", "source_domain": "site-a.com", "source_id": "S1", "claim_type": "factual_statement"},
        {"claim_id": "C2", "claim": same_sentence, "source_url": "https://site-b.com/repost", "source_domain": "site-b.com", "source_id": "S2", "claim_type": "factual_statement"},
    ]
    comp = compare_evidence(claims, use_llm=False)
    assert comp["syndicated_repeat_count"] == 1
    assert comp["corroborating_count"] == 0

    ver = verify_claims("solar power installations", claims, [
        {"url": "https://site-a.com/1", "domain": "site-a.com", "title": "A", "source_id": "S1"},
        {"url": "https://site-b.com/repost", "domain": "site-b.com", "title": "B", "source_id": "S2"},
    ], comparison_result=comp, contradiction_result={"results": []})
    assert ver["verified_claims"][0]["independent_domain_count"] == 1
    assert ver["verified_claims"][0]["status"] == "single_source"
    assert "site-b.com" in ver["verified_claims"][0]["excluded_copied_domains"]


def test_temporal_difference_separated_from_contradiction():
    claims = [
        {"claim_id": "C1", "claim": "Electric vehicle sales reached 10% market share globally in 2021 according to energy report.", "source_url": "https://a.org/1", "source_domain": "a.org", "source_id": "S1"},
        {"claim_id": "C2", "claim": "Electric vehicle sales reached 22% market share globally in 2025 according to energy report.", "source_url": "https://b.org/2", "source_domain": "b.org", "source_id": "S2"},
    ]
    contra = detect_contradictions(claims, use_llm=False)
    assert contra["total_pairs_flagged"] == 0
    assert contra["temporal_differences_separated"] == 1


def test_real_conflict_flagged_across_domains():
    claims = [
        {"claim_id": "C1", "claim": "The new vaccine candidate was effective in reducing hospital admissions during trial.", "source_url": "https://a.org/1", "source_domain": "a.org", "source_id": "S1"},
        {"claim_id": "C2", "claim": "The new vaccine candidate was ineffective in reducing hospital admissions during trial.", "source_url": "https://b.org/2", "source_domain": "b.org", "source_id": "S2"},
    ]
    contra = detect_contradictions(claims, use_llm=False)
    assert contra["total_pairs_flagged"] == 1
    assert "effective" in contra["results"][0]["explanation"].lower()


# ==================== VERIFICATION NEVER KEYWORD-ONLY 'VERIFIED' ====================
def test_verify_claim_whole_word_and_no_false_verified():
    res = verify_claim("Cats sleep peacefully", [
        {"title": "Catalog", "url": "https://example.com/1", "content": "Our category catalog lists camping tents and backpacks."}
    ])
    # "cats" must NOT match "category" or "catalog"!
    assert res["status"] == "insufficient_evidence"
    assert res["supporting_sources"] == []


def test_verify_claim_counts_same_domain_once():
    res = verify_claim("Solar energy grew rapidly", [
        {"title": "Page 1", "url": "https://example.com/a", "content": "Solar energy grew rapidly this year."},
        {"title": "Page 2", "url": "https://www.example.com/b", "content": "Solar energy grew rapidly across regions."},
    ])
    assert res["independent_domain_count"] == 1
    assert res["status"] == "single_source_only"


# ==================== CITATION GUARD & FREE LLM POLICY ====================
def test_citation_guard_strips_fabricated_markers():
    md = "Studies show progress [S1]. Another source agrees [S99]. Details here [S2]."
    cleaned, removed = _sanitize_citations(md, {"S1", "S2"})
    assert "[S1]" in cleaned
    assert "[S2]" in cleaned
    assert "[S99]" not in cleaned
    assert removed == ["S99"]


def test_openrouter_blocks_paid_models_without_free_suffix(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "fake-test-key")
    monkeypatch.setenv("OPENROUTER_MODEL", "openai/gpt-4o")
    catalog = {p["id"]: p for p in _provider_catalog()}
    assert catalog["openrouter"]["configured"] is False
    assert "free" in (catalog["openrouter"].get("blocked_reason") or "").lower()


def test_openrouter_allows_free_model(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "fake-test-key")
    monkeypatch.setenv("OPENROUTER_MODEL", "openrouter/free")
    catalog = {p["id"]: p for p in _provider_catalog()}
    assert catalog["openrouter"]["configured"] is True


def test_json_extractor_handles_code_fence():
    raw = "Here is the output:\n```json\n{\"intent\": \"scientific\", \"topics\": [\"solar\"]}\n```"
    parsed = _extract_json_from_text(raw)
    assert parsed == {"intent": "scientific", "topics": ["solar"]}


def test_llm_service_mocked_groq_call(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "mock-key")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("OPENROUTER_API_KEY", "")

    fake_response = MagicMock()
    fake_response.status_code = 200
    fake_response.json.return_value = {
        "choices": [{"message": {"content": json.dumps({
            "cleaned_query": "Is intermittent fasting effective for weight loss?",
            "intent": "scientific",
            "time_sensitive": False,
            "topics": ["intermittent fasting", "weight loss"],
            "ambiguity_notes": [],
            "suggested_search_queries": ["intermittent fasting meta-analysis"],
        })}}],
        "usage": {"prompt_tokens": 50, "completion_tokens": 40},
    }

    with patch("backend.services.llm_service.httpx.Client") as mock_client:
        mock_client.return_value.__enter__.return_value.post.return_value = fake_response
        qa = understand_query("intermittent fasting effective??", use_llm=True)
        assert qa["analysis_mode"].startswith("llm (groq:")
        assert qa["intent"] == "scientific"


# ==================== FASTAPI ENDPOINTS ====================
def test_fastapi_routes_and_validation():
    assert client.get("/health").status_code == 200
    assert client.get("/status").status_code == 200
    assert client.get("/").status_code == 200  # Serves frontend/index.html
    assert "GARUDA" in client.get("/").text

    # Validation checks
    assert client.post("/research", json={"question": ""}).status_code == 422
    assert client.post("/verify", json={"claim": "x"}).status_code == 422
    assert client.post("/extract", json={"url": "http://127.0.0.1:8000/"}).status_code == 400
    assert client.post("/plan", json={"question": "Compare solar and wind energy"}).status_code == 200


# ==================== OVERALL ANSWER & SCOPE FILTERING ====================
def test_overall_answer_filters_unrelated_programmes_and_keeps_key_findings():
    from backend.agents.report_agent import generate_report

    sources = [
        {
            "source_id": "S1",
            "title": "Sample University Admission Eligibility",
            "url": "https://example.edu.in/admissions/eligibility",
            "domain": "example.edu.in",
            "source_type": "academic_institution",
            "credibility": {"credibility_score": 90, "credibility_rating": "high"},
            "freshness": {"status": "date_unknown"},
            "published_date": None,
        }
    ]
    claims = [
        {"claim_id": "C1", "claim": "An aggregate of 60% marks in English, Mathematics, Physics, and Chemistry in Class XII.", "section": "B.Tech", "claim_type": "statistic", "status": "supported_authoritative", "source_id": "S1", "source_domain": "example.edu.in", "source_url": sources[0]["url"]},
        {"claim_id": "C2", "claim": "For B.Tech, BBA and B.Des programmes, marks awarded by a recognized Central or State Board are accepted.", "section": "", "claim_type": "factual_statement", "status": "supported_authoritative", "source_id": "S1", "source_domain": "example.edu.in", "source_url": sources[0]["url"]},
        {"claim_id": "C3", "claim": "Students appearing for Class XII final exams may apply provisionally subject to fulfilling minimum eligibility criteria.", "section": "", "claim_type": "uncertain_or_hedged", "status": "uncertain", "source_id": "S1", "source_domain": "example.edu.in", "source_url": sources[0]["url"]},
        {"claim_id": "C4", "claim": "For M.Tech in CSE, candidates must pass GATE in an allied area.", "section": "M.Tech", "claim_type": "factual_statement", "status": "supported_authoritative", "source_id": "S1", "source_domain": "example.edu.in", "source_url": sources[0]["url"]},
        {"claim_id": "C5", "claim": "Minimum 55% marks at the master's degree level in the relevant subject.", "section": "Ph.D.", "claim_type": "statistic", "status": "supported_authoritative", "source_id": "S1", "source_domain": "example.edu.in", "source_url": sources[0]["url"]},
        {"claim_id": "C6", "claim": "Minimum 50% for Honours and Honors Fintech programmes.", "section": "BBA", "claim_type": "statistic", "status": "supported_authoritative", "source_id": "S1", "source_domain": "example.edu.in", "source_url": sources[0]["url"]},
    ]
    verification = {
        "status": "authoritative_single_source",
        "reason": "Single authoritative source.",
        "independent_domains_total": 1,
        "counts": {"supported_multi_source": 0, "supported_authoritative": 5, "single_source": 0, "conflicting": 0, "uncertain": 1},
        "verified_claims": claims,
    }
    report = generate_report(
        question="minimum eligibility criteria for taking admission in sample cse",
        sources=sources,
        evidence={"total_claims": len(claims), "claims": claims},
        verification=verification,
        contradictions={"total_pairs_flagged": 0, "results": []},
        use_llm=False,
    )
    md = report["report"]
    overall_md = report["overall_answer"]["markdown"]

    # Section ordering: 2. Key Findings -> 3. Overall Answer -> 4. Important Note
    pos_kf = md.index("## 2. Key Findings (Evidence-Backed)")
    pos_oa = md.index("## 3. Overall Answer")
    pos_note = md.index("## 4. Important Note")
    assert pos_kf < pos_oa < pos_note

    # Overall Answer includes UG B.Tech/PCM + citation, excludes M.Tech / master's / Honours
    assert "60% marks in English, Mathematics, Physics, and Chemistry" in overall_md
    assert "[S1]" in overall_md
    assert "M.Tech" not in overall_md
    assert "master's degree" not in overall_md.lower()
    assert "Honours" not in overall_md
    assert report["overall_answer"]["excluded_count"] == 3
    assert "not be established" in md.lower()


def test_overall_answer_works_for_general_non_admission_query():
    from backend.agents.report_agent import generate_report

    sources = [
        {
            "source_id": "S1",
            "title": "Solar Report",
            "url": "https://iea.org/solar",
            "domain": "iea.org",
            "source_type": "general_org",
            "credibility": {"credibility_score": 73, "credibility_rating": "medium"},
            "freshness": {"status": "recent_enough"},
            "published_date": "2025-10-01",
        }
    ]
    claims = [
        {"claim_id": "C1", "claim": "Solar PV accounted for the majority of global renewable capacity additions in 2025.", "section": "", "claim_type": "factual_statement", "status": "single_source", "source_id": "S1", "source_domain": "iea.org", "source_url": sources[0]["url"]},
        {"claim_id": "C2", "claim": "Grid bottlenecks slowed deployment across several regions.", "section": "", "claim_type": "factual_statement", "status": "single_source", "source_id": "S1", "source_domain": "iea.org", "source_url": sources[0]["url"]},
    ]
    verification = {
        "status": "preliminary_needs_review",
        "reason": "Single source.",
        "independent_domains_total": 1,
        "counts": {"supported_multi_source": 0, "supported_authoritative": 0, "single_source": 2, "conflicting": 0, "uncertain": 0},
        "verified_claims": claims,
    }
    report = generate_report(
        question="Why did global solar capacity grow in 2025?",
        sources=sources,
        evidence={"total_claims": 2, "claims": claims},
        verification=verification,
        contradictions={"total_pairs_flagged": 0, "results": []},
        use_llm=False,
    )
    assert "## 2. Key Findings (Evidence-Backed)" in report["report"]
    assert "## 3. Overall Answer" in report["report"]
    assert "[S1]" in report["overall_answer"]["markdown"]
    assert "Solar PV" in report["overall_answer"]["markdown"]


def test_overall_answer_llm_mode_extracts_and_sanitizes(monkeypatch):
    from backend.agents.report_agent import generate_report
    from backend.services.llm_service import LLMResult

    fake_llm_md = (
        "## 1. Executive Summary\nSummary text [S1].\n\n"
        "## 2. Key Findings (Evidence-Backed)\n- Fact one [S1]\n\n"
        "## 3. Overall Answer\nSynthesized answer grounded in evidence [S1] and bad ref [S99].\n\n"
        "## 4. Important Note\nSingle source only.\n\n"
        "## 5. Contradictions & Disagreements\nNone."
    )
    monkeypatch.setattr(
        "backend.agents.report_agent.generate_text",
        lambda **kwargs: LLMResult(ok=True, text=fake_llm_md, provider="groq", model="test-model"),
    )
    sources = [
        {"source_id": "S1", "title": "Official Page", "url": "https://example.edu.in/adm", "domain": "example.edu.in",
         "source_type": "academic_institution", "credibility": {"credibility_score": 90, "credibility_rating": "high"},
         "freshness": {"status": "date_unknown"}, "published_date": None}
    ]
    claims = [{"claim_id": "C1", "claim": "Fact one from source.", "section": "B.Tech", "claim_type": "factual_statement", "status": "supported_authoritative", "source_id": "S1", "source_domain": "example.edu.in", "source_url": sources[0]["url"]}]
    res = generate_report(
        question="B.Tech admission eligibility at Example University",
        sources=sources,
        evidence={"total_claims": 1, "claims": claims},
        verification={"status": "authoritative_single_source", "reason": "ok", "independent_domains_total": 1, "counts": {}, "verified_claims": claims},
        contradictions={"total_pairs_flagged": 0, "results": []},
        use_llm=True,
    )
    assert "[S1]" in res["overall_answer"]["markdown"]
    assert "[S99]" not in res["overall_answer"]["markdown"]
    assert res["removed_invalid_citations"] == ["S99"]


def test_scope_filter_handles_curly_apostrophes_and_be_word():
    from backend.services.url_utils import detect_query_scope, evaluate_claim_scope

    scope = detect_query_scope("minimum joining criteria of taking admission in jklu cse")
    # Must exclude BBA-only sentence even when it contains the English word "be"
    assert evaluate_claim_scope(
        "For BBA programmes, the three chosen subjects, apart from English, should be as per university norms.",
        "",
        scope,
    )[0] is False
    # Must exclude curly-apostrophe "master’s degree"
    assert evaluate_claim_scope(
        "Minimum 55% marks or 5.5/10 CGPA in aggregate at the master\u2019s degree or equivalent in the relevant subject.",
        "",
        scope,
    )[0] is False
    # Must exclude design entrance test "JK DET" (space variant)
    assert evaluate_claim_scope(
        "The next step is to attend the entrance test (JK DET) followed by faculty interaction.",
        "",
        scope,
    )[0] is False
    # Must keep core UG B.Tech PCM requirement and shared UG board policy
    assert evaluate_claim_scope(
        "An aggregate of 60% marks in English, Mathematics, Physics, and Chemistry in class XII.",
        "",
        scope,
    )[0] is True
    assert evaluate_claim_scope(
        "For B.Tech, BBA and B.Des programmes, marks awarded by a recognized Central/State Board will be considered.",
        "",
        scope,
    )[0] is True


# ==================== SEMANTIC LLM UPGRADES (ALL 9 AGENTS) ====================
def test_source_quality_hybrid_llm_assessment(monkeypatch):
    from backend.services.llm_service import LLMResult

    monkeypatch.setattr(
        "backend.agents.source_quality_agent.generate_json",
        lambda **kwargs: LLMResult(
            ok=True,
            provider="groq",
            model="test-model",
            data={"assessments": [{
                "index": 1,
                "originality": "aggregator_or_repost",
                "bias_or_freshness_note": "Third-party portal summarizing official brochure",
                "cited_origin": "JKLU official website",
                "quality_adjustment": -8,
            }]},
        ),
    )
    sources = [{
        "source_id": "S1",
        "title": "College Directory",
        "url": "https://directory.example.com/jklu",
        "content": "According to the official JKLU brochure, applicants need 60% in Class XII.",
        "published_date": None,
    }]
    res = analyse_sources(sources, use_llm=True, question="JKLU B.Tech CSE eligibility")
    assert res["analysis_mode"].startswith("llm (groq:")
    assert sources[0]["credibility"]["originality"] == "aggregator_or_repost"
    assert sources[0]["credibility"]["cited_origin"] == "JKLU official website"
    assert sources[0]["credibility"]["credibility_score"] == 47  # 55 (base 50 + https 5) - 8


def test_evidence_extraction_rejects_hallucinated_excerpt(monkeypatch):
    from backend.agents.evidence_agent import extract_evidence
    from backend.services.llm_service import LLMResult

    monkeypatch.setattr(
        "backend.agents.evidence_agent.generate_json",
        lambda **kwargs: LLMResult(
            ok=True,
            provider="groq",
            model="test-model",
            data={"claims": [
                {
                    "source_id": "S1",
                    "section": "B.Tech",
                    "claim": "Applicants need 60% aggregate marks in English, Mathematics, Physics, and Chemistry in Class XII.",
                    "supporting_excerpt": "60% marks in English, Mathematics, Physics, and Chemistry in class XII",
                    "claim_type": "statistic",
                },
                {
                    "source_id": "S1",
                    "section": "B.Tech",
                    "claim": "Candidates must score 99 percentile in JEE Advanced.",
                    "supporting_excerpt": "99 percentile in JEE Advanced is mandatory for every student",
                    "claim_type": "statistic",
                },
            ]},
        ),
    )
    sources = [{
        "source_id": "S1",
        "title": "Eligibility",
        "url": "https://jklu.edu.in/admissions/eligibility",
        "domain": "jklu.edu.in",
        "content": "An aggregate of 60% marks in English, Mathematics, Physics, and Chemistry in class XII.",
        "block_sections": [{"section": "B.Tech", "text": "An aggregate of 60% marks in English, Mathematics, Physics, and Chemistry in class XII."}],
    }]
    res = extract_evidence(sources, question="jklu cse eligibility", use_llm=True)
    assert res["total_claims"] == 1
    assert res["rejected_ungrounded_claims"] == 1
    assert "60%" in res["claims"][0]["claim"]
    assert "JEE Advanced" not in res["claims"][0]["claim"]


def test_semantic_comparison_catches_paraphrased_claims_low_overlap(monkeypatch):
    from backend.services.llm_service import LLMResult

    # Deliberately low Jaccard keyword overlap (< 0.28) between paraphrased claims!
    claims = [
        {"claim_id": "C1", "claim": "Regular coffee drinkers show lower cardiovascular mortality risk.", "source_id": "S1", "source_url": "https://a.org/1", "source_domain": "a.org"},
        {"claim_id": "C2", "claim": "Habitual consumption of brewed espresso correlates with fewer fatal heart events.", "source_id": "S2", "source_url": "https://b.org/2", "source_domain": "b.org"},
    ]
    # Heuristic mode misses paraphrased match
    h_res = compare_evidence(claims, question="coffee and heart health", use_llm=False)
    assert h_res["corroborating_count"] == 0

    # LLM mode detects semantic corroboration across independent domains!
    monkeypatch.setattr(
        "backend.agents.evidence_comparison_agent.generate_json",
        lambda **kwargs: LLMResult(
            ok=True,
            provider="groq",
            model="test-model",
            data={"pairs": [{
                "claim_1_id": "C1",
                "claim_2_id": "C2",
                "relationship": "corroborating",
                "explanation": "Both link regular coffee intake with reduced fatal heart outcomes.",
            }]},
        ),
    )
    l_res = compare_evidence(claims, question="coffee and heart health", use_llm=True)
    assert l_res["corroborating_count"] == 1
    assert l_res["analysis_mode"].startswith("llm (groq:")


def test_contradiction_agent_scans_semantically_when_no_keyword_candidate(monkeypatch):
    from backend.services.llm_service import LLMResult

    claims = [
        {"claim_id": "C1", "claim": "The new battery pack lasts twice as long before degrading.", "source_id": "S1", "source_url": "https://a.org/1", "source_domain": "a.org"},
        {"claim_id": "C2", "claim": "Independent lab cycling shows rapid capacity fade within months.", "source_id": "S2", "source_url": "https://b.org/2", "source_domain": "b.org"},
    ]
    # Heuristic mode finds 0 candidates (different wording!)
    h_res = detect_contradictions(claims, question="battery lifespan", use_llm=False)
    assert h_res["total_pairs_flagged"] == 0

    monkeypatch.setattr(
        "backend.agents.contradiction_agent.generate_json",
        lambda **kwargs: LLMResult(
            ok=True,
            provider="groq",
            model="test-model",
            data={"conflicts": [{
                "claim_1_id": "C1",
                "claim_2_id": "C2",
                "severity": "medium",
                "explanation": "One source reports extended durability while the other reports rapid degradation.",
            }]},
        ),
    )
    l_res = detect_contradictions(claims, question="battery lifespan", use_llm=True)
    assert l_res["total_pairs_flagged"] == 1
    assert l_res["analysis_mode"].startswith("llm (groq:")


def test_verification_agent_downgrades_shared_origin_and_unsupported_claims(monkeypatch):
    from backend.services.llm_service import LLMResult

    sources = [
        {"source_id": "S1", "url": "https://a.com/1", "domain": "a.com", "title": "A", "credibility": {"is_primary_or_authoritative": False, "cited_origin": "Press Release X"}},
        {"source_id": "S2", "url": "https://b.com/2", "domain": "b.com", "title": "B", "credibility": {"is_primary_or_authoritative": False, "cited_origin": "Press Release X"}},
    ]
    claims = [
        {"claim_id": "C1", "claim": "Product efficiency rose 40% in 2026.", "supporting_excerpt": "Product efficiency rose 40% in 2026.", "claim_type": "statistic", "source_id": "S1", "source_url": "https://a.com/1", "source_domain": "a.com"},
        {"claim_id": "C2", "claim": "Efficiency improved by 40 percent this year.", "supporting_excerpt": "Efficiency improved by 40 percent this year.", "claim_type": "statistic", "source_id": "S2", "source_url": "https://b.com/2", "source_domain": "b.com"},
    ]
    comparison = {
        "comparisons": [{
            "claim_1": claims[0]["claim"],
            "claim_2": claims[1]["claim"],
            "domain_1": "a.com",
            "domain_2": "b.com",
            "relationship": "corroborating",
        }]
    }
    monkeypatch.setattr(
        "backend.agents.verification_agent.generate_json",
        lambda **kwargs: LLMResult(
            ok=True,
            provider="groq",
            model="test-model",
            data={"checks": [
                {"claim_id": "C1", "excerpt_support": "supported", "epistemic_type": "fact", "in_scope": True, "shared_origin": True, "note": "Both cite Press Release X."},
                {"claim_id": "C2", "excerpt_support": "partially_supported", "epistemic_type": "assumption", "in_scope": True, "shared_origin": True, "note": "Assumes press release metric generalizes."},
            ]},
        ),
    )
    ver = verify_claims("product efficiency", claims, sources, comparison_result=comparison, use_llm=True)
    assert ver["analysis_mode"].startswith("llm (groq:")
    # C1 downgraded from supported_multi_source -> single_source due to shared origin!
    assert ver["verified_claims"][0]["status"] == "single_source"
    # C2 downgraded to uncertain due to assumption + partial support!
    assert ver["verified_claims"][1]["status"] == "uncertain"


def test_query_agent_semantic_scope_fields(monkeypatch):
    from backend.services.llm_service import LLMResult

    monkeypatch.setattr(
        "backend.agents.query_agent.generate_json",
        lambda **kwargs: LLMResult(
            ok=True,
            provider="groq",
            model="test-model",
            data={
                "cleaned_query": "What are the minimum eligibility criteria for B.Tech CSE admission at JK Lakshmipat University?",
                "intent": "factual",
                "time_sensitive": False,
                "scope_summary": "Undergraduate B.Tech CSE admission eligibility at JK Lakshmipat University",
                "excluded_scope": ["M.Tech", "MBA", "Honours", "other undergraduate programmes"],
                "topics": ["JKLU", "B.Tech CSE", "admission eligibility"],
                "ambiguity_notes": [],
                "suggested_search_queries": ["JKLU B.Tech CSE admission eligibility criteria"],
            },
        ),
    )
    qa = understand_query("minimum joining criteria of taking admission in jklu cse", use_llm=True)
    assert qa["analysis_mode"].startswith("llm (groq:")
    assert "undergraduate" in qa["scope_summary"].lower()
    assert "M.Tech" in qa["excluded_scope"]


