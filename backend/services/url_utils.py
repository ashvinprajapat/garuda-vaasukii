import ipaddress
import re
import socket
from urllib.parse import parse_qsl, urlencode, urljoin, urlparse, urlunparse

# Common multi-part public suffixes so "site.gov.in" and "news.bbc.co.uk"
# are grouped accurately for source-independence checking.
MULTI_PART_SUFFIXES = {
    "gov.in", "ac.in", "edu.in", "co.in", "org.in", "net.in", "res.in", "nic.in",
    "co.uk", "org.uk", "gov.uk", "ac.uk",
    "com.au", "gov.au", "edu.au", "org.au",
    "co.jp", "go.jp", "ac.jp",
    "gov.br", "com.br", "org.br",
    "gc.ca", "gov.ca",
}

TRACKING_PARAMS = {
    "utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content",
    "utm_id", "fbclid", "gclid", "mc_cid", "mc_eid", "ref", "ref_src", "source",
}

# Intentionally conservative stopwords: DO NOT drop research-intent words
# like "cure", "treatment", "benefits", "risks", "causes", "symptoms", "compare".
CONSERVATIVE_STOPWORDS = {
    "the", "is", "are", "was", "were", "be", "been", "being",
    "a", "an", "and", "or", "but", "if", "then", "than",
    "of", "to", "in", "on", "at", "by", "for", "with", "from", "as", "into",
    "that", "this", "these", "those", "it", "its", "they", "them", "their",
    "what", "why", "how", "when", "where", "which", "who", "whom", "whose",
    "does", "do", "did", "can", "could", "should", "would", "will", "shall",
    "may", "might", "has", "have", "had", "there", "here", "about", "also", "among", "between",
    "tell", "me", "explain", "find", "search", "research", "please", "give",
    "know", "want", "need", "very", "just", "more", "most", "some", "any",
}


def normalize_url(raw_url: str) -> str | None:
    if not raw_url:
        return None
    raw_url = raw_url.strip()

    if raw_url.startswith("/"):
        raw_url = urljoin("https://duckduckgo.com", raw_url)
    elif raw_url.startswith("//"):
        raw_url = "https:" + raw_url
    elif not urlparse(raw_url).scheme:
        raw_url = "https://" + raw_url

    parsed = urlparse(raw_url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return None

    return raw_url


def canonicalize_url(raw_url: str) -> str:
    """Normalize URL for reliable duplicate detection (removes tracking params & fragments)."""
    normalized = normalize_url(raw_url)
    if not normalized:
        return (raw_url or "").strip().lower()

    parsed = urlparse(normalized)
    host = (parsed.hostname or "").lower()
    for prefix in ("www.", "m.", "amp."):
        if host.startswith(prefix) and len(host) > len(prefix) + 3:
            host = host[len(prefix):]

    filtered_query = [
        (k, v) for k, v in parse_qsl(parsed.query, keep_blank_values=False)
        if k.lower() not in TRACKING_PARAMS
    ]
    filtered_query.sort()

    path = re.sub(r"/{2,}", "/", parsed.path or "").rstrip("/")
    query = urlencode(filtered_query)
    return urlunparse(("https", host, path, "", query, ""))


def get_hostname(url: str) -> str:
    try:
        host = (urlparse(url).hostname or "").lower().strip(".")
        if host.startswith("www."):
            host = host[4:]
        return host
    except Exception:
        return ""


def get_root_domain(url: str) -> str:
    """Extract base registrable domain so blog.example.com and www.example.com match."""
    host = get_hostname(url)
    if not host:
        return ""
    # Handle IP addresses directly
    try:
        ipaddress.ip_address(host)
        return host
    except ValueError:
        pass

    parts = host.split(".")
    if len(parts) <= 2:
        return host

    last_two = ".".join(parts[-2:])
    if last_two in MULTI_PART_SUFFIXES and len(parts) >= 3:
        return ".".join(parts[-3:])
    return last_two


def is_safe_public_url(url: str, resolve_dns: bool = False) -> tuple[bool, str]:
    """Basic SSRF protection: allow only public http/https hosts."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        return False, "Only HTTP and HTTPS URLs are allowed"

    host = (parsed.hostname or "").lower().strip(".")
    if not host:
        return False, "Missing hostname"

    if host in ("localhost", "localhost.localdomain") or host.endswith((".local", ".internal")):
        return False, "Private/local hostnames are blocked"

    # Reject direct IP literals pointing to private/loopback/reserved networks
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            return False, "Private or reserved IP address is blocked"
        return True, ""
    except ValueError:
        pass

    if resolve_dns:
        try:
            infos = socket.getaddrinfo(host, None)
            for info in infos:
                addr = info[4][0]
                ip = ipaddress.ip_address(addr)
                if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
                    return False, "Hostname resolves to a non-public IP address"
        except socket.gaierror:
            return False, "Could not resolve hostname"
        except Exception:
            pass

    return True, ""


def stem_token(word: str) -> str:
    """Lightweight English stemmer with zero external dependencies."""
    if len(word) <= 3:
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("ation") and len(word) > 6:
        return word[:-5] + "e"
    if word.endswith("ment") and len(word) > 6:
        return word[:-4]
    if word.endswith("ness") and len(word) > 6:
        return word[:-4]
    if word.endswith("ing") and len(word) > 5:
        base = word[:-3]
        if len(base) >= 3 and base[-1] == base[-2]:
            base = base[:-1]
        return base
    if word.endswith("ed") and len(word) > 4:
        base = word[:-2]
        if len(base) >= 3 and base[-1] == base[-2]:
            base = base[:-1]
        return base
    if word.endswith("es") and len(word) > 4:
        return word[:-2]
    if word.endswith("s") and not word.endswith("ss") and len(word) > 3:
        return word[:-1]
    return word


def raw_tokens(text: str) -> list[str]:
    return re.findall(r"\b[a-z0-9]+(?:-[a-z0-9]+)?\b", (text or "").lower())


def content_tokens(text: str, use_stemming: bool = True) -> set[str]:
    tokens = set()
    for token in raw_tokens(text):
        if len(token) < 2 or token in CONSERVATIVE_STOPWORDS:
            continue
        tokens.add(stem_token(token) if use_stemming else token)
    return tokens


def jaccard_similarity(set1: set[str], set2: set[str]) -> float:
    if not set1 or not set2:
        return 0.0
    union = set1 | set2
    return len(set1 & set2) / len(union) if union else 0.0


def overlap_similarity(set1: set[str], set2: set[str]) -> float:
    if not set1 or not set2:
        return 0.0
    return len(set1 & set2) / min(len(set1), len(set2))


def extract_years(text: str) -> set[str]:
    return set(re.findall(r"\b(?:19|20)\d{2}\b", text or ""))


def extract_numbers(text: str, exclude_years: bool = True) -> set[str]:
    """Extract numeric quantities (with optional % / $ / units), optionally excluding bare years."""
    raw = re.findall(r"(?<![A-Za-z0-9])\$?\d+(?:,\d{3})*(?:\.\d+)?%?", text or "")
    cleaned = set()
    for item in raw:
        norm = item.replace(",", "")
        if exclude_years and re.fullmatch(r"(?:19|20)\d{2}", norm):
            continue
        cleaned.add(norm)
    return cleaned


# ==================== GENERIC QUERY SCOPE HELPERS ====================
_LEVEL_PATTERNS: dict[str, str] = {
    "pg": r"\b(?:m\.?\s?tech|mtech|m\.e\.?|m\.?\s?sc|msc|m\.a\.?|mca|mba|m\.?\s?des|mdes|post[\s-]?graduate|pg|master'?s?\s+degree|masters|master'?s|gate|cat\s+(?:score|exam|20\d{2})|doctoral|ph\.?\s?d|phd|doctorate)\b",
    "mtech": r"\b(?:m\.?\s?tech|mtech)\b",
    "phd": r"\b(?:ph\.?\s?d|phd|doctoral|doctorate)\b",
    "masters": r"\b(?:master'?s?\s+degree|masters|master'?s|m\.?\s?sc|msc|mca|mba|m\.?\s?des|mdes|cat\s+(?:score|exam|20\d{2}))\b",
    "honours": r"\b(?:honours|honors|hons\.?)\b",
    "ug_btech": r"\b(?:b\.?\s?tech|btech|b\.e\.?|bachelor\s+of\s+technology|bachelor\s+of\s+engineering|undergraduate|ug)\b",
    "other_ug_bba": r"\b(?:bba|bachelor\s+of\s+business\s+administration|fintech|logistics|supply\s+chain)\b",
    "other_ug_bdes": r"\b(?:b\.?\s?des|bdes|bachelor\s+of\s+design|jk[\s-]?det|design\s+entrance)\b",
    "other_ug_bca_bsc": r"\b(?:bca|b\.?\s?sc|bsc|b\.?\s?com|bcom|b\.a\.?)\b",
    "international": r"\b(?:foreign\s+nationals?|pio|nri|non-resident\s+indian)\b",
    "lateral": r"\b(?:lateral\s+entry|transfer\s+admission)\b",
}

_CSE_ENGINEERING_CUES = r"\b(?:cse|cs|it|ece|eee|mechanical|civil|b\.?\s?tech|btech|engineering|computer\s+science)\b"
_ADMISSION_CUES = r"\b(?:admission|admissions|eligibility|eligible|criteria|joining|requirements?|qualifying|cutoff|cut-off|apply|enroll|enrol|entrance|marks|percentage|cgpa|10\+2|class\s*12|class\s*xii)\b"


def detect_query_scope(question: str) -> dict[str, object]:
    """
    Detect question type (e.g., admission/eligibility) and programme/level scope
    generically from the user's question so unrequested programmes are excluded
    from the synthesized Overall Answer.
    """
    lower = (question or "").replace("\u2019", "'").replace("\u2018", "'").lower()
    is_admission_query = bool(re.search(_ADMISSION_CUES, lower))
    is_engineering_ug_cue = bool(re.search(_CSE_ENGINEERING_CUES, lower))

    wants_pg = bool(re.search(_LEVEL_PATTERNS["pg"], lower))
    wants_mtech = bool(re.search(_LEVEL_PATTERNS["mtech"], lower))
    wants_phd = bool(re.search(_LEVEL_PATTERNS["phd"], lower))
    wants_masters = bool(re.search(_LEVEL_PATTERNS["masters"], lower))
    wants_honours = bool(re.search(_LEVEL_PATTERNS["honours"], lower))
    wants_bba = bool(re.search(_LEVEL_PATTERNS["other_ug_bba"], lower))
    wants_bdes = bool(re.search(_LEVEL_PATTERNS["other_ug_bdes"], lower))
    wants_intl = bool(re.search(_LEVEL_PATTERNS["international"], lower))
    wants_lateral = bool(re.search(_LEVEL_PATTERNS["lateral"], lower))

    # Default engineering/CSE admission queries without PG cues to undergraduate B.Tech scope.
    assume_ug_btech = bool(is_admission_query and is_engineering_ug_cue and not wants_pg)

    excluded_groups: dict[str, str] = {}
    if is_admission_query:
        if not wants_mtech and not wants_pg:
            excluded_groups["M.Tech"] = _LEVEL_PATTERNS["mtech"]
        if not wants_phd and not wants_pg:
            excluded_groups["Ph.D./Doctoral"] = _LEVEL_PATTERNS["phd"]
        if not wants_masters and not wants_pg:
            excluded_groups["Master's/PG"] = _LEVEL_PATTERNS["masters"]
        if not wants_honours:
            excluded_groups["Honours"] = _LEVEL_PATTERNS["honours"]
        if assume_ug_btech and not wants_bba:
            excluded_groups["BBA/Management"] = _LEVEL_PATTERNS["other_ug_bba"]
        if assume_ug_btech and not wants_bdes:
            excluded_groups["B.Des/Design"] = _LEVEL_PATTERNS["other_ug_bdes"]
        if not wants_lateral:
            excluded_groups["Lateral Entry"] = _LEVEL_PATTERNS["lateral"]

    return {
        "is_admission_query": is_admission_query,
        "assume_ug_btech": assume_ug_btech,
        "wants_pg": wants_pg,
        "wants_honours": wants_honours,
        "wants_intl": wants_intl,
        "excluded_groups": excluded_groups,
    }


def evaluate_claim_scope(text: str, section: str, scope: dict[str, object]) -> tuple[bool, list[str], bool]:
    """
    Evaluate whether a claim (plus its page section heading) matches the user's query scope.
    Returns (in_scope, excluded_reasons, is_target_program_explicit).
    """
    if not scope or not scope.get("is_admission_query"):
        return True, [], False

    section_lower = (section or "").replace("\u2019", "'").replace("\u2018", "'").lower()
    text_lower = (text or "").replace("\u2019", "'").replace("\u2018", "'").lower()
    excluded_groups: dict[str, str] = scope.get("excluded_groups") or {}  # type: ignore[assignment]

    # Check if the claim text itself explicitly mentions the target UG B.Tech programme
    text_mentions_target = bool(
        scope.get("assume_ug_btech")
        and (
            re.search(_LEVEL_PATTERNS["ug_btech"], text_lower)
            or re.search(r"\b(?:english,\s*mathematics,\s*physics|physics,?\s*(?:chemistry|mathematics)|pcm)\b", text_lower)
        )
    )
    target_match = bool(
        text_mentions_target
        or (scope.get("assume_ug_btech") and re.search(_LEVEL_PATTERNS["ug_btech"], section_lower))
    )

    # Check if claim explicitly requires a Bachelor's/B.Tech degree as the *qualifying* input
    # (that means it is a PG/Ph.D. criterion, NOT a UG B.Tech admission criterion!).
    is_pg_prerequisite = bool(
        scope.get("assume_ug_btech")
        and re.search(
            r"\b(?:(?:in|of)\s+(?:allied\s+disciplines?\s+of\s+)?b\.?\s?e\.?\s*/?\s*b\.?\s?tech|b\.?\s?tech\.?\s*/?\s*be\b|qualifying\s+examination\s+is\s+bachelor'?s|bachelor'?s\s+degree\s+in\s+relevant|4-year\s+b\.?\s?sc)\b",
            text_lower,
        )
    )

    reasons: list[str] = []
    if is_pg_prerequisite:
        reasons.append("Postgraduate/Ph.D. prerequisite")

    for label, pattern in excluded_groups.items():
        in_section = bool(re.search(pattern, section_lower))
        in_text = bool(re.search(pattern, text_lower))
        if not (in_section or in_text):
            continue
        # Only keep shared UG policy sentences if the SENTENCE ITSELF names B.Tech/UG
        # (prevents keeping "For BBA programmes..." when section heading happens to mention B.Tech).
        if label in ("BBA/Management", "B.Des/Design") and text_mentions_target and not in_section:
            continue
        if label not in reasons:
            reasons.append(label)

    in_scope = len(reasons) == 0
    return in_scope, reasons, target_match


def get_independence_key(item: dict) -> str:
    """
    Distinguish true source independence from database duplication:
    - For scholarly works with a stable ID (DOI, PMID, arXiv ID, OpenAlex ID),
      each distinct publication is independent (even if hosted on doi.org or pubmed).
    - For general web pages without a scholarly ID, group by root domain so
      www.example.com and blog.example.com count as ONE source.
    """
    if not isinstance(item, dict):
        return ""
    doi = str(item.get("doi") or "").strip().lower()
    if doi:
        return f"doi:{doi}"
    pmid = str(item.get("pmid") or "").strip()
    if pmid:
        return f"pmid:{pmid}"
    arxiv_id = str(item.get("arxiv_id") or "").strip().lower()
    if arxiv_id:
        base_aid = re.sub(r"v\d+$", "", arxiv_id)
        return f"arxiv:{base_aid}"
    openalex_id = str(item.get("openalex_id") or "").strip().lower()
    if openalex_id:
        return f"oa:{openalex_id}"
    return str(item.get("source_domain") or item.get("domain") or get_root_domain(item.get("source_url") or item.get("url") or ""))


