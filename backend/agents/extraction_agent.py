import io
import json
import re
from datetime import datetime
from typing import Any, Optional
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup

from backend.services.cache_service import page_cache
from backend.services.config import get_settings
from backend.services.url_utils import canonicalize_url, get_root_domain, is_safe_public_url

REMOVE_SELECTORS = [
    "script", "style", "nav", "footer", "header", "aside",
    "form", "button", "input", "noscript", "svg", "iframe",
    "dialog", "template",
]

UNWANTED_SELECTORS = [
    '[role="navigation"]',
    '[role="banner"]',
    '[role="contentinfo"]',
    '[aria-label*="navigation" i]',
    '[class*="cookie" i]',
    '[id*="cookie" i]',
    '[class*="advertisement" i]',
    '[id*="advertisement" i]',
    '[class*="social-share" i]',
    '[class*="related-article" i]',
    '[class*="newsletter" i]',
    '[class*="breadcrumb" i]',
    '[class*="sidebar" i]',
    '[class*="comment" i]',
]

UNWANTED_KEYWORDS = [
    "accept all cookies",
    "manage cookies",
    "privacy preference",
    "subscribe to newsletter",
    "sign up for our newsletter",
    "share this page",
    "print this page",
    "skip to main content",
    "enable javascript",
    "you need to enable javascript",
]

DATE_LABEL_PATTERN = re.compile(
    r"^(posted|published|updated|last updated|modified)\s*:\s*[\w\s,/-]+$",
    re.IGNORECASE,
)


CP1252_C1_TRANS = str.maketrans({
    "\x80": "€", "\x82": ",", "\x84": '"', "\x85": "…",
    "\x86": "†", "\x87": "‡", "\x89": "‰", "\x8b": "‹",
    "\x91": "’", "\x92": "’", "\x93": "“", "\x94": "”",
    "\x95": "•", "\x96": "–", "\x97": "—", "\x99": "™",
    "\x9b": "›", "\xa0": " ",
})

_CTRL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")


def clean_text(text: str) -> str:
    cleaned = (text or "").translate(CP1252_C1_TRANS)
    cleaned = _CTRL_CHARS_RE.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


def normalize_text(text: str) -> str:
    text = (text or "").lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def is_valid_block(text: str) -> bool:
    words = text.split()
    lower_text = text.lower()

    if len(words) < 5:
        return False
    if len(text) > 1500:
        return False
    if DATE_LABEL_PATTERN.match(text):
        return False
    if any(keyword in lower_text for keyword in UNWANTED_KEYWORDS):
        return False
    if not re.search(r"[a-zA-Z]{3,}", text):
        return False
    return True


def is_near_duplicate(text: str, existing_blocks: list[str]) -> bool:
    current_words = set(normalize_text(text).split())
    if not current_words:
        return True

    # Check only the most recent 60 blocks to stay fast on low-RAM laptops.
    for existing in existing_blocks[-60:]:
        existing_words = set(normalize_text(existing).split())
        if not existing_words:
            continue
        common = current_words.intersection(existing_words)
        similarity = len(common) / min(len(current_words), len(existing_words))
        if similarity >= 0.85:
            return True
    return False


def _parse_iso_date(raw: Optional[str]) -> Optional[str]:
    if not raw or not isinstance(raw, str):
        return None
    raw = raw.strip()
    # Try ISO formats first (YYYY-MM-DD...)
    m = re.match(r"^(\d{4})-(\d{2})-(\d{2})", raw)
    if m:
        try:
            dt = datetime(int(m.group(1)), int(m.group(2)), int(m.group(3))).date()
            if 1990 <= dt.year <= datetime.now().year + 1:
                return dt.isoformat()
        except ValueError:
            pass

    # Try common human date strings like "January 15, 2025" or "15 Jan 2025"
    for fmt in ("%B %d, %Y", "%b %d, %Y", "%d %B %Y", "%d %b %Y", "%Y/%m/%d"):
        try:
            dt = datetime.strptime(raw.replace("  ", " ")[:24].strip(), fmt).date()
            if 1990 <= dt.year <= datetime.now().year + 1:
                return dt.isoformat()
        except ValueError:
            continue
    return None


def _extract_jsonld_metadata(soup: BeautifulSoup) -> dict[str, Optional[str]]:
    result: dict[str, Optional[str]] = {
        "published_date": None,
        "modified_date": None,
        "author": None,
        "publisher": None,
    }
    for script in soup.find_all("script", attrs={"type": re.compile("ld\\+json", re.I)}):
        raw = script.string or script.get_text()
        if not raw:
            continue
        try:
            data = json.loads(raw.strip())
        except Exception:
            continue

        items = data if isinstance(data, list) else [data]
        stack = list(items)
        while stack:
            node = stack.pop(0)
            if not isinstance(node, dict):
                continue
            if "@graph" in node and isinstance(node["@graph"], list):
                stack.extend(node["@graph"])
            if not result["published_date"] and node.get("datePublished"):
                result["published_date"] = _parse_iso_date(str(node["datePublished"]))
            if not result["modified_date"] and node.get("dateModified"):
                result["modified_date"] = _parse_iso_date(str(node["dateModified"]))
            if not result["author"] and node.get("author"):
                auth = node["author"]
                if isinstance(auth, dict):
                    result["author"] = clean_text(str(auth.get("name", ""))) or None
                elif isinstance(auth, list) and auth and isinstance(auth[0], dict):
                    result["author"] = clean_text(str(auth[0].get("name", ""))) or None
                elif isinstance(auth, str):
                    result["author"] = clean_text(auth) or None
            if not result["publisher"] and node.get("publisher"):
                pub = node["publisher"]
                if isinstance(pub, dict):
                    result["publisher"] = clean_text(str(pub.get("name", ""))) or None
                elif isinstance(pub, str):
                    result["publisher"] = clean_text(pub) or None
    return result


def _extract_page_metadata(soup: BeautifulSoup, final_url: str) -> dict[str, Any]:
    """
    Extract REAL publication/modification dates from page metadata (JSON-LD, meta tags,
    <time>, URL pattern) separately from dates mentioned inside article body text.
    """
    jsonld = _extract_jsonld_metadata(soup)
    published_date = jsonld["published_date"]
    modified_date = jsonld["modified_date"]
    date_source = "json_ld" if published_date else None

    meta_pub_selectors = [
        ("property", "article:published_time"),
        ("property", "og:published_time"),
        ("name", "pubdate"),
        ("name", "publishdate"),
        ("name", "publication_date"),
        ("name", "citation_publication_date"),
        ("name", "citation_date"),
        ("name", "dc.date.issued"),
        ("name", "DC.date.issued"),
        ("name", "date"),
        ("itemprop", "datePublished"),
    ]
    if not published_date:
        for attr, val in meta_pub_selectors:
            tag = soup.find("meta", attrs={attr: re.compile(f"^{re.escape(val)}$", re.I)})
            if tag and tag.get("content"):
                parsed = _parse_iso_date(tag["content"])
                if parsed:
                    published_date = parsed
                    date_source = f"meta:{val}"
                    break

    meta_mod_selectors = [
        ("property", "article:modified_time"),
        ("property", "og:updated_time"),
        ("name", "last-modified"),
        ("itemprop", "dateModified"),
    ]
    if not modified_date:
        for attr, val in meta_mod_selectors:
            tag = soup.find("meta", attrs={attr: re.compile(f"^{re.escape(val)}$", re.I)})
            if tag and tag.get("content"):
                parsed = _parse_iso_date(tag["content"])
                if parsed:
                    modified_date = parsed
                    break

    # Fallback: <time datetime="..."> in top/header/article area
    if not published_date:
        for time_tag in soup.find_all("time", attrs={"datetime": True})[:4]:
            parsed = _parse_iso_date(time_tag.get("datetime"))
            if parsed:
                published_date = parsed
                date_source = "html_time_tag"
                break

    # Fallback: URL containing /YYYY/MM/DD/
    if not published_date:
        url_match = re.search(r"/(20\d{2})/(0[1-9]|1[0-2])/(0[1-9]|[12]\d|3[01])(?:/|$|\b)", final_url)
        if url_match:
            published_date = f"{url_match.group(1)}-{url_match.group(2)}-{url_match.group(3)}"
            date_source = "url_path"

    author = jsonld["author"]
    if not author:
        auth_tag = soup.find("meta", attrs={"name": re.compile("^author$", re.I)})
        if auth_tag and auth_tag.get("content"):
            author = clean_text(auth_tag["content"])[:120] or None

    publisher = jsonld["publisher"]
    if not publisher:
        pub_tag = soup.find("meta", attrs={"property": "og:site_name"})
        if pub_tag and pub_tag.get("content"):
            publisher = clean_text(pub_tag["content"])[:120] or None

    canonical_tag = soup.find("link", attrs={"rel": "canonical"})
    canonical = canonical_tag.get("href") if canonical_tag and canonical_tag.get("href") else final_url

    desc_tag = (
        soup.find("meta", attrs={"name": re.compile("^description$", re.I)})
        or soup.find("meta", attrs={"property": "og:description"})
    )
    meta_description = clean_text(desc_tag.get("content", ""))[:400] if desc_tag else ""

    return {
        "published_date": published_date,
        "modified_date": modified_date,
        "date_source": date_source,
        "author": author,
        "publisher": publisher,
        "canonical_url": canonicalize_url(canonical),
        "meta_description": meta_description,
    }


def extract_webpage(url: str, resolve_dns: bool = False) -> dict[str, Any]:
    """
    Safely fetch and extract readable text + real publication metadata from a webpage.
    Includes SSRF protection, Content-Type checking, response size cap, and TTL cache.
    """
    if not url or not url.strip():
        raise ValueError("URL cannot be empty")

    url = url.strip()
    safe, reason = is_safe_public_url(url, resolve_dns=resolve_dns)
    if not safe:
        raise ValueError(reason)

    settings = get_settings()
    cache_key = f"page::{canonicalize_url(url)}"
    cached = page_cache.get(cache_key)
    if cached is not None:
        return {**cached, "cached": True}

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36 GARUDA-ResearchBot/2.0"
        ),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }

    try:
        chunks = []
        total_bytes = 0
        with httpx.Client(
            timeout=settings.http_timeout_seconds,
            follow_redirects=True,
            headers=headers,
        ) as client:
            with client.stream("GET", url) as response:
                response.raise_for_status()
                final_url = str(response.url)

                # Guard redirect destination too
                final_safe, final_reason = is_safe_public_url(final_url, resolve_dns=resolve_dns)
                if not final_safe:
                    raise ValueError(f"Redirect target blocked: {final_reason}")

                content_type = (response.headers.get("content-type") or "").lower()
                if content_type and not any(t in content_type for t in ("text/html", "application/xhtml", "text/plain")):
                    raise RuntimeError(f"Unsupported content type: {content_type.split(';')[0]}")

                for chunk in response.iter_bytes():
                    total_bytes += len(chunk)
                    chunks.append(chunk)
                    if total_bytes >= settings.max_page_bytes:
                        break

                encoding = response.encoding or "utf-8"

        raw_bytes = b"".join(chunks)
        try:
            raw_html = raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            raw_html = raw_bytes.decode(encoding, errors="replace")
        soup = BeautifulSoup(raw_html, "html.parser")

        # Extract metadata BEFORE decomposing scripts/headers/time tags!
        metadata = _extract_page_metadata(soup, final_url)

        title = (
            clean_text(soup.title.get_text(" ", strip=True))
            if soup.title else "Untitled Page"
        )

        # Remove scripts, navigation, ads and boilerplate.
        for element in soup(REMOVE_SELECTORS):
            element.decompose()
        for selector in UNWANTED_SELECTORS:
            for element in soup.select(selector):
                element.decompose()

        main_content = (
            soup.find("article")
            or soup.find("main")
            or soup.find(id="main-content")
            or soup.find(id="content")
            or soup.find(attrs={"role": "main"})
            or soup.body
            or soup
        )

        content_blocks: list[str] = []
        block_sections: list[dict[str, str]] = []
        current_section = ""
        elements = main_content.find_all(["h1", "h2", "h3", "h4", "p", "li"], recursive=True)

        for element in elements:
            if len(content_blocks) >= 80:
                break
            if element.name == "li" and element.find("li"):
                continue
            text = clean_text(element.get_text(" ", strip=True))
            if not text:
                continue

            # Track short headings like "B.Tech", "M.Tech", "Eligibility", "Ph.D." for claim context.
            if element.name in ("h1", "h2", "h3", "h4"):
                if 2 <= len(text) <= 140 and not any(k in text.lower() for k in UNWANTED_KEYWORDS):
                    current_section = text
                if not is_valid_block(text):
                    continue
            else:
                if not is_valid_block(text):
                    continue

            if is_near_duplicate(text, content_blocks):
                continue
            content_blocks.append(text)
            block_sections.append({"section": current_section, "text": text})

        if len(content_blocks) < 2:
            fallback_text = clean_text(main_content.get_text(" ", strip=True))
            if fallback_text:
                content_blocks = [fallback_text[:4000]]
                block_sections = [{"section": current_section, "text": fallback_text[:4000]}]

        content = "\n\n".join(content_blocks)

        result = {
            "original_url": url,
            "final_url": final_url,
            "canonical_url": metadata["canonical_url"],
            "domain": get_root_domain(final_url),
            "title": title[:220],
            "content": content[:15000],
            "content_blocks": content_blocks,
            "block_sections": block_sections,
            "content_length": len(content),
            "published_date": metadata["published_date"],
            "modified_date": metadata["modified_date"],
            "date_source": metadata["date_source"],
            "author": metadata["author"],
            "publisher": metadata["publisher"],
            "meta_description": metadata["meta_description"],
            "status": "extracted",
            "cached": False,
        }
        page_cache.set(cache_key, result, ttl_seconds=settings.cache_ttl_seconds)
        return result

    except ValueError:
        raise
    except httpx.HTTPError as error:
        raise RuntimeError(f"Could not access webpage: {str(error)}")


def extract_open_access_pdf(url: str, max_pages: int = 8, max_chars: int = 16000) -> list[dict[str, str]]:
    """
    Safely fetch and extract text from a legitimately accessible open-access PDF.
    Enforces SSRF check, byte cap, timeout, and page cap. Never bypasses paywalls.
    """
    try:
        from pypdf import PdfReader
    except ImportError:
        return []

    safe, reason = is_safe_public_url(url, resolve_dns=False)
    if not safe:
        raise ValueError(reason)

    settings = get_settings()
    headers = {
        "User-Agent": "GARUDA-ResearchEngine/2.1 (open-access PDF reader)",
        "Accept": "application/pdf,*/*;q=0.5",
    }
    chunks: list[bytes] = []
    total_bytes = 0
    with httpx.Client(timeout=float(max(settings.http_timeout_seconds, 20)), follow_redirects=True, headers=headers) as client:
        with client.stream("GET", url) as resp:
            resp.raise_for_status()
            final_safe, _ = is_safe_public_url(str(resp.url), resolve_dns=False)
            if not final_safe:
                return []
            ctype = (resp.headers.get("content-type") or "").lower()
            if ctype and "pdf" not in ctype and not str(resp.url).lower().endswith(".pdf"):
                return []
            for chunk in resp.iter_bytes():
                total_bytes += len(chunk)
                chunks.append(chunk)
                if total_bytes >= settings.max_pdf_bytes:
                    break

    raw = b"".join(chunks)
    if not raw.startswith(b"%PDF"):
        return []

    reader = PdfReader(io.BytesIO(raw))
    sections: list[dict[str, str]] = []
    total_chars = 0
    for idx, page in enumerate(reader.pages[:max_pages], 1):
        txt = clean_text(page.extract_text() or "")
        if len(txt.split()) < 8:
            continue
        sections.append({"section": f"Page {idx}", "text": txt[:2500]})
        total_chars += len(txt)
        if total_chars >= max_chars:
            break
    return sections


def extract_academic_source(record: dict[str, Any], allow_full_text_fetch: bool = True) -> dict[str, Any]:
    """
    Process a normalized AcademicSource dict with honest content-access labeling:
      1. Eligible open-access Europe PMC full-text XML (when OA & in EPMC)
      2. Eligible open-access PDF (when OA & PDF URL exists & accessible)
      3. Abstract-only fallback (clearly labeled 'abstract_only')
      4. Metadata-only fallback (clearly labeled 'metadata_only')
    Never bypasses paywalls or claims to have read full text when only an abstract exists.
    """
    abstract = clean_text(record.get("abstract") or "")
    url = record.get("url") or record.get("landing_page_url") or ""
    full_text_url = record.get("full_text_url") or ""
    pmcid = record.get("pmcid") or ""
    is_oa = str(record.get("open_access_status") or "").lower() in ("open_access", "gold", "green", "hybrid", "bronze")

    block_sections: list[dict[str, str]] = []
    content_access = "metadata_only"

    if abstract:
        block_sections.append({"section": "Abstract", "text": abstract})
        content_access = "abstract_only"

    if allow_full_text_fetch and is_oa:
        # Priority 1: Europe PMC open-access full-text XML
        if pmcid and "europepmc.org" in full_text_url and "fullTextXML" in full_text_url:
            try:
                from backend.sources.europe_pmc import fetch_europe_pmc_full_text_xml
                xml_sections = fetch_europe_pmc_full_text_xml(pmcid, max_chars=14000)
                if xml_sections:
                    block_sections.extend(xml_sections)
                    content_access = "full_text_xml"
            except Exception:
                pass

        # Priority 2: Legitimate open-access PDF (only if XML did not yield full text)
        if content_access in ("abstract_only", "metadata_only") and full_text_url:
            lower_ft = full_text_url.lower()
            if lower_ft.endswith(".pdf") or "/pdf/" in lower_ft:
                try:
                    pdf_sections = extract_open_access_pdf(full_text_url, max_pages=6, max_chars=12000)
                    if pdf_sections:
                        block_sections.extend(pdf_sections)
                        content_access = "full_text_pdf"
                except Exception:
                    pass

    content_blocks = [b["text"] for b in block_sections if b.get("text")]
    full_content = "\n\n".join(content_blocks)[:15000]

    authors = record.get("authors") or []
    author_str = ", ".join(authors[:3]) + (" et al." if len(authors) > 3 else "") if authors else None

    return {
        "title": record.get("title") or "Untitled Publication",
        "url": url,
        "original_url": url,
        "canonical_url": canonicalize_url(url) if url else "",
        "domain": get_root_domain(url) if url else (record.get("provider") or "academic"),
        "snippet": abstract[:380] if abstract else "",
        "meta_description": abstract[:380] if abstract else "",
        "abstract": abstract or None,
        "content": full_content,
        "content_blocks": content_blocks,
        "block_sections": block_sections,
        "content_length": len(full_content),
        "content_access": content_access,
        "published_date": record.get("publication_date"),
        "publication_year": record.get("publication_year"),
        "modified_date": None,
        "date_source": f"api:{record.get('provider', 'academic')}" if record.get("publication_date") else None,
        "author": author_str,
        "authors": authors,
        "journal": record.get("journal"),
        "publisher": record.get("publisher"),
        "doi": record.get("doi"),
        "pmid": record.get("pmid"),
        "pmcid": pmcid or None,
        "arxiv_id": record.get("arxiv_id"),
        "openalex_id": record.get("openalex_id"),
        "landing_page_url": record.get("landing_page_url"),
        "full_text_url": full_text_url or None,
        "open_access_status": record.get("open_access_status", "unknown"),
        "license_information": record.get("license_information"),
        "source_type": record.get("source_type", "academic_repository"),
        "source_category": record.get("source_category", "D"),
        "peer_review_status": record.get("peer_review_status", "unknown"),
        "retraction_status": record.get("retraction_status", "unknown"),
        "citation_count": record.get("citation_count"),
        "institutions": record.get("institutions") or [],
        "provider": record.get("provider"),
        "providers": record.get("providers") or ([record.get("provider")] if record.get("provider") else []),
        "provider_ids": record.get("provider_ids") or {},
        "raw_metadata_reference": record.get("raw_metadata_reference") or {},
        "discovery_role": record.get("discovery_role", "primary"),
        "matched_query": record.get("matched_query", ""),
        "cached": False,
    }
