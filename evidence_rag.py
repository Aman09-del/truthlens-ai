import html
import os
import re
from urllib.parse import quote_plus
import xml.etree.ElementTree as ET

import requests
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

REQUEST_TIMEOUT = 8
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    )
}

# Transparent heuristic lists (viva mein clearly explain karne ke liye)
FACT_CHECK_SOURCES = {
    "alt news", "boom", "boomlive", "vishvas news", "factly", "politifact",
    "snopes", "afp fact check", "reuters fact check", "newschecker",
    "webqoof", "india today fact check", "factcheck.org", "full fact",
    "logically facts", "pib fact check", "thip media", "newsmeter",
}

TIER1_SOURCES = FACT_CHECK_SOURCES | {
    "reuters", "associated press", "ap news", "bbc", "afp", "pti", "ani",
    "the hindu", "indian express", "hindustan times", "times of india",
    "ndtv", "livemint", "mint", "economic times", "business standard",
    "financial times", "new york times", "washington post", "the guardian",
    "al jazeera", "npr", "cnbc", "bloomberg", "dd news", "air news",
    "isro", "pib", "rbi", "who", "nasa", "nature", "science", "the print",
    "scroll", "deccan herald", "tribune india", "telegraph india",
}

DEBUNK_PATTERNS = [
    r"\bfake\b", r"\bhoax\b", r"\bfalse\b", r"\bmisleading\b", r"\bdebunk(?:ed|ing|s)?\b",
    r"\bfact[\s-]?check\b", r"\brumou?r\b", r"\bfabricated\b", r"\bscam\b",
    r"\bnot true\b", r"\buntrue\b", r"\bmyth\b", r"\bmorphed\b", r"\bdoctored\b",
    r"\bbaseless\b", r"\bno evidence\b", r"\bviral claim\b", r"\bviral message\b",
    r"\bmiscaptioned\b", r"\baltered\b", r"\bdoes not cure\b", r"\bwon't charge\b",
]

FALSE_RATING_TERMS = (
    "false", "fake", "hoax", "misleading", "fabricated", "scam",
    "pants on fire", "altered", "miscaptioned", "mostly false", "incorrect",
    "unproven", "no evidence", "satire",
)
TRUE_RATING_TERMS = ("true", "accurate", "correct", "mostly true")


def _clean_html(raw: str) -> str:
    text = html.unescape(str(raw or ""))
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _extract_tokens(text: str) -> list[str]:
    text = re.sub(r"http\S+|www\S+", "", str(text or ""))
    words = re.findall(r"[A-Za-z0-9]+", text)
    tokens = []
    for w in words:
        wl = w.lower()
        if wl in ENGLISH_STOP_WORDS:
            continue
        if len(wl) < 3 and not wl.isdigit():
            continue
        tokens.append(wl)
    return tokens


def _token_root(token: str) -> str:
    # Simple stem-lite matching: "launched" ~ "launches", "charging" ~ "charge"
    return token[:5] if len(token) >= 6 else token


def build_search_query(claim: str, max_words: int = 12) -> str:
    cleaned = re.sub(
        r"^(breaking|shocking|unbelievable|urgent|alert|watch|viral)\s*[:!\-]+\s*",
        "",
        str(claim or "").strip(),
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"http\S+|www\S+", "", cleaned)
    cleaned = re.sub(r"[^\w\s\-]", " ", cleaned)
    words = cleaned.split()

    kept = []
    seen = set()
    for w in words:
        wl = w.lower()
        if wl in ENGLISH_STOP_WORDS and not w.isupper():
            continue
        if len(wl) < 2 and not wl.isdigit():
            continue
        if wl not in seen:
            seen.add(wl)
            kept.append(w)
        if len(kept) >= max_words:
            break

    if not kept:
        return " ".join(words[:max_words])
    return " ".join(kept)


def get_source_tier(publisher: str) -> tuple[str, float, bool]:
    pub_low = (publisher or "").lower().strip()
    is_factcheck = any(fc in pub_low for fc in FACT_CHECK_SOURCES)
    if is_factcheck:
        return "Fact-Checker", 1.0, True
    if any(src in pub_low for src in TIER1_SOURCES):
        return "Tier-1 News/Official", 0.9, False
    return "Other Outlet", 0.55, False


def _detect_debunk_cue(text: str) -> list[str]:
    low = (text or "").lower()
    hits = []
    for pat in DEBUNK_PATTERNS:
        m = re.search(pat, low)
        if m:
            hits.append(m.group(0))
    return sorted(set(hits))


def fetch_google_news_rss(query: str, max_items: int = 12) -> list[dict]:
    encoded = quote_plus(query)
    editions = [
        f"https://news.google.com/rss/search?q={encoded}&hl=en-IN&gl=IN&ceid=IN:en",
        f"https://news.google.com/rss/search?q={encoded}&hl=en-US&gl=US&ceid=US:en",
    ]
    articles = []
    seen_titles = set()

    for url in editions:
        try:
            resp = requests.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT)
            resp.raise_for_status()
            root = ET.fromstring(resp.content)
        except Exception:
            continue

        for item in root.findall("./channel/item"):
            title_raw = _clean_html(item.findtext("title") or "")
            source = _clean_html(item.findtext("source") or "")
            link = (item.findtext("link") or "").strip()
            pub_date = _clean_html(item.findtext("pubDate") or "")
            snippet = _clean_html(item.findtext("description") or "")

            # Google News titles often end with " - Publisher"
            title = title_raw
            if source and title_raw.endswith(f" - {source}"):
                title = title_raw[: -(len(source) + 3)].strip()
            elif not source and " - " in title_raw:
                title, source = [p.strip() for p in title_raw.rsplit(" - ", 1)]

            if not title:
                continue

            norm_key = re.sub(r"\W+", "", title.lower())[:70]
            if norm_key in seen_titles:
                continue
            seen_titles.add(norm_key)

            articles.append(
                {
                    "title": title,
                    "source": source or "Unknown",
                    "link": link,
                    "published": pub_date,
                    "snippet": snippet,
                    "origin": "Google News RSS",
                    "textual_rating": "",
                }
            )
            if len(articles) >= max_items:
                return articles
    return articles


def fetch_google_factcheck(query: str, api_key: str, max_items: int = 5) -> list[dict]:
    if not api_key:
        return []
    url = "https://factchecktools.googleapis.com/v1alpha1/claims:search"
    params = {"query": query, "key": api_key, "languageCode": "en", "pageSize": max_items}
    results = []
    try:
        resp = requests.get(url, params=params, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        data = resp.json()
    except Exception:
        return []

    for claim_obj in data.get("claims", []):
        claim_text = claim_obj.get("text", "")
        for rev in claim_obj.get("claimReview", []):
            pub = rev.get("publisher", {}).get("name", "Fact-Checker")
            results.append(
                {
                    "title": rev.get("title") or claim_text,
                    "source": pub,
                    "link": rev.get("url", ""),
                    "published": rev.get("reviewDate", ""),
                    "snippet": claim_text,
                    "origin": "Google Fact Check API",
                    "textual_rating": rev.get("textualRating", ""),
                }
            )
    return results


def retrieve_and_rank_evidence(
    claim: str,
    factcheck_api_key: str | None = None,
    top_k: int = 8,
) -> dict:
    query = build_search_query(claim)
    if not query:
        return {
            "query": "",
            "evidence": [],
            "summary": {
                "total_found": 0,
                "relevant_count": 0,
                "tier1_support": 0,
                "total_support": 0,
                "debunk_count": 0,
                "factcheck_refuted": 0,
                "factcheck_confirmed": 0,
                "fetch_error": "Claim text empty hai.",
            },
        }

    api_key = (factcheck_api_key or os.getenv("GOOGLE_FACTCHECK_API_KEY") or "").strip()
    fc_items = fetch_google_factcheck(query, api_key) if api_key else []
    news_items = fetch_google_news_rss(query, max_items=14)
    raw_items = fc_items + news_items

    if not raw_items:
        return {
            "query": query,
            "evidence": [],
            "summary": {
                "total_found": 0,
                "relevant_count": 0,
                "tier1_support": 0,
                "total_support": 0,
                "debunk_count": 0,
                "factcheck_refuted": 0,
                "factcheck_confirmed": 0,
                "fetch_error": "Koi live result fetch nahi hua (internet ya query check karein).",
            },
        }

    # TF-IDF cosine similarity (RAG ranker)
    docs = [f"{item['title']} {item['snippet']}" for item in raw_items]
    try:
        vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        mat = vec.fit_transform([query] + docs)
        cos_scores = cosine_similarity(mat[0:1], mat[1:]).flatten()
    except ValueError:
        cos_scores = [0.0] * len(raw_items)

    claim_roots = {_token_root(t) for t in _extract_tokens(query)}
    ranked = []

    for item, cos_s in zip(raw_items, cos_scores):
        doc_text = f"{item['title']} {item['snippet']}"
        doc_roots = {_token_root(t) for t in _extract_tokens(doc_text)}
        overlap = len(claim_roots & doc_roots) / max(len(claim_roots), 1)

        relevance = float(0.45 * float(cos_s) + 0.55 * overlap)
        tier_label, cred_weight, is_factcheck = get_source_tier(item["source"])
        debunk_hits = _detect_debunk_cue(doc_text)
        rating_low = (item.get("textual_rating") or "").lower()

        # Stance tagging (transparent heuristic)
        if item["origin"] == "Google Fact Check API" and rating_low:
            if any(term in rating_low for term in FALSE_RATING_TERMS):
                stance = "refutes"
            elif any(term in rating_low for term in TRUE_RATING_TERMS):
                stance = "supports"
            else:
                stance = "mixed"
        elif is_factcheck or debunk_hits:
            stance = "refutes" if debunk_hits else "mixed"
        else:
            stance = "supports"

        # Filter noise (keep strong lexical/semantic matches only)
        is_relevant = (
            item["origin"] == "Google Fact Check API"
            or relevance >= 0.22
            or overlap >= 0.34
        )
        if not is_relevant:
            continue

        rank_score = relevance * (0.65 + 0.35 * cred_weight)
        ranked.append(
            {
                **item,
                "tier": tier_label,
                "credibility_weight": round(cred_weight, 2),
                "is_factcheck": is_factcheck,
                "overlap": round(overlap, 2),
                "cosine_sim": round(float(cos_s), 2),
                "relevance": round(relevance, 2),
                "rank_score": round(rank_score, 3),
                "stance": stance,
                "debunk_cues": debunk_hits,
            }
        )

    ranked.sort(key=lambda x: x["rank_score"], reverse=True)
    top_items = ranked[:top_k]

    tier1_support = sum(
        1 for x in top_items if x["stance"] == "supports" and x["credibility_weight"] >= 0.9
    )
    total_support = sum(1 for x in top_items if x["stance"] == "supports")
    debunk_count = sum(1 for x in top_items if x["stance"] == "refutes")
    factcheck_refuted = sum(
        1 for x in top_items if x["stance"] == "refutes" and x["is_factcheck"]
    )
    factcheck_confirmed = sum(
        1
        for x in top_items
        if x["origin"] == "Google Fact Check API" and x["stance"] == "supports"
    )

    return {
        "query": query,
        "evidence": top_items,
        "summary": {
            "total_found": len(raw_items),
            "relevant_count": len(top_items),
            "tier1_support": tier1_support,
            "total_support": total_support,
            "debunk_count": debunk_count,
            "factcheck_refuted": factcheck_refuted,
            "factcheck_confirmed": factcheck_confirmed,
            "fetch_error": None,
        },
    }


def compute_hybrid_verdict(model_fake_prob: float, rag_result: dict) -> dict:
    """Combines ML/DL text prediction with retrieved live evidence."""
    s = rag_result["summary"]
    model_is_real = model_fake_prob < 0.5

    if s["factcheck_refuted"] >= 1:
        return {
            "final_label": "LIKELY FAKE (Debunked by Fact-Check Source)",
            "status": "refuted",
            "reason": (
                f"{s['factcheck_refuted']} fact-check report(s) ne is claim ko "
                "false/misleading/hoax ke roop mein flag kiya hai."
            ),
        }

    if s["factcheck_confirmed"] >= 1 and s["debunk_count"] == 0:
        return {
            "final_label": "LIKELY REAL (Confirmed by Fact-Check Source)",
            "status": "supported",
            "reason": f"{s['factcheck_confirmed']} fact-check source(s) ne is claim ko true rate kiya hai.",
        }

    if s["debunk_count"] >= 2 or (
        s["debunk_count"] >= 1
        and any(
            x["stance"] == "refutes" and x["credibility_weight"] >= 0.9
            for x in rag_result["evidence"]
        )
    ):
        return {
            "final_label": "LIKELY FAKE (Debunking Reports Found)",
            "status": "refuted",
            "reason": (
                f"{s['debunk_count']} relevant article(s) mein debunking/hoax signals mile hain."
            ),
        }

    if (s["tier1_support"] >= 2 or s["total_support"] >= 3) and s["debunk_count"] == 0:
        if not model_is_real:
            return {
                "final_label": "LIKELY REAL (Live Evidence Overrides Model)",
                "status": "supported",
                "reason": (
                    f"Model ne style ki wajah se Fake ({model_fake_prob*100:.1f}%) bola, "
                    f"lekin {s['tier1_support']} Tier-1 aur total {s['total_support']} "
                    "live reports bina debunk cues ke is claim ko corroborate kar rahe hain."
                ),
            }
        return {
            "final_label": "LIKELY REAL (Model + Live Evidence Agree)",
            "status": "supported",
            "reason": (
                f"Model aur {s['tier1_support']} Tier-1 (total {s['total_support']}) "
                "live news sources dono is claim ke support mein align karte hain."
            ),
        }

    if s["tier1_support"] >= 1 and s["debunk_count"] == 0:
        return {
            "final_label": "PARTIALLY CORROBORATED (Limited Credible Sources)",
            "status": "mixed",
            "reason": (
                "Sirf 1 Tier-1 source mila hai. Ise Human-in-the-Loop ya additional "
                "official sources se cross-check karna chahiye."
            ),
        }

    return {
        "final_label": "UNVERIFIED (Insufficient Live Evidence)",
        "status": "insufficient",
        "reason": (
            "Live web news mein strong corroboration ya debunk report nahi mili. "
            f"Text-style model alone: {'REAL' if model_is_real else 'FAKE'} "
            f"({(1 - model_fake_prob if model_is_real else model_fake_prob)*100:.1f}%)."
        ),
    }


if __name__ == "__main__":
    test_claims = [
        ("ISRO Edge Case", "ISRO successfully launched a new weather satellite into orbit today.", 0.988),
        ("RBI Policy", "The Reserve Bank kept the benchmark interest rate unchanged citing inflation trends.", 0.001),
        ("Lemon Water Hoax", "SHOCKING: Drinking hot lemon water cures every type of cancer in 48 hours!", 1.000),
        ("WhatsApp Forward", "WhatsApp will start charging 500 rupees monthly from midnight, forward to 10 groups!", 0.999),
    ]
    for name, claim, fake_prob in test_claims:
        print("\n" + "=" * 65)
        print(f"[{name}] {claim}")
        res = retrieve_and_rank_evidence(claim)
        verdict = compute_hybrid_verdict(fake_prob, res)
        print("Query:", res["query"])
        print("Summary:", res["summary"])
        print("HYBRID VERDICT:", verdict["final_label"])
        print("Reason:", verdict["reason"])
        for i, item in enumerate(res["evidence"][:3], start=1):
            print(
                f"  {i}. [{item['stance'].upper()} | {item['tier']} | rel={item['relevance']}] "
                f"{item['source']}: {item['title']}"
            )