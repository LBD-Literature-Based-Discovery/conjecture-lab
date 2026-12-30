"""Free literature novelty checks via Europe PMC with OpenAlex and PubMed fallbacks."""

from __future__ import annotations

import re
from typing import Any

import httpx


EUROPE_PMC_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
OPENALEX_URL = "https://api.openalex.org/works"
PUBMED_ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
PUBMED_ESUMMARY_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"

_STOPWORDS = {
    "some", "may", "use", "uses", "using", "the", "and", "for", "with", "from",
    "that", "this", "their", "into", "onto", "upon", "like", "unlike", "across",
    "diverse", "certain", "many", "most", "more", "less", "few", "several",
    "other", "others", "such", "same", "similar", "different", "both", "each",
    "every", "either", "neither", "own", "only", "solely", "nearly", "widely",
    "independently", "often", "still", "even", "also", "just", "rather",
    "instead", "about", "after", "before", "between", "within", "without",
    "through", "during", "under", "above", "below", "along", "around", "against",
    "toward", "towards", "while", "where", "when", "which", "whose", "whether",
    "than", "then", "not", "but", "yet", "nor", "via", "per", "very", "much",
    "been", "being", "were", "was", "are", "can", "could", "might", "would",
    "should", "have", "has", "had", "itself", "themselves", "new", "known",
    "unknown", "common", "rare", "large", "small", "long", "high", "low",
    "first", "second", "third", "multiple", "single", "double", "two", "three",
    "genes", "gene", "proteins", "protein", "bacteria", "bacterial", "microbes",
    "candidate", "novel", "largely", "overlooked", "belong", "animals",
    "vertebrates", "eukaryotes", "genomes", "genome", "dna", "rna", "rnas",
    "group", "read", "reads", "encode", "encodes", "encoding", "cut", "cuts",
    "family", "short", "sites", "soil", "build", "make", "makes", "making",
    "take", "takes", "give", "gives", "find", "found", "show", "shows", "shown",
    "help", "helps", "keep", "keeps", "form", "forms", "work", "works", "allow",
    "allows", "cause", "causes", "lead", "leads", "lack", "lacks", "lost",
    "lose", "loses", "losing", "spread", "supply", "persist", "copy", "copies",
    "modify", "modifies",
}


def extract_query_terms(title: str, keywords: list[str] | None = None) -> list[str]:
    terms: list[str] = []
    seen: set[str] = set()
    # 0. Prioritize explicit scientific taxon/entity keywords (e.g., Solirubrobacterales, GPR139, Eco29kI)
    for kw in keywords or []:
        clean = kw.strip().replace('"', "")
        low = clean.lower()
        if not clean or low in _STOPWORDS or low in seen or len(clean) < 3 or len(clean) > 35:
            continue
        is_taxon_or_code = (
            (" " not in clean and clean[0].isupper() and any(ch.islower() for ch in clean) and len(clean) >= 7)
            or any(ch.isdigit() for ch in clean)
            or (clean.isupper() and 3 <= len(clean) <= 8)
        )
        if is_taxon_or_code:
            seen.add(low)
            terms.append(clean)
            if len(terms) >= 2:
                break
    # 1. Specific technical tokens from title (e.g., Solirubrobacterales, GPR139, Eco29kI, GAA)
    title_tokens = re.findall(r"[A-Za-z][A-Za-z0-9_-]{2,}", title)
    # Rank rare/capitalized/alphanumeric tokens first, avoiding false boost on sentence-initial words
    scored = sorted(
        enumerate(title_tokens),
        key=lambda item: (
            -(1 if any(ch.isdigit() for ch in item[1]) else 0),
            -(
                1
                if (
                    item[0] > 0
                    and len(item[1]) >= 4
                    and item[1][0].isupper()
                    and not item[1].isupper()
                )
                else 0
            ),
            -len(item[1]),
        ),
    )
    for _, tok in scored:
        low = tok.lower()
        if low in _STOPWORDS or low in seen:
            continue
        seen.add(low)
        terms.append(tok)
        if len(terms) >= 4:
            break
    for kw in keywords or []:
        clean = kw.strip().replace('"', "")
        low = clean.lower()
        if not clean or low in _STOPWORDS or low in seen or len(clean) < 3 or len(clean) > 35:
            continue
        # Skip overly conversational phrases
        if low.startswith(("a ", "an ", "the ", "some ")):
            continue
        seen.add(low)
        terms.append(clean)
        if len(terms) >= 5:
            break
    return terms


def build_query(title: str, keywords: list[str] | None = None) -> str:
    terms = extract_query_terms(title, keywords)
    if not terms:
        return title[:80]
    formatted = [f'"{t}"' if " " in t else t for t in terms[:3]]
    return " AND ".join(formatted)


def search_europe_pmc(query: str, page_size: int = 10, timeout: float = 15.0) -> dict[str, Any]:
    params = {
        "query": query,
        "format": "json",
        "pageSize": str(page_size),
        "resultType": "lite",
        "sort": "RELEVANCE",
    }
    with httpx.Client(timeout=timeout, follow_redirects=True) as client:
        resp = client.get(EUROPE_PMC_URL, params=params)
        resp.raise_for_status()
        data = resp.json()
    hit_count = int(data.get("hitCount", 0))
    results = []
    for item in (data.get("resultList") or {}).get("result") or []:
        results.append(
            {
                "id": item.get("pmid") or item.get("id") or "",
                "source": item.get("source") or "EuropePMC",
                "title": (item.get("title") or "").strip(),
                "year": str(item.get("pubYear") or ""),
                "journal": item.get("journalTitle")
                or (item.get("bookOrReportDetails") or {}).get("publisher", ""),
                "doi": item.get("doi") or "",
                "cited_by": int(item.get("citedByCount") or 0),
            }
        )
    return {"engine": "europe_pmc", "query": query, "hit_count": hit_count, "results": results}


def search_openalex(query_text: str, page_size: int = 10, timeout: float = 15.0) -> dict[str, Any]:
    params = {"search": query_text, "per-page": str(min(25, page_size))}
    with httpx.Client(timeout=timeout, follow_redirects=True) as client:
        resp = client.get(OPENALEX_URL, params=params)
        resp.raise_for_status()
        data = resp.json()
    hit_count = int((data.get("meta") or {}).get("count", 0))
    results = []
    for item in data.get("results") or []:
        loc = item.get("primary_location") or {}
        src = loc.get("source") or {}
        doi = (item.get("doi") or "").replace("https://doi.org/", "")
        results.append(
            {
                "id": (item.get("id") or "").rsplit("/", 1)[-1],
                "source": "OpenAlex",
                "title": (item.get("display_name") or "").strip(),
                "year": str(item.get("publication_year") or ""),
                "journal": src.get("display_name") or "",
                "doi": doi,
                "cited_by": int(item.get("cited_by_count") or 0),
            }
        )
    return {"engine": "openalex", "query": query_text, "hit_count": hit_count, "results": results}


def search_pubmed(query: str, page_size: int = 10, timeout: float = 15.0) -> dict[str, Any]:
    with httpx.Client(timeout=timeout, follow_redirects=True) as client:
        r1 = client.get(
            PUBMED_ESEARCH_URL,
            params={"db": "pubmed", "term": query, "retmode": "json", "retmax": str(page_size)},
        )
        r1.raise_for_status()
        es = r1.json().get("esearchresult") or {}
        ids = es.get("idlist") or []
        hit_count = int(es.get("count", 0))
        results = []
        if ids:
            r2 = client.get(
                PUBMED_ESUMMARY_URL,
                params={"db": "pubmed", "id": ",".join(ids), "retmode": "json"},
            )
            r2.raise_for_status()
            summ = r2.json().get("result") or {}
            for pid in ids:
                it = summ.get(pid) or {}
                results.append(
                    {
                        "id": pid,
                        "source": "PubMed",
                        "title": (it.get("title") or "").strip(),
                        "year": str(it.get("pubdate") or "")[:4],
                        "journal": it.get("fulljournalname") or it.get("source") or "",
                        "doi": "",
                        "cited_by": 0,
                    }
                )
    return {"engine": "pubmed", "query": query, "hit_count": hit_count, "results": results}


def _search_with_fallback(
    bool_query: str,
    plain_query: str,
    page_size: int,
) -> dict[str, Any]:
    errors: list[str] = []
    for name, fn, q in (
        ("europe_pmc", search_europe_pmc, bool_query),
        ("openalex", search_openalex, plain_query),
        ("pubmed", search_pubmed, bool_query),
    ):
        try:
            res = fn(q, page_size=page_size)
            res["fallback_errors"] = errors
            return res
        except Exception as exc:
            errors.append(f"{name}: {exc}")
    raise RuntimeError("All literature endpoints failed: " + " | ".join(errors))


def check_literature_novelty(
    title: str,
    keywords: list[str] | None = None,
    max_hits: int = 12,
    offline: bool = False,
) -> dict[str, Any]:
    terms = extract_query_terms(title, keywords)
    strict_q = build_query(title, keywords)
    plain_q = " ".join(terms[:4]) if terms else title[:80]
    broad_q = " OR ".join(terms[:3]) if terms else strict_q
    if offline:
        return {
            "offline": True,
            "engine": "none",
            "strict_query": strict_q,
            "broad_query": broad_q,
            "strict_hits": 0,
            "broad_hits": 0,
            "papers": [],
            "note": "Offline mode: skipped live literature request.",
        }
    strict_res = _search_with_fallback(strict_q, plain_q, page_size=max_hits)
    papers = strict_res["results"]
    broad_hits = strict_res["hit_count"]
    if strict_res["hit_count"] == 0 and broad_q != strict_q:
        try:
            broad_res = _search_with_fallback(broad_q, " ".join(terms[:2]), page_size=min(6, max_hits))
            broad_hits = broad_res["hit_count"]
            papers = broad_res["results"]
        except Exception:
            pass
    return {
        "offline": False,
        "engine": strict_res.get("engine", "unknown"),
        "strict_query": strict_res.get("query", strict_q),
        "broad_query": broad_q,
        "strict_hits": strict_res["hit_count"],
        "broad_hits": broad_hits,
        "papers": papers,
        "fallback_errors": strict_res.get("fallback_errors") or [],
    }
