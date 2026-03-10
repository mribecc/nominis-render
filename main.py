import os
from pathlib import Path
from typing import Optional, List, Dict, Any
from datetime import datetime

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse


# ---------------------------------------------------
# LOAD .env
# ---------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


# ---------------------------------------------------
# APP
# ---------------------------------------------------
app = FastAPI(
    title="NOMINIS",
    version="4.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------
# HELPERS
# ---------------------------------------------------
def normalize_name(value: str) -> str:
    return " ".join((value or "").strip().upper().split())


def levenshtein(a: str, b: str) -> int:
    a = a or ""
    b = b or ""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)

    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            ins = curr[j - 1] + 1
            dele = prev[j] + 1
            sub = prev[j - 1] + (0 if ca == cb else 1)
            curr.append(min(ins, dele, sub))
        prev = curr
    return prev[-1]


def similarity_score(query: str, candidate: str) -> int:
    q = normalize_name(query)
    c = normalize_name(candidate)

    if not q or not c:
        return 0

    if q == c:
        return 100

    if q in c or c in q:
        return 88

    dist = levenshtein(q, c)
    max_len = max(len(q), len(c))
    raw = int(round((1 - dist / max_len) * 100))
    return max(0, min(100, raw))


def risk_from_results(query: str, results: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not results:
        return {
            "score": 10,
            "level": "basso",
            "reason": "Nessun risultato EUIPO rilevante trovato."
        }

    top = max(results, key=lambda x: x.get("similarity_score", 0))
    top_score = top.get("similarity_score", 0)
    status = (top.get("status") or "").lower()

    active_statuses = {"registered", "filed", "under examination", "opposed"}

    if top_score >= 95 and status in active_statuses:
        return {
            "score": 90,
            "level": "alto",
            "reason": f"Esiste un marchio molto vicino o identico attivo: {top.get('name')}."
        }

    if top_score >= 80:
        return {
            "score": 65,
            "level": "medio",
            "reason": f"Esistono risultati simili che richiedono verifica: {top.get('name')}."
        }

    return {
        "score": 25,
        "level": "basso",
        "reason": "Sono presenti solo risultati debolmente simili o non rilevanti."
    }


def safe_date(ms: Any) -> Optional[str]:
    if not ms:
        return None
    try:
        return datetime.utcfromtimestamp(int(ms) / 1000).strftime("%Y-%m-%d")
    except Exception:
        return None


# ---------------------------------------------------
# ROUTES
# ---------------------------------------------------
@app.get("/")
def root():
    html_path = BASE_DIR / "brand-agent.html"
    if html_path.exists():
        return FileResponse(html_path)
    raise HTTPException(status_code=404, detail="brand-agent.html not found")


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "ok": True,
        "service": "NOMINIS",
        "mode": "esearch-plus + web-search",
        "has_frontend": (BASE_DIR / "brand-agent.html").exists(),
    }


@app.post("/euipo/search-clean")
async def euipo_search_clean(req: Dict[str, Any]) -> Dict[str, Any]:
    """
    Ricerca reale su eSearch Plus / copla.
    Non usa app EUIPO sandbox/production.
    """
    text = (req.get("text") or "").strip()
    if not text:
        raise HTTPException(status_code=422, detail="Field 'text' is required")

    async with httpx.AsyncClient(timeout=30) as client:
        response = await client.post(
            "https://euipo.europa.eu/copla/ctmsearch/json",
            data={
                "start": 0,
                "rows": 50,
                "searchMode": "basic",
                "criterion_1": "ApplicationNumber",
                "term_1": text,
                "operator_1": "OR",
                "condition_1": "CONTAINS",
                "criterion_2": "MarkVerbalElementText",
                "term_2": text,
                "operator_2": "OR",
                "condition_2": "CONTAINS",
                "criterion_3": "OppositionIdentifier",
                "term_3": text,
                "operator_3": "OR",
                "condition_3": "CONTAINS",
                "sortField": "ApplicationNumber",
                "sortOrder": "asc",
            },
            headers={
                "User-Agent": "Mozilla/5.0",
                "Referer": "https://euipo.europa.eu/eSearch/",
                "Origin": "https://euipo.europa.eu",
                "Accept": "application/json",
            },
        )

    if response.status_code != 200:
        raise HTTPException(
            status_code=502,
            detail=f"EUIPO eSearch Plus error: {response.text[:300]}"
        )

    data = response.json()
    items = data.get("items", [])

    q_norm = normalize_name(text)
    results = []

    for item in items:
        name = (item.get("name") or "").strip()
        if not name:
            continue

        score = similarity_score(text, name)

        # filtro minimo per tenere risultati sensati
        if q_norm not in normalize_name(name) and score < 45:
            continue

        results.append({
            "name": name,
            "applicationNumber": item.get("number") or item.get("numberToShow"),
            "markFeature": item.get("type"),
            "markKind": item.get("kind"),
            "markBasis": "EUIPO",
            "niceClasses": [c.strip() for c in (item.get("nice") or "").split(",") if c.strip()],
            "status": item.get("status"),
            "applicationDate": safe_date(item.get("publisheddate")),
            "registrationDate": safe_date(item.get("registrationdate")),
            "expiryDate": safe_date(item.get("expirydate")),
            "applicant": item.get("applicantname"),
            "applicantCountry": item.get("applicantCountry"),
            "similarity_score": score,
        })

    # de-duplica per application number
    dedup = {}
    for r in results:
        key = r.get("applicationNumber") or r.get("name")
        if key not in dedup or r["similarity_score"] > dedup[key]["similarity_score"]:
            dedup[key] = r

    final_results = sorted(
        dedup.values(),
        key=lambda x: x.get("similarity_score", 0),
        reverse=True
    )

    risk = risk_from_results(text, final_results)

    return {
        "query": text,
        "total": len(final_results),
        "results": final_results,
        "risk": risk,
    }


@app.post("/web-search")
async def web_search(req: Dict[str, Any]) -> Dict[str, Any]:
    """
    Ricerca web leggera senza API key.
    Usa DuckDuckGo Instant Answer API.
    """
    name = (req.get("name") or "").strip()
    sector = (req.get("sector") or "generale").strip()

    if not name:
        raise HTTPException(status_code=422, detail="Field 'name' is required")

    query = f'"{name}" {sector} brand company trademark'

    async with httpx.AsyncClient(timeout=20) as client:
        response = await client.get(
            "https://api.duckduckgo.com/",
            params={
                "q": query,
                "format": "json",
                "no_redirect": 1,
                "no_html": 1,
                "skip_disambig": 1,
            },
            headers={"User-Agent": "Mozilla/5.0"},
        )

    if response.status_code != 200:
        raise HTTPException(
            status_code=502,
            detail=f"Web search error: {response.text[:200]}"
        )

    data = response.json()

    findings = []

    abstract = data.get("AbstractText")
    if abstract:
        findings.append(abstract)

    related = data.get("RelatedTopics") or []
    for item in related:
        if isinstance(item, dict):
            txt = item.get("Text")
            if txt:
                findings.append(txt)
        if len(findings) >= 3:
            break

    if findings:
        verdict = "warn"
        summary = "Sono emersi alcuni risultati o usi online da verificare."
    else:
        verdict = "ok"
        summary = "Nessun uso commerciale evidente trovato nei risultati rapidi."

    return {
        "verdict": verdict,
        "summary": summary,
        "findings": findings[:3],
    }