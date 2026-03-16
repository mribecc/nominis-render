
import io
import json
import os
import re
import socket
import asyncio
from datetime import datetime as _dt
from typing import Any, Dict, List, Optional, Union

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from openai import OpenAI
from pydantic import BaseModel
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY mancante. Inseriscila nel file .env")

client = OpenAI(api_key=OPENAI_API_KEY)

app = FastAPI(title="NOMINIS Pro")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------- models ----------------

class BrandGenerateRequest(BaseModel):
    description: str
    sector: Optional[str] = ""
    market: Optional[str] = ""
    styles: Optional[Union[List[str], str]] = []
    count: Optional[int] = 10
    niceClasses: Optional[List[str]] = []


class SearchRequest(BaseModel):
    text: str
    niceClasses: Optional[List[str]] = []


class NameRequest(BaseModel):
    name: str


class ReportRequest(BaseModel):
    selected_brand: Dict[str, Any]
    analysis: Dict[str, Any]


# ---------------- utilities ----------------

def normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (text or "").lower())


def strip_accents_basic(text: str) -> str:
    mapping = {
        "à":"a","á":"a","â":"a","ä":"a",
        "è":"e","é":"e","ê":"e","ë":"e",
        "ì":"i","í":"i","î":"i","ï":"i",
        "ò":"o","ó":"o","ô":"o","ö":"o",
        "ù":"u","ú":"u","û":"u","ü":"u",
    }
    for k, v in mapping.items():
        text = text.replace(k, v)
    return text


def phonetic_form(text: str) -> str:
    s = strip_accents_basic(normalize(text))
    rules = [
        ("sch", "sk"),
        ("sh", "s"),
        ("ch", "k"),
        ("ck", "k"),
        ("cq", "k"),
        ("q", "k"),
        ("c", "k"),
        ("ph", "f"),
        ("gh", "g"),
        ("gn", "n"),
        ("gli", "li"),
        ("y", "i"),
        ("w", "v"),
        ("x", "ks"),
        ("z", "s"),
    ]
    for a, b in rules:
        s = s.replace(a, b)
    # collapse doubles
    s = re.sub(r"(.)\1+", r"\1", s)
    # soften weak vowels except first char
    if len(s) > 1:
        s = s[0] + re.sub(r"[aeiou]", "", s[1:])
    return s


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        return levenshtein(b, a)
    if len(b) == 0:
        return len(a)
    previous_row = list(range(len(b) + 1))
    for i, c1 in enumerate(a):
        current_row = [i + 1]
        for j, c2 in enumerate(b):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row
    return previous_row[-1]


def ratio(a: str, b: str) -> int:
    if not a or not b:
        return 0
    dist = levenshtein(a, b)
    return max(0, int((1 - dist / max(len(a), len(b))) * 100))


def text_similarity(a: str, b: str) -> int:
    return ratio(normalize(a), normalize(b))


def phonetic_similarity(a: str, b: str) -> int:
    return ratio(phonetic_form(a), phonetic_form(b))


def visual_confusion_score(a: str, b: str) -> int:
    a1 = normalize(a).replace("i", "l").replace("0", "o")
    b1 = normalize(b).replace("i", "l").replace("0", "o")
    return ratio(a1, b1)


def overall_name_similarity(a: str, b: str) -> int:
    txt = text_similarity(a, b)
    pho = phonetic_similarity(a, b)
    vis = visual_confusion_score(a, b)
    return max(txt, int((txt * 0.45) + (pho * 0.4) + (vis * 0.15)))


def safe_filename(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", name.strip())
    return cleaned or "nominis_report"


def fmt_date(ms):
    if not ms:
        return None
    try:
        return _dt.utcfromtimestamp(int(ms) / 1000).strftime("%Y-%m-%d")
    except Exception:
        return None


# ---------------- static ----------------

@app.get("/")
def root():
    return FileResponse("index.html")


@app.get("/health")
def health():
    return {"ok": True, "openai": bool(OPENAI_API_KEY)}


# ---------------- generation ----------------

@app.post("/brands/generate")
async def generate_brands(req: BrandGenerateRequest):
    styles = req.styles or []
    if isinstance(styles, str):
        styles = [styles]

    prompt = f"""
Sei un naming strategist senior.
Genera {req.count} nomi di brand in italiano/inglese internazionale, forti e registrabili.

BRIEF:
{req.description}

SETTORE:
{req.sector}

MERCATO:
{req.market}

STILI:
{", ".join(styles) if styles else "libero"}

REGOLE:
- evita nomi descrittivi banali
- evita nomi troppo lunghi
- alterna soluzioni evocative, premium, tecniche, inventate
- ogni nome deve sembrare un brand, non un titolo di servizio

Rispondi SOLO con JSON valido, nessun testo aggiuntivo:
{{
  "brands":[
    {{
      "name":"NomeBrand",
      "tagline":"Slogan breve",
      "rationale":"2-3 frasi che spiegano la scelta del nome",
      "track":"evocative",
      "tone_of_voice":"es. raffinato e autentico",
      "territory":"es. Italia/Europa",
      "strengths":["punto di forza 1","punto di forza 2","punto di forza 3"],
      "weaknesses":["criticità 1","criticità 2"],
      "variants":["Variante1","Variante2","Variante3"],
      "nice_classes":["43","35"],
      "distinctiveness_score":78,
      "memorability_score":74
    }}
  ]
}}
""".strip()

    try:
        completion = client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0.95,
            messages=[
                {"role": "system", "content": "Rispondi solo con JSON valido."},
                {"role": "user", "content": prompt},
            ],
        )
        content = completion.choices[0].message.content or ""
        data = json.loads(content)
        if "brands" not in data:
            raise ValueError("JSON senza chiave brands")
        return data
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Errore generazione nomi: {e}")


# ---------------- EUIPO auth ----------------

EUIPO_API_KEY    = os.getenv("EUIPO_API_KEY", "")
EUIPO_API_SECRET = os.getenv("EUIPO_API_SECRET", "")
EUIPO_AUTH_URL   = os.getenv("EUIPO_AUTH_URL", "https://euipo.europa.eu/cas-server-webapp/oidc/accessToken")
EUIPO_SCOPE      = os.getenv("EUIPO_SCOPE", "uid")

_token_cache: Dict[str, Any] = {}

async def get_euipo_token(force_new: bool = False) -> str:
    import time, requests as _req
    now = time.time()
    if not force_new and _token_cache.get("access_token") and now < _token_cache.get("expires_at", 0) - 30:
        return _token_cache["access_token"]
    loop = asyncio.get_event_loop()
    def _do_auth():
        return _req.post(
            EUIPO_AUTH_URL,
            data={"grant_type": "client_credentials", "scope": EUIPO_SCOPE},
            auth=(EUIPO_API_KEY, EUIPO_API_SECRET),
            timeout=20,
        )
    r = await loop.run_in_executor(None, _do_auth)
    if r.text.strip().startswith("<!") or "Problem detected" in r.text:
        raise HTTPException(status_code=502, detail="EUIPO auth blocked by WAF")
    if r.status_code != 200:
        raise HTTPException(status_code=502, detail=f"EUIPO auth error: {r.text[:200]}")
    payload = r.json()
    token = payload.get("access_token")
    if not token:
        raise HTTPException(status_code=502, detail="EUIPO token missing")
    _token_cache["access_token"] = token
    _token_cache["expires_at"] = now + int(payload.get("expires_in", 3600))
    return token


# ---------------- phonetic similarity ----------------

def _normalize_str(s: str) -> str:
    mapping = {"à":"a","á":"a","è":"e","é":"e","ì":"i","í":"i","ò":"o","ó":"o","ù":"u","ú":"u"}
    for k, v in mapping.items():
        s = s.replace(k, v)
    return re.sub(r"[^a-z0-9]", "", s.lower())

def _soundex(s: str) -> str:
    s = _normalize_str(s)
    if not s:
        return ""
    codes = {"bfpv":"1","cgjkqsxz":"2","dt":"3","l":"4","mn":"5","r":"6"}
    result = s[0].upper()
    prev = ""
    for ch in s[1:]:
        code = ""
        for k, v in codes.items():
            if ch in k:
                code = v
                break
        if code and code != prev:
            result += code
        prev = code
        if len(result) == 4:
            break
    return result.ljust(4, "0")

def _levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        return _levenshtein(b, a)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for c1 in a:
        curr = [prev[0] + 1]
        for j, c2 in enumerate(b):
            curr.append(min(prev[j+1]+1, curr[j]+1, prev[j]+(c1!=c2)))
        prev = curr
    return prev[-1]

def _phonetic_score(a: str, b: str) -> int:
    na, nb = _normalize_str(a), _normalize_str(b)
    if not na or not nb:
        return 0
    lev = max(0, int((1 - _levenshtein(na, nb) / max(len(na), len(nb))) * 100))
    sdx = 20 if _soundex(na) == _soundex(nb) else 0
    pre = 15 if (na[:3] == nb[:3] and len(na) >= 3) else 0
    return min(100, lev + sdx + pre)


# ---------------- EUIPO search ----------------

async def euipo_search(text: str, nice_classes: Optional[List[str]] = None) -> Dict[str, Any]:
    """Search EUIPO via copla API with auth + phonetic similarity."""

    async def _do_search(force_refresh: bool = False) -> Dict[str, Any]:
        token = await get_euipo_token()
        headers = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/json, text/plain, */*",
            "Content-Type": "application/x-www-form-urlencoded",
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            "Origin": "https://euipo.europa.eu",
            "Referer": "https://euipo.europa.eu/",
        }
        base_url = "https://euipo.europa.eu/copla/ctmsearch/json"

        variants = [text]  # una sola ricerca per evitare rate limit

        seen: Dict[str, Any] = {}

        async def search_one(term: str):
            data = {
                "criterion_1": "ApplicationNumber", "term_1": term, "operator_1": "OR", "condition_1": "CONTAINS",
                "criterion_2": "MarkVerbalElementText", "term_2": term, "operator_2": "OR", "condition_2": "CONTAINS",
                "criterion_3": "OppositionIdentifier", "term_3": term, "operator_3": "OR", "condition_3": "CONTAINS",
                "sortField": "ApplicationNumber", "sortOrder": "asc",
            }
            try:
                import requests as _req
                loop = asyncio.get_event_loop()
                def _do_request():
                    s = _req.Session()
                    s.headers.update(headers)
                    return s.post(base_url, data=data, timeout=30)
                r = await loop.run_in_executor(None, _do_request)
                if not r.text.strip():
                    return
                raw = r.json()
                items = raw if isinstance(raw, list) else raw.get("items", raw.get("trademarkBag", []))
                for item in items[:15]:
                    name = (item.get("name") or item.get("markFeature") or item.get("MarkVerbalElementText") or "").strip()
                    if not name:
                        continue
                    app_num = item.get("numberToShow") or item.get("ApplicationNumber") or item.get("applicationNumber") or ""
                    key = app_num or name.lower()
                    if key in seen:
                        continue
                    score = _phonetic_score(text, name)
                    status = (item.get("statusCode") or item.get("MarkCurrentStatusCode") or item.get("status") or "").strip()
                    nice_raw = item.get("nice") or item.get("NiceClassification") or item.get("niceClasses") or ""
                    nice = [c.strip() for c in str(nice_raw).split(",") if c.strip()]
                    seen[key] = {
                        "name": name,
                        "applicationNumber": app_num,
                        "status": status,
                        "niceClasses": nice,
                        "applicant": item.get("applicantName") or item.get("ApplicantName") or item.get("applicant") or "",
                        "applicationDate": item.get("publisheddate") or item.get("ApplicationDate") or "",
                        "similarity_score": score,
                        "phonetic_similarity": score,
                        "similarity": score,
                    }
            except Exception as e:
                import traceback
                print(f"[EUIPO] ERRORE term={term!r}: {e}")
                traceback.print_exc()

        for v in variants:
            await search_one(v)
            await asyncio.sleep(0.3)

        unique = sorted(seen.values(), key=lambda x: -x["similarity_score"])
        if nice_classes:
            req_classes = set(str(c) for c in nice_classes)
            unique = [r for r in unique if req_classes & set(r.get("niceClasses") or [])]

        direct   = [r for r in unique if r["similarity_score"] >= 85]
        phonetic = [r for r in unique if r["similarity_score"] < 85]
        return {
            "query": text,
            "total": len(unique),
            "results": unique,
            "direct_count": len(direct),
            "phonetic_count": len(phonetic),
        }

    try:
        return await _do_search(force_refresh=False)
    except HTTPException as e:
        if "auth" in str(e.detail).lower() or e.status_code in (401, 502):
            print(f"[EUIPO] Auth error, rinnovo token e riprovo...")
            await asyncio.sleep(1)
            return await _do_search(force_refresh=True)
        raise
        data = {
            "criterion_1": "ApplicationNumber", "term_1": term, "operator_1": "OR", "condition_1": "CONTAINS",
            "criterion_2": "MarkVerbalElementText", "term_2": term, "operator_2": "OR", "condition_2": "CONTAINS",
            "criterion_3": "OppositionIdentifier", "term_3": term, "operator_3": "OR", "condition_3": "CONTAINS",
            "sortField": "ApplicationNumber", "sortOrder": "asc",
        }
        try:
            import requests as _req
            loop = asyncio.get_event_loop()
            def _do_request():
                s = _req.Session()
                s.headers.update(headers)
                return s.post(base_url, data=data, timeout=30)
            r = await loop.run_in_executor(None, _do_request)
            # Se risposta è HTML (WAF block), rinnova token e riprova
            if not r.text.strip() or r.text.strip().startswith("<!") or "Problem detected" in r.text:
                _token_cache.clear()
                new_tok = await get_euipo_token()
                headers["Authorization"] = f"Bearer {new_tok}"
                def _retry():
                    s2 = _req.Session()
                    s2.headers.update(headers)
                    return s2.post(base_url, data=data, timeout=30)
                r = await loop.run_in_executor(None, _retry)
            if not r.text.strip() or r.text.strip().startswith("<!"):
                return
            raw = r.json()
            items = raw if isinstance(raw, list) else raw.get("items", raw.get("trademarkBag", []))
            for item in items[:15]:
                name = (item.get("markFeature") or item.get("MarkVerbalElementText") or item.get("name") or "").strip()
                if not name:
                    continue
                app_num = item.get("numberToShow") or item.get("ApplicationNumber") or item.get("applicationNumber") or ""
                key = app_num or name.lower()
                if key in seen:
                    continue
                score = _phonetic_score(text, name)
                status = (item.get("statusCode") or item.get("MarkCurrentStatusCode") or item.get("status") or "").strip()
                nice_raw = item.get("nice") or item.get("NiceClassification") or item.get("niceClasses") or ""
                nice = [c.strip() for c in str(nice_raw).split(",") if c.strip()]
                seen[key] = {
                    "name": name,
                    "applicationNumber": app_num,
                    "status": status,
                    "niceClasses": nice,
                    "applicant": item.get("applicantName") or item.get("ApplicantName") or item.get("applicant") or "",
                    "applicationDate": item.get("publisheddate") or item.get("ApplicationDate") or "",
                    "similarity_score": score,
                    "phonetic_similarity": score,
                    "similarity": score,
                }
        except Exception as e:
            import traceback
            print(f"[EUIPO] ERRORE term={term!r}: {e}")
            traceback.print_exc()



@app.post("/euipo/search")
@app.post("/euipo/search-clean")
async def euipo_search_endpoint(req: SearchRequest):
    return await euipo_search(req.text, req.niceClasses or [])

# ---------------- domains ----------------

@app.post("/domain-check")
async def domain_check(req: NameRequest):
    import re as _re
    # Normalizza preservando le lettere accentate → converti prima, poi rimuovi speciali
    raw = req.name.lower()
    accent_map = {"à":"a","á":"a","â":"a","ä":"a","è":"e","é":"e","ê":"e","ë":"e",
                  "ì":"i","í":"i","î":"i","ï":"i","ò":"o","ó":"o","ô":"o","ö":"o",
                  "ù":"u","ú":"u","û":"u","ü":"u","ñ":"n","ç":"c"}
    for k, v in accent_map.items():
        raw = raw.replace(k, v)
    # spazi → trattini, rimuovi tutto il resto tranne lettere/numeri/trattini
    raw = raw.replace(" ", "-").replace("'", "")
    name = _re.sub(r"[^a-z0-9-]", "", raw).strip("-")
    tlds = [".com", ".it", ".eu", ".io"]
    out = []
    for tld in tlds:
        domain = name + tld
        try:
            socket.gethostbyname(domain)
            available = False
        except Exception:
            available = True
        out.append({"domain": domain, "available": available})
    return {"domains": out}


# ---------------- social ----------------

@app.post("/social-check")
async def social_check(req: NameRequest):
    handle = normalize(req.name)
    platforms = {
        "instagram": f"https://www.instagram.com/{handle}/",
        "tiktok": f"https://www.tiktok.com/@{handle}",
        "x": f"https://x.com/{handle}",
        "youtube": f"https://www.youtube.com/@{handle}",
        "facebook": f"https://www.facebook.com/{handle}",
        "linkedin": f"https://www.linkedin.com/company/{handle}",
    }
    out = {}
    async with httpx.AsyncClient(timeout=10, follow_redirects=True) as client_http:
        for platform, url in platforms.items():
            try:
                r = await client_http.get(url, headers={"User-Agent": "Mozilla/5.0"})
                if r.status_code == 404:
                    out[platform] = {"status": "available", "url": url}
                elif r.status_code == 200:
                    out[platform] = {"status": "taken", "url": url}
                else:
                    out[platform] = {"status": "uncertain", "url": url}
            except Exception:
                out[platform] = {"status": "uncertain", "url": url}
    return {"social": out}


# ---------------- scoring ----------------

def compute_risk(brand: Dict[str, Any], euipo: Dict[str, Any], domains: Dict[str, Any], social: Dict[str, Any], nice_classes: List[str]) -> Dict[str, Any]:
    ACTIVE_STATUSES = {
        "registered", "filed", "under examination", "opposed",
        "renewed", "ir accepted", "application published", "ir designated"
    }

    results = euipo.get("results", [])
    current_name = normalize(brand.get("name", ""))
    current_classes = set(nice_classes or [])

    exact_match = False
    max_similarity = 0
    max_phonetic = 0
    same_class_conflict = False

    for r in results[:20]:
        mark_name = normalize(r.get("name", ""))
        # usa similarity_score (campo reale) con fallback su similarity (legacy)
        sim = int(r.get("similarity_score") or r.get("similarity") or 0)
        pho = int(r.get("phonetic_similarity") or sim)
        mark_classes = set(r.get("niceClasses") or [])
        status = (r.get("status") or "").lower()
        is_active = status in ACTIVE_STATUSES

        if current_name == mark_name and is_active:
            exact_match = True

        if sim > max_similarity:
            max_similarity = sim

        if pho > max_phonetic:
            max_phonetic = pho

        if is_active:
            # conflitto di classe solo se classi specificate, altrimenti conta sempre
            class_overlap = (current_classes & mark_classes) if (current_classes and mark_classes) else True
            if class_overlap and (sim >= 85 or pho >= 85 or current_name == mark_name):
                same_class_conflict = True

    domain_available = len([d for d in domains.get("domains", []) if d.get("available")])
    social_available = len([v for v in social.get("social", {}).values() if v.get("status") == "available"])

    distinctiveness = int(brand.get("distinctiveness_score", 70))
    memorability = int(brand.get("memorability_score", 70))
    brandability = int((distinctiveness * 0.55) + (memorability * 0.45))

    # ── BLOCCHI DURI ──────────────────────────────────────
    if exact_match:
        return {
            "trademark_risk": 100,
            "brandability_score": brandability,
            "final_score": 5,
            "verdict": "Sfavorevole",
            "level": "alto",
            "reason": "Match esatto trovato in EUIPO su marchio attivo. Nome da scartare."
        }

    if max_similarity >= 95:
        return {
            "trademark_risk": 95,
            "brandability_score": brandability,
            "final_score": 10,
            "verdict": "Sfavorevole",
            "level": "alto",
            "reason": f"Similarità testuale estremamente alta ({max_similarity}%). Nome da scartare."
        }

    if max_phonetic >= 95 and same_class_conflict:
        return {
            "trademark_risk": 92,
            "brandability_score": brandability,
            "final_score": 12,
            "verdict": "Sfavorevole",
            "level": "alto",
            "reason": f"Conflitto fonetico molto alto ({max_phonetic}%) su marchio attivo. Nome da scartare."
        }

    # ── CALCOLO PONDERATO ─────────────────────────────────
    trademark_risk = 0
    trademark_risk += int(max_similarity * 0.45)
    trademark_risk += int(max_phonetic * 0.30)
    trademark_risk += 25 if same_class_conflict else 0

    availability_bonus = min(12, domain_available * 2 + social_available)
    final_score = max(1, min(100, brandability - int(trademark_risk * 0.55) + availability_bonus))

    if trademark_risk >= 70:
        verdict = "Sfavorevole"
        level = "alto"
    elif trademark_risk >= 40:
        verdict = "Cauto"
        level = "medio"
    else:
        verdict = "Favorevole"
        level = "basso"

    return {
        "trademark_risk": trademark_risk,
        "brandability_score": brandability,
        "final_score": final_score,
        "verdict": verdict,
        "level": level,
        "reason": f"Text similarity max: {max_similarity} · Phonetic max: {max_phonetic} · Same class conflict: {'sì' if same_class_conflict else 'no'} · Domini liberi: {domain_available}/4 · Social liberi: {social_available}/6"
    }

# ---------------- report ----------------

@app.post("/brands/report")
async def brand_report(req: ReportRequest):
    brand = req.selected_brand or {}
    analysis = req.analysis or {}
    euipo = analysis.get("euipo", {})
    domains = analysis.get("domains", {})
    social = analysis.get("social", {})
    risk = analysis.get("risk", {})

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=18*mm, leftMargin=18*mm, topMargin=18*mm, bottomMargin=18*mm)
    styles = getSampleStyleSheet()

    title = ParagraphStyle("title", parent=styles["Title"], fontSize=22, leading=26)
    h2 = ParagraphStyle("h2", parent=styles["Heading2"], fontSize=12, leading=15)
    body = ParagraphStyle("body", parent=styles["BodyText"], fontSize=10, leading=14)

    story = [
        Paragraph("NOMINIS — Naming Report", title),
        Spacer(1, 8),
        Paragraph(f"<b>Nome:</b> {brand.get('name','')}", body),
        Paragraph(f"<b>Tagline:</b> {brand.get('tagline','')}", body),
        Paragraph(f"<b>Track:</b> {brand.get('track','')}", body),
        Paragraph(f"<b>Rationale:</b> {brand.get('rationale','')}", body),
        Spacer(1, 10),
        Paragraph("Valutazione", h2),
        Paragraph(f"<b>Final score:</b> {risk.get('final_score','-')}/100", body),
        Paragraph(f"<b>Trademark risk:</b> {risk.get('trademark_risk','-')}/100", body),
        Paragraph(f"<b>Brandability:</b> {risk.get('brandability_score','-')}/100", body),
        Paragraph(f"<b>Verdetto:</b> {risk.get('verdict','-')}", body),
        Paragraph(f"<b>Note:</b> {risk.get('reason','-')}", body),
        Spacer(1, 10),
        Paragraph("EUIPO top matches", h2),
    ]

    eu_rows = [["Nome", "Sim.", "Fonetica", "Classi"]]
    for r in (euipo.get("results") or [])[:8]:
        eu_rows.append([r.get("name",""), str(r.get("similarity","")), str(r.get("phonetic_similarity","")), r.get("classes","")])

    t1 = Table(eu_rows, repeatRows=1, colWidths=[65*mm, 20*mm, 25*mm, 55*mm])
    t1.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#dbe4f0")),
        ("GRID", (0,0), (-1,-1), 0.3, colors.grey),
        ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
        ("FONTSIZE", (0,0), (-1,-1), 8),
    ]))
    story += [t1, Spacer(1, 10), Paragraph("Domini", h2)]

    d_rows = [["Dominio", "Stato"]]
    for d in domains.get("domains", []):
        d_rows.append([d.get("domain",""), "Disponibile" if d.get("available") else "Occupato"])
    t2 = Table(d_rows, repeatRows=1, colWidths=[100*mm, 40*mm])
    t2.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#dbe4f0")),
        ("GRID", (0,0), (-1,-1), 0.3, colors.grey),
        ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
        ("FONTSIZE", (0,0), (-1,-1), 8),
    ]))
    story += [t2, Spacer(1, 10), Paragraph("Social handle", h2)]

    s_rows = [["Piattaforma", "Stato"]]
    for key, val in social.get("social", {}).items():
        s_rows.append([key, val.get("status","uncertain")])
    t3 = Table(s_rows, repeatRows=1, colWidths=[80*mm, 60*mm])
    t3.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#dbe4f0")),
        ("GRID", (0,0), (-1,-1), 0.3, colors.grey),
        ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
        ("FONTSIZE", (0,0), (-1,-1), 8),
    ]))
    story.append(t3)

    doc.build(story)
    buffer.seek(0)
    filename = safe_filename(brand.get("name", "report")) + ".pdf"
    return StreamingResponse(buffer, media_type="application/pdf", headers={"Content-Disposition": f'attachment; filename="{filename}"'})


# ---------------- generate + analyze (combined) ----------------

@app.post("/brands/generate-analyze")
async def generate_analyze(req: BrandGenerateRequest):
    """Generate brand names and analyze each one (EUIPO + domains + social + risk)."""
    # 1. Generate names
    gen_result = await generate_brands(req)
    brands = gen_result.get("brands", [])

    nice = [str(c) for c in (req.niceClasses or [])]

    # Ottieni token EUIPO una sola volta per tutto il batch
    try:
        await get_euipo_token()
        await asyncio.sleep(1)  # pausa dopo auth prima di iniziare le ricerche
    except Exception as e:
        pass  # token non disponibile, le singole ricerche gestiranno l'errore
    async def analyze_brand(b: dict) -> dict:
        name = b.get("name", "")
        sector = req.sector or "generale"
        euipo_res = {"results": [], "total": 0}
        domains_res = {"domains": []}
        social_res = {"social": {}}
        web_res = None
        try:
            euipo_res = await euipo_search(name, nice)
            await asyncio.sleep(0.3)
            domains_res = await domain_check(NameRequest(name=name))
            social_res = await social_check(NameRequest(name=name))
        except Exception as e:
            print(f"[analyze] errore EUIPO/domains/social per {name}: {e}")

        # Web search
        try:
            from openai import OpenAI as _OAI
            _client = _OAI(api_key=os.getenv("OPENAI_API_KEY"))
            ws_prompt = (
                f'Cerca il nome brand "{name}" nel settore {sector}. '
                f'Esiste già come azienda, brand o marchio commerciale? '
                f'Rispondi SOLO con JSON: {{"verdict":"ok"|"warn"|"risk"|"info","summary":"max 20 parole","findings":["max 3 voci"]}}'
            )
            ws_completion = _client.chat.completions.create(
                model="gpt-4o-mini", max_tokens=300,
                messages=[{"role":"user","content":ws_prompt}]
            )
            import json as _json, re as _re
            ws_raw = ws_completion.choices[0].message.content or ""
            ws_clean = ws_raw.replace("```json","").replace("```","").strip()
            try: web_res = _json.loads(ws_clean)
            except:
                m = _re.search(r'\{[\s\S]*\}', ws_clean)
                web_res = _json.loads(m.group()) if m else None
        except Exception as e:
            print(f"[analyze] web search error per {name}: {e}")

        risk = compute_risk(b, euipo_res, domains_res, social_res, nice)
        return {**b, "euipo": euipo_res, "domains": domains_res, "social": social_res, "risk": risk, "webSearch": web_res}

    analyzed = []
    for b in brands:
        result = await analyze_brand(b)
        analyzed.append(result)
        await asyncio.sleep(2)  # pausa tra brand per evitare rate limit EUIPO
    return {"brands": analyzed}
