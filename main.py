import os
import re
import time
import unicodedata
from pathlib import Path
from typing import Optional, List, Dict, Any

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field


# ---------------------------------------------------
# PHONETIC SIMILARITY
# ---------------------------------------------------
def _normalize(s: str) -> str:
    s = unicodedata.normalize("NFD", s.lower())
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-z]", "", s)

def _soundex(s: str) -> str:
    s = _normalize(s)
    if not s: return ""
    table = str.maketrans("bfpvcgjkqsxzdtlmnr", "111122222222334556")
    coded = s[0].upper() + s[1:].translate(table)
    result = coded[0]
    for c in coded[1:]:
        if c != result[-1]: result += c
    result = result.replace("0", "")
    return (result + "000")[:4]

def _levenshtein(a: str, b: str) -> int:
    a, b = _normalize(a), _normalize(b)
    if len(a) < len(b): a, b = b, a
    if not b: return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a):
        curr = [i + 1]
        for j, cb in enumerate(b):
            curr.append(min(prev[j+1]+1, curr[j]+1, prev[j]+(ca!=cb)))
        prev = curr
    return prev[-1]

def _phonetic_score(query: str, candidate: str) -> int:
    q, c = _normalize(query), _normalize(candidate)
    if not q or not c: return 0
    if q == c: return 100
    max_len = max(len(q), len(c))
    lev = _levenshtein(q, c)
    lev_score = max(0, 100 - int(lev / max_len * 100))
    sx_match = _soundex(q) == _soundex(c)
    prefix = sum(1 for a, b in zip(q[:4], c[:4]) if a == b)
    prefix_score = int(prefix / 4 * 40) if min(len(q), len(c)) >= 3 else 0
    score = lev_score
    if sx_match: score = max(score, 75)
    score = min(100, score + prefix_score // 4)
    return score

def _phonetic_variants(text: str) -> list:
    n = _normalize(text)
    variants = {n, text.upper(), n.upper()}
    if len(n) >= 5: variants.add(n[:5])
    if len(n) >= 4: variants.add(n[:4])
    return list(variants - {text, _normalize(text)})



# ---------------------------------------------------
# LOAD .env
# ---------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

EUIPO_ENV = (os.getenv("EUIPO_ENV") or "sandbox").strip()
EUIPO_API_BASE = (
    os.getenv("EUIPO_API_BASE") or "https://api-sandbox.euipo.europa.eu"
).strip()
EUIPO_AUTH_URL = (
    os.getenv("EUIPO_AUTH_URL")
    or "https://auth-sandbox.euipo.europa.eu/oidc/accessToken"
).strip()
EUIPO_SCOPE = (
    os.getenv("EUIPO_SCOPE") or "trademark-search.trademarks.read"
).strip()

EUIPO_API_KEY    = (os.getenv("EUIPO_API_KEY") or "").strip()
EUIPO_API_SECRET = (os.getenv("EUIPO_API_SECRET") or "").strip()
ANTHROPIC_API_KEY = (os.getenv("ANTHROPIC_API_KEY") or "").strip()

# AI model: "sonnet" (default, più preciso) o "haiku" (più veloce, ~25x meno costoso)
_model_pref = (os.getenv("AI_MODEL") or "sonnet").strip().lower()
ANTHROPIC_MODEL = "claude-haiku-4-5-20251001" if _model_pref == "haiku" else "claude-sonnet-4-20250514"

# Runtime mutable model state
_ai_state = {
    "pref": _model_pref,
    "model": ANTHROPIC_MODEL,
}


# ---------------------------------------------------
# APP
# ---------------------------------------------------
app = FastAPI(title="EUIPO Proxy - BrandForge", version="3.1.0")

# ── Anthropic API helper with automatic retry on rate limit ──
async def anthropic_post(body: dict, max_retries: int = 3) -> dict:
    """Call Anthropic API with automatic retry on rate limit (429)."""
    import asyncio as _asyncio
    headers = {
        "x-api-key": ANTHROPIC_API_KEY,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    last_error = ""
    for attempt in range(max_retries):
        try:
            async with httpx.AsyncClient(timeout=60) as client:
                r = await client.post("https://api.anthropic.com/v1/messages", headers=headers, json=body)
        except httpx.RequestError as exc:
            raise HTTPException(status_code=502, detail=f"Anthropic connection error: {str(exc)}")

        if r.status_code == 200:
            return r.json()
        elif r.status_code == 429 or "rate_limit" in r.text:
            wait = 15 * (attempt + 1)  # 15s → 30s → 45s
            print(f"Rate limit, attendo {wait}s (tentativo {attempt+1}/{max_retries})")
            if attempt < max_retries - 1:
                await _asyncio.sleep(wait)
            last_error = r.text
        else:
            raise HTTPException(status_code=502, detail=f"Anthropic API error: {r.text[:300]}")

    raise HTTPException(status_code=429, detail=f"Rate limit persistente dopo {max_retries} tentativi. Riprova tra qualche minuto.")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_token_cache: Dict[str, Any] = {
    "access_token": None,
    "expires_at": 0,
}


# ---------------------------------------------------
# MODELS
# ---------------------------------------------------
class EuipoSearchRequest(BaseModel):
    text: str = Field(..., description="Trademark search text")
    page: int = Field(default=0, ge=0)
    size: int = Field(default=10, ge=1, le=100)
    niceClasses: Optional[List[int]] = Field(default=None, description="Filter by NICE classes")

class BrandGenerateRequest(BaseModel):
    description: str = Field(..., description="Business description")
    sector: str = Field(default="", description="Business sector")
    market: str = Field(default="Europa", description="Target market")
    styles: str = Field(default="moderno", description="Name style")
    count: int = Field(default=5, ge=1, le=10, description="Number of names to generate")

class EuipoRawRequest(BaseModel):
    text: str = Field(..., description="Trademark search text")
    page: int = Field(default=0, ge=0)
    size: int = Field(default=10, ge=1, le=100)
    limit: Optional[int] = Field(default=None, ge=1, le=100)

class WebSearchRequest(BaseModel):
    name: str
    sector: str = "generale"


# ---------------------------------------------------
# AUTH (disabled for local testing)
# ---------------------------------------------------
async def require_auth():
    pass


# ---------------------------------------------------
# HELPERS
# ---------------------------------------------------
def _require_env() -> None:
    if not EUIPO_API_KEY or not EUIPO_API_SECRET:
        raise HTTPException(
            status_code=500,
            detail="Missing EUIPO_API_KEY / EUIPO_API_SECRET in .env"
        )


async def _get_access_token() -> str:
    _require_env()

    now = int(time.time())
    cached_token = _token_cache.get("access_token")
    expires_at = int(_token_cache.get("expires_at", 0) or 0)

    if cached_token and now < (expires_at - 60):
        return cached_token

    data = {
        "grant_type": "client_credentials",
        "client_id": EUIPO_API_KEY,
        "client_secret": EUIPO_API_SECRET,
        "scope": EUIPO_SCOPE,
    }
    headers = {
        "Content-Type": "application/x-www-form-urlencoded",
        "Accept": "application/json",
        "User-Agent": "BrandForge-EUIPO-Client/1.0",
    }

    try:
        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.post(EUIPO_AUTH_URL, data=data, headers=headers)
    except httpx.RequestError as exc:
        raise HTTPException(status_code=502, detail=f"EUIPO auth error: {str(exc)}")

    if response.status_code != 200:
        raise HTTPException(status_code=502, detail=f"EUIPO token error: {response.text}")

    payload = response.json()
    access_token = payload.get("access_token")
    expires_in = int(payload.get("expires_in", 3600))

    if not access_token:
        raise HTTPException(status_code=502, detail=f"EUIPO token missing: {payload}")

    _token_cache["access_token"] = access_token
    _token_cache["expires_at"] = now + expires_in
    return access_token


# ---------------------------------------------------
# ROUTES
# ---------------------------------------------------
@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "ok": True,
        "environment": EUIPO_ENV,
        "api_base": EUIPO_API_BASE,
        "auth_url": EUIPO_AUTH_URL,
        "has_api_key": bool(EUIPO_API_KEY),
        "has_api_secret": bool(EUIPO_API_SECRET),
        "token_cached": bool(_token_cache.get("access_token")),
        "ai_model": _ai_state["model"],
        "ai_model_short": _ai_state["pref"],
    }

@app.post("/ai-model")
def set_ai_model(payload: dict) -> Dict[str, Any]:
    """Switch AI model at runtime without restart."""
    pref = (payload.get("model") or "sonnet").strip().lower()
    if pref not in ("sonnet", "haiku"):
        raise HTTPException(status_code=400, detail="model must be 'sonnet' or 'haiku'")
    _ai_state["pref"] = pref
    _ai_state["model"] = "claude-haiku-4-5-20251001" if pref == "haiku" else "claude-sonnet-4-20250514"
    print(f"AI model switched to: {_ai_state['model']}")
    return {"ok": True, "ai_model": _ai_state["model"], "ai_model_short": pref}


@app.post("/euipo/search-clean")
async def euipo_search_clean(req: EuipoSearchRequest) -> Dict[str, Any]:
    """
    Searches EUIPO copla API with phonetic variants (Soundex + Levenshtein).
    Returns direct matches + phonetically similar results with similarity_score.
    """
    from datetime import datetime as _dt

    text = req.text.strip()
    THRESHOLD = 50  # minimum similarity score to include

    _headers = {
        "Content-Type": "application/x-www-form-urlencoded",
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
        "Referer": "https://euipo.europa.eu/eSearch/",
        "Origin": "https://euipo.europa.eu",
        "Accept": "application/json",
    }

    def fmt_date(ms):
        if not ms:
            return None
        try:
            return _dt.utcfromtimestamp(int(ms)/1000).strftime("%Y-%m-%d")
        except Exception:
            return None

    def _parse_item(item: dict, sim_score: int) -> dict:
        return {
            "name": item.get("name", ""),
            "applicationNumber": item.get("number") or item.get("numberToShow"),
            "markFeature": item.get("type"),
            "niceClasses": [c.strip() for c in item.get("nice", "").split(",") if c.strip()],
            "status": item.get("status"),
            "applicationDate": fmt_date(item.get("publisheddate")),
            "registrationDate": fmt_date(item.get("registrationdate")),
            "expiryDate": fmt_date(item.get("expirydate")),
            "applicant": item.get("applicantname"),
            "applicantCountry": item.get("applicantCountry"),
            "similarity_score": sim_score,
        }

    async def _copla_search(client: httpx.AsyncClient, term: str) -> list:
        try:
            r = await client.post(
                "https://euipo.europa.eu/copla/ctmsearch/json",
                data={
                    "start": 0, "rows": 50,
                    "searchMode": "basic",
                    "criterion_1": "ApplicationNumber",
                    "term_1": term,
                    "operator_1": "OR",
                    "condition_1": "CONTAINS",
                    "criterion_2": "MarkVerbalElementText",
                    "term_2": term,
                    "operator_2": "OR",
                    "condition_2": "CONTAINS",
                    "criterion_3": "OppositionIdentifier",
                    "term_3": term,
                    "operator_3": "OR",
                    "condition_3": "CONTAINS",
                    "sortField": "ApplicationNumber",
                    "sortOrder": "asc",
                },
                headers=_headers,
            )
            if not r.text.strip():
                return []
            return r.json().get("items", [])
        except Exception:
            return []

    # Build search terms: original + phonetic variants
    variants = _phonetic_variants(text)
    all_terms = [text] + variants[:3]  # max 4 searches total

    async with httpx.AsyncClient(timeout=30) as client:
        import asyncio
        results_lists = await asyncio.gather(*[_copla_search(client, t) for t in all_terms])

    # Merge and score all items
    seen: Dict[str, dict] = {}
    for items in results_lists:
        for item in items:
            name = item.get("name", "")
            if not name:
                continue
            app_num = item.get("number") or item.get("numberToShow") or name
            score = _phonetic_score(text, name)
            if score < THRESHOLD:
                continue
            if app_num not in seen or score > seen[app_num]["similarity_score"]:
                seen[app_num] = _parse_item(item, score)

    # Sort: exact/high score first
    unique = sorted(seen.values(), key=lambda x: -x["similarity_score"])

    # Filter by NICE classes if requested
    if req.niceClasses:
        req_classes = {str(c) for c in req.niceClasses}
        unique = [r for r in unique if req_classes & set(r.get("niceClasses") or [])]

    # Split direct matches (score >= 85) from phonetic (score < 85)
    direct = [r for r in unique if r["similarity_score"] >= 85]
    phonetic = [r for r in unique if r["similarity_score"] < 85]

    return {
        "query": req.text,
        "total": len(unique),
        "results": unique,
        "direct_count": len(direct),
        "phonetic_count": len(phonetic),
        "nice_filter": req.niceClasses or [],
    }


@app.post("/brands/generate")
async def brands_generate(req: BrandGenerateRequest) -> Dict[str, Any]:
    """Generate brand names using Claude AI via Anthropic API"""
    if not ANTHROPIC_API_KEY:
        raise HTTPException(status_code=500, detail="Missing ANTHROPIC_API_KEY in .env")

    prompt = (
        f"Sei un esperto di branding. Genera {req.count} nomi per un brand con queste caratteristiche:\n"
        f"BUSINESS: {req.description}\n"
        f"SETTORE: {req.sector or 'n/d'}  MERCATO: {req.market}  STILE: {req.styles or 'moderno'}\n\n"
        "Rispondi SOLO con un JSON array valido, nessun testo aggiuntivo, nessun backtick.\n"
        '[{"name":"NomeBrand","tagline":"Slogan breve","track":"creative","type":"Tipo",'
        '"rationale":"2-3 frasi","tone_of_voice":"es. autorevole e caldo",'
        '"territory":"es. Italia/Europa",'
        '"branding_risk":"basso","branding_risk_note":"motivo breve",'
        '"registration_risk":"basso","registration_risk_note":"motivo breve",'
        '"strengths":["f1","f2"],"weaknesses":["w1"],'
        '"variants":["Variante1","Variante2"],'
        '"nice_classes":["35","41"]}]\n\n'
        'track deve essere "creative" per nomi audaci/evocativi, "safe" per nomi chiari/prudenti. '
        "Privilegia nomi distintivi e creativi con alta probabilita di registrabilita."
    )

    headers = {
        "x-api-key": ANTHROPIC_API_KEY,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    body = {
        "model": _ai_state["model"],
        "max_tokens": 3000,
        "messages": [{"role": "user", "content": prompt}],
    }

    import asyncio as _asyncio
    import re as _re, json as _json
    try:
        data = await anthropic_post(body)
    except HTTPException:
        raise

    raw = "".join(b.get("text", "") for b in data.get("content", []))
    raw_clean = raw.replace("```json", "").replace("```", "").strip()
    try:
        brands = _json.loads(raw_clean)
    except Exception:
        m = _re.search(r"\[[\s\S]*\]", raw_clean)
        if m:
            brands = _json.loads(m.group())
        else:
            raise HTTPException(status_code=502, detail=f"Could not parse AI response: {raw[:200]}")

    return {"brands": brands}


@app.post("/web-search")
async def web_search_brand(req: WebSearchRequest) -> Dict[str, Any]:
    """Search the web for a brand name using Claude with web_search tool."""
    if not ANTHROPIC_API_KEY:
        raise HTTPException(status_code=500, detail="Missing ANTHROPIC_API_KEY")

    headers = {
        "x-api-key": ANTHROPIC_API_KEY,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    body = {
        "model": _ai_state["model"],
        "max_tokens": 1000,
        "tools": [{"type": "web_search_20250305", "name": "web_search"}],
        "system": (
            "Sei un esperto di branding. Analizza se un nome brand esiste già sul web "
            "come marchio o azienda commerciale. "
            "Rispondi SOLO con JSON valido, nessun markdown o testo aggiuntivo."
        ),
        "messages": [{
            "role": "user",
            "content": (
                f'Cerca il nome brand "{req.name}" nel settore {req.sector}. '
                f'Esiste già come azienda, brand o marchio commerciale?\n'
                f'Rispondi SOLO con questo JSON:\n'
                f'{{"verdict":"ok"|"warn"|"risk"|"info","summary":"frase max 20 parole","findings":["max 3 voci"]}}'
            )
        }]
    }

    import re as _re, json as _json
    try:
        data = await anthropic_post(body)
        content = data.get("content", [])
        raw = "".join(b.get("text", "") for b in content if b.get("type") == "text")
        clean = raw.replace("```json", "").replace("```", "").strip()

        try:
            result = _json.loads(clean)
        except Exception:
            m = _re.search(r'\{[\s\S]*\}', clean)
            result = _json.loads(m.group()) if m else {
                "verdict": "info",
                "summary": "Verifica manuale consigliata.",
                "findings": []
            }
        return result

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e))



# ---------------------------------------------------
# PDF REPORT endpoint
# ---------------------------------------------------
from io import BytesIO
from fastapi.responses import StreamingResponse
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import mm
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    HRFlowable,
)
from reportlab.lib.enums import TA_CENTER

C_BLACK   = colors.HexColor("#1a1a18")
C_DARK    = colors.HexColor("#3a3a36")
C_MID     = colors.HexColor("#6a6a62")
C_LIGHT   = colors.HexColor("#9a9a92")
C_RULE    = colors.HexColor("#e5e5e0")
C_BG      = colors.HexColor("#f8f8f6")
C_GREEN   = colors.HexColor("#1a6b3a")
C_GREEN_B = colors.HexColor("#f0faf4")
C_AMBER   = colors.HexColor("#c8800a")
C_AMBER_B = colors.HexColor("#fdf8f0")
C_RED     = colors.HexColor("#8b1a1a")
C_RED_B   = colors.HexColor("#fdf0f0")
C_PURPLE  = colors.HexColor("#4a1a6b")
C_BLUE    = colors.HexColor("#1a3a6b")

def _score_color(score):
    if score <= 30: return C_GREEN
    if score <= 60: return C_AMBER
    return C_RED

def _risk_color(level):
    l = (level or "").lower()
    if l == "basso": return C_GREEN
    if l == "medio": return C_AMBER
    return C_RED

def _score_label(score):
    if score <= 30: return "Rischio contenuto"
    if score <= 60: return "Rischio moderato"
    return "Rischio elevato"

def _euipo_status_it(s):
    m = {"Registered":"Registrato","Filed":"Depositato","Under examination":"In esame",
         "Opposed":"Opposto","Refused":"Rifiutato","Withdrawn":"Ritirato",
         "Expired":"Scaduto","Surrendered":"Rinunciato","Cancelled":"Cancellato"}
    return m.get(s, s or "—")

_ACTIVE = {"Registered","Filed","Under examination","Opposed"}


class ReportRequest(BaseModel):
    brief: Dict[str, Any]
    brands: List[Dict[str, Any]]


@app.post("/brands/report")
async def brands_report(req: ReportRequest):
    from datetime import datetime as _dt
    buf = BytesIO()
    W, H = A4
    M = 20 * mm

    doc = SimpleDocTemplate(
        buf, pagesize=A4,
        leftMargin=M, rightMargin=M,
        topMargin=M, bottomMargin=M,
        title="BrandForge — Naming Report",
        author="BrandForge AI",
    )

    def st(name, **kw):
        return ParagraphStyle(name, **kw)

    S = {
        "cover_title": st("ct", fontSize=26, leading=32, textColor=C_BLACK, fontName="Helvetica-Bold", spaceAfter=4),
        "cover_sub":   st("cs", fontSize=11, leading=16, textColor=C_MID,   fontName="Helvetica"),
        "cover_meta":  st("cm", fontSize=9,  leading=14, textColor=C_LIGHT, fontName="Helvetica"),
        "section":     st("sec",fontSize=7,  leading=10, textColor=C_LIGHT, fontName="Helvetica-Bold",
                          spaceBefore=18, spaceAfter=8),
        "brand_name":  st("bn", fontSize=20, leading=24, textColor=C_BLACK, fontName="Helvetica-Bold", spaceAfter=2),
        "tagline":     st("tl", fontSize=10, leading=14, textColor=C_MID,   fontName="Helvetica-Oblique", spaceAfter=10),
        "label":       st("lb", fontSize=7,  leading=10, textColor=C_LIGHT, fontName="Helvetica-Bold",
                          spaceBefore=8, spaceAfter=3),
        "body":        st("bd", fontSize=9,  leading=14, textColor=C_DARK,  fontName="Helvetica"),
        "body_sm":     st("bs", fontSize=8,  leading=12, textColor=C_MID,   fontName="Helvetica"),
        "mono":        st("mn", fontSize=8,  leading=12, textColor=C_MID,   fontName="Courier"),
        "hit_name":    st("hn", fontSize=9,  leading=12, textColor=C_BLACK, fontName="Helvetica-Bold"),
        "hit_meta":    st("hm", fontSize=8,  leading=11, textColor=C_MID,   fontName="Helvetica"),
    }

    story = []
    cw = W - 2 * M

    def rule(color=C_RULE, t=0.5):
        return HRFlowable(width="100%", thickness=t, color=color, spaceAfter=0, spaceBefore=0)

    def sp(h=4):
        return Spacer(1, h * mm)

    # COVER
    story += [sp(12),
              Paragraph("BRANDFORGE", st("logo", fontSize=7, textColor=C_LIGHT, fontName="Helvetica-Bold")),
              sp(10), rule(C_BLACK, 1.5), sp(6),
              Paragraph("Naming &amp; Trademark<br/>Intelligence Report", S["cover_title"]),
              sp(4), rule(), sp(6)]

    brief = req.brief
    tdata = [[Paragraph(r[0], st("bl", fontSize=7, fontName="Helvetica-Bold", textColor=C_LIGHT)),
              Paragraph(r[1][:200], st("bv", fontSize=9, fontName="Helvetica", textColor=C_DARK))]
             for r in [
                 ["Business",   brief.get("description","—")],
                 ["Settore",    brief.get("sector","—")],
                 ["Mercato",    brief.get("market","—")],
                 ["Stile",      brief.get("styles","—")],
                 ["Nomi",       str(len(req.brands))],
             ]]
    bt = Table(tdata, colWidths=[28*mm, cw-28*mm])
    bt.setStyle(TableStyle([
        ("ROWBACKGROUNDS",(0,0),(-1,-1),[C_BG, colors.white]),
        ("TOPPADDING",(0,0),(-1,-1),5), ("BOTTOMPADDING",(0,0),(-1,-1),5),
        ("LEFTPADDING",(0,0),(-1,-1),8), ("RIGHTPADDING",(0,0),(-1,-1),8),
        ("VALIGN",(0,0),(-1,-1),"TOP"),
    ]))
    story += [bt, sp(4),
              Paragraph(f"Generato il {_dt.now().strftime('%d/%m/%Y alle %H:%M')} · BrandForge AI", S["cover_meta"]),
              sp(6), rule(), sp(3),
              Paragraph("Report orientativo. Non sostituisce consulenza legale IP. Dati EUIPO aggiornati al momento della ricerca.", S["body_sm"]),
              sp(3), rule()]

    # INDEX
    story.append(Paragraph("NOMI ANALIZZATI", S["section"]))
    hdr = [Paragraph(t, st("ih", fontSize=7, fontName="Helvetica-Bold", textColor=C_LIGHT))
           for t in ["Nome","Track","Risk Score","EUIPO"]]
    idx_rows = [hdr]
    for b in req.brands:
        rs   = b.get("_riskScore") or {}
        score = rs.get("score","—")
        sc_c  = _score_color(score) if isinstance(score,int) else C_MID
        eu    = b.get("euipoResults") or {}
        tot   = eu.get("total",0)
        act   = len([r for r in (eu.get("results") or []) if r.get("status") in _ACTIVE])
        eu_s  = "Libero" if tot==0 else (f"{act} conflitti" if act else f"{tot} simili")
        t_c   = C_PURPLE if b.get("track")=="creative" else C_BLUE
        idx_rows.append([
            Paragraph(b.get("name","—"), st("in2", fontSize=10, fontName="Helvetica-Bold", textColor=C_BLACK)),
            Paragraph("Creativo" if b.get("track")=="creative" else "Safe",
                      st("it", fontSize=8, fontName="Helvetica", textColor=t_c)),
            Paragraph(str(score), st("isc", fontSize=11, fontName="Helvetica-Bold", textColor=sc_c)),
            Paragraph(eu_s, S["body_sm"]),
        ])
    it = Table(idx_rows, colWidths=[cw-75*mm, 28*mm, 22*mm, 25*mm])
    it.setStyle(TableStyle([
        ("LINEBELOW",(0,0),(-1,-2), 0.3, C_RULE),
        ("TOPPADDING",(0,0),(-1,-1),4), ("BOTTOMPADDING",(0,0),(-1,-1),4),
        ("LEFTPADDING",(0,0),(-1,-1),4), ("RIGHTPADDING",(0,0),(-1,-1),4),
        ("VALIGN",(0,0),(-1,-1),"MIDDLE"),
    ]))
    story.append(it)

    # BRAND CARDS
    for b in req.brands:
        story.append(sp(8))
        story.append(rule(C_BLACK, 0.8))
        story.append(sp(4))

        rs     = b.get("_riskScore") or {}
        score  = rs.get("score", 0)
        sc_col = _score_color(score)
        track  = b.get("track","safe")
        t_color = C_PURPLE if track=="creative" else C_BLUE
        t_label = "CREATIVO" if track=="creative" else "SAFE"
        eu      = b.get("euipoResults") or {}
        eu_res  = eu.get("results") or []
        eu_tot  = eu.get("total", len(eu_res))
        active_eu = [r for r in eu_res if r.get("status") in _ACTIVE]

        # Name + score row
        ht = Table([[
            [Paragraph(b.get("name","—"), S["brand_name"]),
             Paragraph(b.get("tagline",""), S["tagline"])],
            [Paragraph(t_label, st("tp", fontSize=7, fontName="Helvetica-Bold", textColor=t_color)),
             Paragraph(str(score), st("sc2", fontSize=28, fontName="Helvetica-Bold", textColor=sc_col, leading=30)),
             Paragraph(_score_label(score), st("sl2", fontSize=7, fontName="Helvetica", textColor=sc_col))],
        ]], colWidths=[cw-38*mm, 38*mm])
        ht.setStyle(TableStyle([
            ("VALIGN",(0,0),(-1,-1),"TOP"),
            ("TOPPADDING",(0,0),(-1,-1),0),("BOTTOMPADDING",(0,0),(-1,-1),0),
            ("LEFTPADDING",(0,0),(-1,-1),0),("RIGHTPADDING",(0,0),(-1,-1),0),
            ("ALIGN",(1,0),(1,0),"RIGHT"),
        ]))
        story.append(ht)

        # Risk bar
        fill_w = max(cw * (score/100), 1)
        bar = Table([["",""]], colWidths=[fill_w, cw-fill_w], rowHeights=[3])
        bar.setStyle(TableStyle([
            ("BACKGROUND",(0,0),(0,0), sc_col),
            ("BACKGROUND",(1,0),(1,0), C_RULE),
            ("TOPPADDING",(0,0),(-1,-1),0),("BOTTOMPADDING",(0,0),(-1,-1),0),
            ("LEFTPADDING",(0,0),(-1,-1),0),("RIGHTPADDING",(0,0),(-1,-1),0),
        ]))
        story.append(sp(2))
        story.append(bar)
        if rs.get("breakdown"):
            story.append(sp(1))
            story.append(Paragraph(" · ".join(rs["breakdown"]), S["mono"]))

        # Risk chips
        def chip(label, level):
            l = (level or "").lower()
            bg = C_GREEN_B if l=="basso" else (C_AMBER_B if l=="medio" else C_RED_B)
            fc = _risk_color(level)
            c = Table([[Paragraph(f"<b>{label}:</b> {l or '?'}", st("rc", fontSize=8, fontName="Helvetica", textColor=fc))]],
                       colWidths=[55*mm])
            c.setStyle(TableStyle([("BACKGROUND",(0,0),(0,0),bg),
                ("TOPPADDING",(0,0),(0,0),4),("BOTTOMPADDING",(0,0),(0,0),4),
                ("LEFTPADDING",(0,0),(0,0),7),("RIGHTPADDING",(0,0),(0,0),7)]))
            return c

        story.append(sp(3))
        ch = Table([[chip("Branding",b.get("branding_risk","")), Spacer(4*mm,1),
                     chip("Registrazione",b.get("registration_risk",""))]],
                    colWidths=[55*mm,4*mm,55*mm])
        ch.setStyle(TableStyle([("VALIGN",(0,0),(-1,-1),"MIDDLE"),
            ("TOPPADDING",(0,0),(-1,-1),0),("BOTTOMPADDING",(0,0),(-1,-1),0),
            ("LEFTPADDING",(0,0),(-1,-1),0),("RIGHTPADDING",(0,0),(-1,-1),0)]))
        story.append(ch)

        for lbl, key in [("TERRITORIO","territory"),("TONE OF VOICE","tone_of_voice"),("RAZIONALE","rationale")]:
            if b.get(key):
                story.append(Paragraph(lbl, S["label"]))
                story.append(Paragraph(b[key], S["body"]))

        # S&W
        strg = b.get("strengths") or []
        weak = b.get("weaknesses") or []
        if strg or weak:
            story.append(Paragraph("PUNTI DI FORZA · CRITICITÀ", S["label"]))
            rows = []
            for idx in range(max(len(strg),len(weak))):
                rows.append([
                    Paragraph(f"↗  {strg[idx]}" if idx<len(strg) else "", st("sg2",fontSize=8,fontName="Helvetica",textColor=C_DARK)),
                    Paragraph(f"↘  {weak[idx]}" if idx<len(weak) else "", st("wk2",fontSize=8,fontName="Helvetica",textColor=C_MID)),
                ])
            sw = Table(rows, colWidths=[cw/2, cw/2])
            sw.setStyle(TableStyle([("TOPPADDING",(0,0),(-1,-1),3),("BOTTOMPADDING",(0,0),(-1,-1),3),
                ("LEFTPADDING",(0,0),(-1,-1),0),("RIGHTPADDING",(0,0),(-1,-1),6),
                ("VALIGN",(0,0),(-1,-1),"TOP"),("LINEBELOW",(0,0),(-1,-2),0.3,C_RULE)]))
            story.append(sw)

        story.append(Paragraph("CLASSI NICE", S["label"]))
        nc_list = b.get("nice_classes") or []
        story.append(Paragraph(", ".join(str(c) for c in nc_list) if nc_list else "Tutte le classi (nessun filtro)", S["body"]))
        if b.get("variants"):
            story.append(Paragraph("VARIANTI", S["label"]))
            story.append(Paragraph("   ".join(b["variants"]), S["body"]))

        # EUIPO
        story += [sp(4), rule(), Paragraph("VERIFICA EUIPO", S["label"])]
        if eu_tot == 0:
            eb = Table([[Paragraph("Nessun marchio trovato su EUIPO.", st("ec2",fontSize=9,fontName="Helvetica",textColor=C_GREEN))]],
                        colWidths=[cw])
            eb.setStyle(TableStyle([("BACKGROUND",(0,0),(0,0),C_GREEN_B),
                ("TOPPADDING",(0,0),(0,0),6),("BOTTOMPADDING",(0,0),(0,0),6),
                ("LEFTPADDING",(0,0),(0,0),8),("RIGHTPADDING",(0,0),(0,0),8)]))
            story.append(eb)
        else:
            story.append(Paragraph(f"{eu_tot} marchio/i trovato/i — {len(active_eu)} attivo/i", S["body_sm"]))
            hit_rows = []
            for tm in eu_res[:5]:
                st_it = _euipo_status_it(tm.get("status",""))
                st_c  = C_RED if tm.get("status") in _ACTIVE else C_MID
                cls   = ", ".join(str(c) for c in (tm.get("niceClasses") or []))
                sim   = tm.get("similarity_score")
                sim_txt = f" (~{sim}%)" if sim and sim < 100 else ""
                hit_rows.append([
                    [Paragraph(tm.get("name","—")+sim_txt, S["hit_name"]),
                     Paragraph(f"N° {tm.get('applicationNumber','—')}  ·  {tm.get('applicant','—')}", S["hit_meta"]),
                     Paragraph(f"Classi: {cls or '—'}  ·  {tm.get('registrationDate','—')}", S["hit_meta"])],
                    Paragraph(st_it, st("hs2",fontSize=8,fontName="Helvetica-Bold",textColor=st_c)),
                ])
            ht2 = Table(hit_rows, colWidths=[cw-28*mm, 28*mm])
            ht2.setStyle(TableStyle([
                ("ROWBACKGROUNDS",(0,0),(-1,-1),[C_BG,colors.white]),
                ("TOPPADDING",(0,0),(-1,-1),5),("BOTTOMPADDING",(0,0),(-1,-1),5),
                ("LEFTPADDING",(0,0),(-1,-1),6),("RIGHTPADDING",(0,0),(-1,-1),6),
                ("VALIGN",(0,0),(-1,-1),"TOP"),("ALIGN",(1,0),(1,-1),"RIGHT"),
            ]))
            story.append(ht2)
            if eu_tot > 5:
                story.append(Paragraph(f"+ altri {eu_tot-5} su eSearch Plus EUIPO", S["body_sm"]))

        # Web search
        ws = b.get("webSearch") or {}
        if ws and ws.get("summary"):
            v   = ws.get("verdict","info")
            v_c = {"ok":C_GREEN,"warn":C_AMBER,"risk":C_RED,"info":C_BLUE}.get(v,C_MID)
            v_b = {"ok":C_GREEN_B,"warn":C_AMBER_B,"risk":C_RED_B,"info":colors.HexColor("#f0f4fa")}.get(v,C_BG)
            v_lbl = {"ok":"Nessun uso rilevante","warn":"Usi presenti — approfondire",
                     "risk":"Nome già usato commercialmente","info":"Dati limitati"}.get(v,"")
            ws_rows = [
                [Paragraph("RICERCA WEB", st("wsl2",fontSize=7,fontName="Helvetica-Bold",textColor=C_LIGHT))],
                [Paragraph(f"<b>{v_lbl}</b> — {ws.get('summary','')}", st("wsr2",fontSize=8,fontName="Helvetica",textColor=v_c))],
            ]
            for f in (ws.get("findings") or [])[:3]:
                ws_rows.append([Paragraph(f"· {f}", S["body_sm"])])
            wt = Table(ws_rows, colWidths=[cw])
            wt.setStyle(TableStyle([
                ("BACKGROUND",(0,0),(0,0),C_BG),
                ("BACKGROUND",(0,1),(-1,-1),v_b),
                ("TOPPADDING",(0,0),(-1,-1),5),("BOTTOMPADDING",(0,0),(-1,-1),5),
                ("LEFTPADDING",(0,0),(-1,-1),8),("RIGHTPADDING",(0,0),(-1,-1),8),
            ]))
            story += [sp(3), wt]

        # Parere preliminare
        parere = b.get("parere") or {}
        if parere and parere.get("parere"):
            pv  = parere.get("verdict", "warn")
            pv_c = {"ok": C_GREEN, "warn": C_AMBER, "risk": C_RED}.get(pv, C_AMBER)
            pv_b = {"ok": C_GREEN_B, "warn": colors.HexColor("#fffbf0"), "risk": C_RED_B}.get(pv, colors.HexColor("#fffbf0"))
            pv_lbl = {"ok": "FAVOREVOLE", "warn": "CAUTO", "risk": "CRITICO"}.get(pv, "CAUTO")
            p_rows = [
                [Paragraph("⚖  PARERE PRELIMINARE", st("ph", fontSize=7, fontName="Helvetica-Bold", textColor=colors.HexColor("#92640a"))),
                 Paragraph(pv_lbl, st("pv", fontSize=7, fontName="Helvetica-Bold", textColor=pv_c, alignment=2))],
                [Paragraph(parere.get("parere", ""), st("pt", fontSize=8, fontName="Helvetica", textColor=C_BLACK, leading=12)), ""],
                [Paragraph(parere.get("disclaimer", ""), st("pd", fontSize=7, fontName="Helvetica-Oblique", textColor=C_MID, leading=10)), ""],
            ]
            pt = Table(p_rows, colWidths=[cw*0.78, cw*0.22])
            pt.setStyle(TableStyle([
                ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#fef3c7")),
                ("BACKGROUND", (0,1), (-1,1), pv_b),
                ("BACKGROUND", (0,2), (-1,2), colors.HexColor("#fdf6e3")),
                ("SPAN", (0,1), (1,1)),
                ("SPAN", (0,2), (1,2)),
                ("LINEBELOW", (0,1), (-1,1), 0.5, colors.HexColor("#e8d5a3")),
                ("TOPPADDING",(0,0),(-1,-1),6),("BOTTOMPADDING",(0,0),(-1,-1),6),
                ("LEFTPADDING",(0,0),(-1,-1),8),("RIGHTPADDING",(0,0),(-1,-1),8),
            ]))
            story += [sp(5), pt]

    # SUMMARY TABLE
    story += [sp(10), rule(C_BLACK,1), sp(4), Paragraph("RIEPILOGO COMPARATIVO", S["section"])]
    sorted_b = sorted(req.brands, key=lambda b: (b.get("_riskScore") or {}).get("score",99))
    hdr2 = [Paragraph(t, st("sh2",fontSize=7,fontName="Helvetica-Bold",textColor=C_LIGHT))
            for t in ["Nome","Track","Risk","Brand","Reg.","EUIPO","Classi NICE"]]
    sum_rows = [hdr2]
    for b in sorted_b:
        rs2  = b.get("_riskScore") or {}
        sc2  = rs2.get("score","—")
        sc2c = _score_color(sc2) if isinstance(sc2,int) else C_MID
        eu2  = b.get("euipoResults") or {}
        tot2 = eu2.get("total",0)
        act2 = len([r for r in (eu2.get("results") or []) if r.get("status") in _ACTIVE])
        eu2s = "Libero" if tot2==0 else (f"{act2} conflitti" if act2 else f"{tot2} simili")
        nc2 = ", ".join(str(c) for c in (b.get("nice_classes") or [])[:4]) or "Tutte"
        t2c  = C_PURPLE if b.get("track")=="creative" else C_BLUE
        sum_rows.append([
            Paragraph(b.get("name","—"), st("sn2",fontSize=9,fontName="Helvetica-Bold",textColor=C_BLACK)),
            Paragraph("Creativo" if b.get("track")=="creative" else "Safe",
                      st("st3",fontSize=8,fontName="Helvetica",textColor=t2c)),
            Paragraph(str(sc2), st("ss2",fontSize=11,fontName="Helvetica-Bold",textColor=sc2c)),
            Paragraph((b.get("branding_risk") or "—").capitalize(),
                      st("sb2",fontSize=8,fontName="Helvetica",textColor=_risk_color(b.get("branding_risk","")))),
            Paragraph((b.get("registration_risk") or "—").capitalize(),
                      st("sr3",fontSize=8,fontName="Helvetica",textColor=_risk_color(b.get("registration_risk","")))),
            Paragraph(eu2s, st("se2",fontSize=8,fontName="Helvetica",textColor=C_DARK)),
            Paragraph(nc2 or "—", S["body_sm"]),
        ])
    cws2 = [36*mm, 20*mm, 16*mm, 20*mm, 20*mm, 22*mm, cw-134*mm]
    sum_t = Table(sum_rows, colWidths=cws2, repeatRows=1)
    sum_t.setStyle(TableStyle([
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[C_BG,colors.white]),
        ("LINEBELOW",(0,0),(-1,0),0.8,C_BLACK),
        ("LINEBELOW",(0,1),(-1,-2),0.3,C_RULE),
        ("TOPPADDING",(0,0),(-1,-1),5),("BOTTOMPADDING",(0,0),(-1,-1),5),
        ("LEFTPADDING",(0,0),(-1,-1),5),("RIGHTPADDING",(0,0),(-1,-1),5),
        ("VALIGN",(0,0),(-1,-1),"MIDDLE"),
    ]))
    story.append(sum_t)

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(C_LIGHT)
        canvas.drawString(M, 12*mm, "BrandForge AI — Report orientativo. Non sostituisce consulenza legale IP.")
        canvas.drawRightString(W-M, 12*mm, f"Pag. {doc.page}  ·  {_dt.now().strftime('%d/%m/%Y')}")
        canvas.line(M, 14*mm, W-M, 14*mm)
        canvas.restoreState()

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    buf.seek(0)
    return StreamingResponse(
        buf,
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="brandforge-report.pdf"'},
    )


# ---------------------------------------------------
# SERVE FRONTEND at /app
# ---------------------------------------------------
from fastapi.responses import HTMLResponse
from pathlib import Path as _Path

@app.get("/app", response_class=HTMLResponse)
def serve_app():
    html_file = _Path(__file__).parent / "brand-agent.html"
    return html_file.read_text(encoding="utf-8")
# ---------------------------------------------------
# DOMAIN CHECK endpoint
# ---------------------------------------------------
class DomainCheckRequest(BaseModel):
    name: str = Field(..., description="Brand name to check")

@app.post("/domain-check")
async def domain_check(req: DomainCheckRequest) -> Dict[str, Any]:
    """Check domain availability via DNS resolution + RDAP fallback."""
    import re as _re
    import asyncio
    import socket

    base = _re.sub(r"[^a-z0-9-]", "", req.name.lower()
        .replace(" ", "-").replace("'", "")
        .replace("è","e").replace("à","a").replace("ò","o")
        .replace("ì","i").replace("ù","u").replace("é","e")
        .replace("ë","e").replace("ï","i")).strip("-")
    if not base:
        raise HTTPException(status_code=400, detail="Invalid name")

    tlds = ["com", "it", "eu", "net", "io"]

    async def check_tld(tld: str) -> Dict[str, Any]:
        domain = f"{base}.{tld}"

        # 1. DNS resolution — fastest and most reliable
        dns_found = False
        try:
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(None, socket.getaddrinfo, domain, None)
            dns_found = True
        except socket.gaierror:
            pass
        except Exception:
            pass

        if dns_found:
            return {"domain": domain, "available": False, "status": "registrato", "method": "dns"}

        # 2. RDAP double-check for domains with no active DNS
        try:
            async with httpx.AsyncClient(timeout=10) as client:
                r = await client.get(
                    f"https://rdap.org/domain/{domain}",
                    headers={"Accept": "application/json"},
                    follow_redirects=True,
                )
            if r.status_code == 200:
                return {"domain": domain, "available": False, "status": "registrato", "method": "rdap"}
            elif r.status_code == 404:
                return {"domain": domain, "available": True, "status": "disponibile", "method": "rdap"}
            else:
                return {"domain": domain, "available": None, "status": "non verificabile", "method": "rdap"}
        except Exception:
            return {"domain": domain, "available": None, "status": "non verificabile", "method": "timeout"}

    results = await asyncio.gather(*[check_tld(tld) for tld in tlds])

    return {
        "base": base,
        "name": req.name,
        "domains": list(results),
        "available_count": sum(1 for d in results if d["available"] is True),
    }


# ---------------------------------------------------
# SOCIAL SEARCH endpoint
# ---------------------------------------------------
class SocialSearchRequest(BaseModel):
    name: str
    sector: str = "generale"

@app.post("/social-search")
async def social_search(req: SocialSearchRequest) -> Dict[str, Any]:
    """Search Instagram and Facebook profiles for a brand name using Claude."""
    if not ANTHROPIC_API_KEY:
        raise HTTPException(status_code=500, detail="Missing ANTHROPIC_API_KEY")

    headers = {
        "x-api-key": ANTHROPIC_API_KEY,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    body = {
        "model": _ai_state["model"],
        "max_tokens": 800,
        "tools": [{"type": "web_search_20250305", "name": "web_search"}],
        "system": (
            "Sei un esperto di branding digitale. Cerca profili social per un nome brand. "
            "Rispondi SOLO con JSON valido, nessun markdown o testo aggiuntivo."
        ),
        "messages": [{
            "role": "user",
            "content": (
                f'Cerca se esiste un profilo Instagram o Facebook con il nome "{req.name}" '
                f'nel settore {req.sector}. '
                f'Cerca sia instagram.com/{req.name.lower().replace(" ","")} '
                f'sia facebook.com/{req.name.lower().replace(" ","")} '
                f'e nomi simili.\n'
                f'Rispondi SOLO con questo JSON:\n'
                f'{{"instagram":{{"found":true|false,"handle":"@handle o null","url":"url o null","note":"breve nota"}},'
                f'"facebook":{{"found":true|false,"handle":"nome o null","url":"url o null","note":"breve nota"}},'
                f'"summary":"frase max 15 parole","verdict":"ok"|"warn"|"risk"}}'
            )
        }]
    }

    import re as _re, json as _json
    try:
        data = await anthropic_post(body)
        content = data.get("content", [])
        raw = "".join(b.get("text", "") for b in content if b.get("type") == "text")
        clean = raw.replace("```json", "").replace("```", "").strip()
        try:
            result = _json.loads(clean)
        except Exception:
            m = _re.search(r'\{[\s\S]*\}', clean)
            result = _json.loads(m.group()) if m else {
                "instagram": {"found": False, "handle": None, "url": None, "note": "Non verificabile"},
                "facebook":  {"found": False, "handle": None, "url": None, "note": "Non verificabile"},
                "summary": "Verifica manuale consigliata.",
                "verdict": "info"
            }
        return result

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e))


# ---------------------------------------------------
# PARERE PRELIMINARE endpoint
# ---------------------------------------------------
class ParereRequest(BaseModel):
    name: str
    sector: str = "generale"
    market: str = "Europa"
    euipo: Optional[Dict] = None
    web_search: Optional[Dict] = None
    domains: Optional[Dict] = None
    social: Optional[Dict] = None

@app.post("/parere")
async def genera_parere(req: ParereRequest) -> Dict[str, Any]:
    """Generate a brief preliminary opinion on brand registrability."""
    if not ANTHROPIC_API_KEY:
        raise HTTPException(status_code=500, detail="Missing ANTHROPIC_API_KEY")

    # Build context summary for the AI
    euipo_summary = ""
    if req.euipo:
        direct = req.euipo.get("direct_count", 0)
        phonetic = req.euipo.get("phonetic_count", 0)
        total = req.euipo.get("total", 0)
        results = req.euipo.get("results", [])
        active = [r for r in results if r.get("status","").lower() in ("registered","renewed","application published","opposition period","application filed")]
        euipo_summary = f"EUIPO: {total} marchi trovati ({direct} diretti, {phonetic} fonetici). Marchi attivi: {len(active)}."
        if active:
            euipo_summary += " Conflitti attivi: " + ", ".join(f"{r.get('name','?')} [{r.get('status','?')}]" for r in active[:3])

    web_summary = ""
    if req.web_search:
        web_summary = f"Web: {req.web_search.get('verdict','?')} — {req.web_search.get('summary','')}"

    domain_summary = ""
    if req.domains and req.domains.get("domains"):
        free = [d["domain"] for d in req.domains["domains"] if d.get("available") is True]
        taken = [d["domain"] for d in req.domains["domains"] if d.get("available") is False]
        domain_summary = f"Domini liberi: {', '.join(free) or 'nessuno'}. Occupati: {', '.join(taken) or 'nessuno'}."

    social_summary = ""
    if req.social:
        ig = req.social.get("instagram", {})
        fb = req.social.get("facebook", {})
        social_summary = f"Instagram: {'trovato' if ig.get('found') else 'libero'}. Facebook: {'trovato' if fb.get('found') else 'libero'}."

    prompt = (
        f"Sei un consulente in proprietà intellettuale. Fornisci un parere preliminare breve (3-4 frasi) "
        f"sulla registrabilità del nome brand \"{req.name}\" nel settore {req.sector}, mercato {req.market}.\n\n"
        f"Dati disponibili:\n"
        f"- {euipo_summary}\n"
        f"- {web_summary}\n"
        f"- {domain_summary}\n"
        f"- {social_summary}\n\n"
        f"Rispondi SOLO con questo JSON (nessun testo extra, nessun markdown):\n"
        f'{{"verdict":"ok"|"warn"|"risk","parere":"3-4 frasi sintetiche in italiano che spiegano il giudizio complessivo e i motivi principali","disclaimer":"Il presente parere è generato da un sistema AI a scopo puramente informativo e non costituisce consulenza legale. Non può essere utilizzato come parere professionale. Per una valutazione vincolante consultare un avvocato specializzato in proprietà intellettuale."}}'
    )

    body = {
        "model": _ai_state["model"],
        "max_tokens": 600,
        "messages": [{"role": "user", "content": prompt}],
    }

    import re as _re, json as _json
    try:
        data = await anthropic_post(body)
        raw = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
        clean = raw.replace("```json", "").replace("```", "").strip()
        try:
            result = _json.loads(clean)
        except Exception:
            m = _re.search(r'\{[\s\S]*\}', clean)
            result = _json.loads(m.group()) if m else {
                "verdict": "warn",
                "parere": "Non è stato possibile generare un parere automatico. Si consiglia una verifica manuale approfondita.",
                "disclaimer": "Il presente parere è generato da un sistema AI a scopo puramente informativo e non costituisce consulenza legale."
            }
        return result
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e))
