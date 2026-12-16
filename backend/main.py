"""FastAPI backend.   Run: uvicorn backend.main:app --reload   (docs at /docs)"""
import io
import os
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend import detector

ROOT = Path(__file__).resolve().parents[1]
MAX_FILE_BYTES = 5 * 1024 * 1024
app = FastAPI(title="CheckMerl API", version="1.0",
              description="Group 07, Fundamental of Machine Learning. Estimates, never proof.")
# Which websites may call this API from a browser. On Render, set ALLOWED_ORIGINS to the
# frontend address, e.g. "https://checkmerl.vercel.app" (comma-separated for several).
ORIGINS = [o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "*").split(",") if o.strip()]
app.add_middleware(CORSMiddleware, allow_origins=ORIGINS, allow_methods=["GET", "POST"], allow_headers=["*"])


class TextIn(BaseModel):
    text: str = Field(..., min_length=1, description="English academic text to analyze")


def check_length(text):
    if not text.strip():
        raise HTTPException(422, "The text is empty.")
    if len(text) > detector.MAX_CHARS:
        raise HTTPException(413, f"Text too long: limit is {detector.MAX_CHARS:,} characters.")


def read_file(name, data):
    ext = Path(name or "").suffix.lower()
    try:
        if ext in (".txt", ".md"):
            return data.decode("utf-8", errors="replace")
        if ext == ".docx":
            import docx
            return "\n".join(p.text for p in docx.Document(io.BytesIO(data)).paragraphs)
        if ext == ".pdf":
            import pdfplumber
            with pdfplumber.open(io.BytesIO(data)) as pdf:
                return "\n".join(page.extract_text() or "" for page in pdf.pages)
    except Exception:
        raise HTTPException(422, f"Could not read this {ext} file. Is it damaged or password-protected?")
    raise HTTPException(415, "Unsupported file type. Use .txt, .docx or .pdf.")


@app.get("/api/health")
def health():
    config, *_ = detector.load()
    return {"status": "ok", "model": config["model"]}


@app.post("/api/analyze")
def analyze(body: TextIn):
    check_length(body.text)
    return detector.analyze(body.text)


@app.post("/api/analyze-file")
async def analyze_file(file: UploadFile = File(...)):
    data = await file.read(MAX_FILE_BYTES + 1)
    if len(data) > MAX_FILE_BYTES:
        raise HTTPException(413, "File too large: limit is 5 MB.")
    text = read_file(file.filename, data)
    check_length(text)
    return {"filename": file.filename, **detector.analyze(text)}


@app.get("/api/model-info")
def model_info():
    """Real evaluation results of the deployed model, for the About page."""
    config, *_ = detector.load()
    row = pd.read_csv(ROOT / "reports" / "v2_results.csv").query("version == 'v2' and model == 'logreg'").iloc[0]
    pct = lambda v: round(float(v) * 100, 1)
    return {
        "model": config["model"],
        "trained_on": "7,656 research abstracts + 1,395 student essays (human and ChatGPT)",
        "results": [
            {"test": "Research abstracts (ChatGPT)", "accuracy": pct(row.abstracts_test_accuracy),
             "humans_flagged": pct(row.abstracts_test_humans_flagged)},
            {"test": "Student essays (ChatGPT)", "accuracy": pct(row.essays_test_accuracy),
             "humans_flagged": pct(row.essays_test_humans_flagged)},
            {"test": "Other AI models (GPT-4, Llama, Mistral, Cohere)", "accuracy": pct(row.fresh_unseen_ai_accuracy),
             "humans_flagged": pct(row.fresh_unseen_ai_humans_flagged)},
            {"test": "Claude essays (AI never seen)", "ai_caught": pct(row.essays_claude_ai_caught)},
        ],
        "limitations": [
            "An estimate, never proof of authorship.",
            "Trained on English academic writing only.",
            "AI models not seen in training (e.g. Claude) are often missed.",
            "Formulaic human writing can be flagged by mistake.",
            "Texts under 150 words are less reliable.",
        ],
    }


# Optional: if a built React site exists (local all-in-one runs), serve it too.
# On Render the frontend is hosted separately, so this folder is absent and only /api runs.
SITE = ROOT / "frontend" / "dist"
if SITE.exists():
    app.mount("/", StaticFiles(directory=SITE, html=True), name="site")
