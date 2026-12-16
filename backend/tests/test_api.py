"""Backend tests.   Run: python -m pytest backend -q"""
import io

import docx
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from fpdf import FPDF

from backend import detector
from backend.main import app

client = TestClient(app)
ESSAYS = pd.read_csv(detector.ROOT / "data" / "processed" / "essays_test.csv")
HUMAN = ESSAYS[ESSAYS.label == 0].text.iloc[0]
AI = ESSAYS[ESSAYS.label == 1].text.iloc[0]


def test_health():
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_human_and_ai_essays_are_told_apart():
    human, ai = client.post("/api/analyze", json={"text": HUMAN}).json(), client.post("/api/analyze", json={"text": AI}).json()
    assert human["prob_ai"] < 0.3 and human["band"] == "likely_human"
    assert ai["prob_ai"] > 0.7 and ai["band"] == "likely_ai"


def test_response_shape_and_consistency():
    body = client.post("/api/analyze", json={"text": AI}).json()
    for key in ["model", "words", "prob_ai", "band", "ai_share", "signals", "segments", "warnings"]:
        assert key in body
    assert 0 <= body["prob_ai"] <= 1 and 0 <= body["ai_share"] <= 1
    assert sum(s["words"] for s in body["segments"]) == body["words"]  # no text lost or duplicated
    assert all(s["words"] >= detector.CHUNK_MIN_WORDS for s in body["segments"][:-1])


def test_same_input_same_output():
    a = client.post("/api/analyze", json={"text": AI}).json()
    b = client.post("/api/analyze", json={"text": AI}).json()
    assert a == b


def test_paragraphs_become_segments():
    text = "\n\n".join([HUMAN[:900], AI[:900]])
    segs = client.post("/api/analyze", json={"text": text}).json()["segments"]
    assert len(segs) >= 2
    assert segs[0]["prob_ai"] < segs[-1]["prob_ai"]  # human part first, AI part last


@pytest.mark.parametrize("sizes", [[100, 20], [100, 100, 20], [100, 100, 100, 5], [10, 10, 10], [500, 30]])
def test_chunks_keep_every_word_once(sizes):
    """Regression test: a short final paragraph used to be merged into the wrong chunk."""
    paras = [" ".join(f"w{i}x{j}" for j in range(n)) for i, n in enumerate(sizes)]
    chunks = detector.split_chunks("\n\n".join(paras))
    assert " ".join(chunks).split() == " ".join(paras).split()  # same words, same order, no duplicates
    assert all(detector.word_count(c) >= detector.CHUNK_MIN_WORDS for c in chunks[:-1]) or len(chunks) == 1


def test_short_text_warns():
    body = client.post("/api/analyze", json={"text": "This is a short sentence."}).json()
    assert body["warnings"] and "unreliable" in body["warnings"][0]


@pytest.mark.parametrize("text, code", [("", 422), ("   \n ", 422), ("word " * 13000, 413)])
def test_bad_text_rejected(text, code):
    assert client.post("/api/analyze", json={"text": text}).status_code == code


def test_missing_field_rejected():
    assert client.post("/api/analyze", json={}).status_code == 422


def test_txt_upload():
    r = client.post("/api/analyze-file", files={"file": ("essay.txt", AI.encode(), "text/plain")})
    assert r.status_code == 200 and r.json()["filename"] == "essay.txt" and r.json()["prob_ai"] > 0.7


def test_docx_upload():
    d = docx.Document()
    for part in [HUMAN[:800], HUMAN[800:1600]]:
        d.add_paragraph(part)
    buf = io.BytesIO(); d.save(buf)
    r = client.post("/api/analyze-file", files={"file": ("report.docx", buf.getvalue(), "application/octet-stream")})
    assert r.status_code == 200 and r.json()["prob_ai"] < 0.5


def test_pdf_upload():
    pdf = FPDF(); pdf.add_page(); pdf.set_font("Helvetica", size=11)
    pdf.multi_cell(0, 6, AI[:2000].encode("latin-1", "ignore").decode("latin-1"))
    r = client.post("/api/analyze-file", files={"file": ("essay.pdf", bytes(pdf.output()), "application/pdf")})
    assert r.status_code == 200 and r.json()["words"] > 100


def test_unsupported_and_broken_files():
    assert client.post("/api/analyze-file", files={"file": ("x.exe", b"MZ...", "application/octet-stream")}).status_code == 415
    assert client.post("/api/analyze-file", files={"file": ("x.docx", b"not a docx", "application/octet-stream")}).status_code == 422
    assert client.post("/api/analyze-file", files={"file": ("big.txt", b"a " * 3_000_000, "text/plain")}).status_code == 413


def test_model_info():
    body = client.get("/api/model-info").json()
    assert body["model"] == "v2_logreg" and len(body["results"]) == 4 and body["limitations"]


def test_homoglyph_attack_is_undone_and_warned():
    """Swapping English letters for identical Cyrillic ones must not fool the detector."""
    ai = AI
    swapped = ai.translate(str.maketrans({"a": "\u0430", "e": "\u0435", "o": "\u043e", "i": "\u0456"}))
    clean_result = client.post("/api/analyze", json={"text": ai}).json()
    attacked = client.post("/api/analyze", json={"text": swapped}).json()
    assert attacked["prob_ai"] == clean_result["prob_ai"]
    assert any("other alphabets" in w for w in attacked["warnings"])
    assert not any("other alphabets" in w for w in clean_result["warnings"])
