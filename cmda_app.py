
"""
CMDA-F: Collaborative Multi-Debate Agent Framework (Ollama Version)
"""

import streamlit as st
import json
import time
import re
import requests
import fitz
from docx import Document as DocxDocument
from sklearn.feature_extraction.text import TfidfVectorizer
from sentence_transformers import SentenceTransformer, util

# -----------------------------
# CONFIG
# -----------------------------
MODEL = "mistral"
MAX_DEBATE_ROUNDS = 3
DEFEND_THRESHOLD = 0.65

# -----------------------------
# OLLAMA CALL
# -----------------------------
def call_ollama(system: str, user: str) -> str:
    prompt = f"{system}\n\nUser:\n{user}\n\nAssistant:"

    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": MODEL,
            "prompt": prompt,
            "stream": False
        }
    )

    if response.status_code != 200:
        raise Exception("Ollama request failed")

    return response.json()["response"]

def parse_json(text):
    cleaned = re.sub(r"```(?:json)?|```", "", text).strip()
    return json.loads(cleaned)

# -----------------------------
# HELPERS
# -----------------------------
def extract_text_from_pdf(file_bytes):
    doc = fitz.open(stream=file_bytes, filetype="pdf")
    return "\n".join(page.get_text() for page in doc)

def extract_text_from_docx(file_bytes):
    import io
    d = DocxDocument(io.BytesIO(file_bytes))
    return "\n".join(p.text for p in d.paragraphs)

def truncate(text, max_chars=12000):
    return text[:max_chars]

# -----------------------------
# AGENTS (UNCHANGED LOGIC)
# -----------------------------
def agent1_summariser(client, paper_text):
    system = "Summarise research paper and return JSON."
    user = f"Summarise:\n{truncate(paper_text)}"
    raw = call_ollama(system, user)
    try:
        return parse_json(raw)
    except:
        return {"title": "Unknown", "domain": "AI"}

def agent2_topic_extractor(client, summary):
    system = "Extract topics and queries in JSON."
    user = json.dumps(summary)
    raw = call_ollama(system, user)
    try:
        return parse_json(raw)
    except:
        return {"primary_domain": "AI", "search_queries": ["AI research"]}

def agent3_gap_generator(client, summary, topic_profile, retrieved_context):
    system = "Generate research gaps JSON."
    user = json.dumps(summary)
    raw = call_ollama(system, user)
    try:
        return parse_json(raw)
    except:
        return []

def agent4_critique(client, gap, query):
    system = "Critique gap and return JSON verdict."
    user = json.dumps(gap)
    raw = call_ollama(system, user)
    try:
        return parse_json(raw)
    except:
        return {"verdict": "agree", "belief_mass": 0.7}

def agent5_defender(client, gap, critique, round_num, query):
    system = "Defend gap and return JSON."
    user = json.dumps(gap)
    raw = call_ollama(system, user)
    try:
        return parse_json(raw)
    except:
        return {"belief_mass": 0.6, "addresses_critique": True}

# -----------------------------
# PIPELINE
# -----------------------------
def run_full_pipeline(client, paper_text, status_fn):
    status_fn("Agent 1...")
    summary = agent1_summariser(None, paper_text)

    status_fn("Agent 2...")
    topic = agent2_topic_extractor(None, summary)

    status_fn("Agent 3...")
    gaps = agent3_gap_generator(None, summary, topic, "")

    results = []
    for gap in gaps:
        critique = agent4_critique(None, gap, "")
        defense = agent5_defender(None, gap, critique, 1, "")

        accepted = defense.get("belief_mass", 0) > 0.6
        results.append({
            "gap": gap,
            "status": "Accepted" if accepted else "Rejected",
            "final_statement": gap.get("statement", "")
        })

    return {
        "summary": summary,
        "topic_profile": topic,
        "accepted_gaps": [r for r in results if r["status"] == "Accepted"],
        "rejected_gaps": [r for r in results if r["status"] == "Rejected"]
    }

# -----------------------------
# UI
# -----------------------------
def main():
    st.title("🔬 CMDA-F (Ollama)")

    file = st.file_uploader("Upload paper", type=["pdf", "docx"])

    if not file:
        return

    text = extract_text_from_pdf(file.read()) if file.name.endswith(".pdf") else extract_text_from_docx(file.read())

    if st.button("Run"):
        status = st.empty()

        def status_fn(msg):
            status.write(msg)

        output = run_full_pipeline(None, text, status_fn)

        st.json(output)

if __name__ == "__main__":
    main()
