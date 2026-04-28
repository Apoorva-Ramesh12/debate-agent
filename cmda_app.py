"""
CMDA-F: Collaborative Multi-Debate Agent Framework
====================================================
Upload any research paper → Get validated research gaps with evidence.

Five Agents:
  1. Summariser       — Summarises the uploaded paper
  2. Topic Extractor  — Extracts research domain & key topics
  3. Gap Generator    — Generates candidate research gaps
  4. Critique Agent   — Challenges each gap using live database retrieval
  5. Defender Agent   — Defends gaps against critique; triggers debate if needed

Run:  streamlit run cmda_app.py
Requires: pip install streamlit anthropic sentence-transformers pymupdf python-docx requests scikit-learn
"""

import streamlit as st
import anthropic
import json
import time
import re
import requests
import fitz  # PyMuPDF
from docx import Document as DocxDocument
from sklearn.feature_extraction.text import TfidfVectorizer
from sentence_transformers import SentenceTransformer, util

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
MODEL = "claude-sonnet-4-20250514"
MAX_DEBATE_ROUNDS = 3
DEFEND_THRESHOLD  = 0.65   # cosine similarity: if defender evidence similarity > this, gap reinstated
TOP_K_RETRIEVAL   = 20     # papers to retrieve per query
SEMANTIC_SCHOLAR_URL = "https://api.semanticscholar.org/graph/v1/paper/search"
ARXIV_URL            = "http://export.arxiv.org/api/query"

# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def load_embedder():
    return SentenceTransformer("all-MiniLM-L6-v2")

def extract_text_from_pdf(file_bytes: bytes) -> str:
    doc = fitz.open(stream=file_bytes, filetype="pdf")
    return "\n".join(page.get_text() for page in doc)

def extract_text_from_docx(file_bytes: bytes) -> str:
    import io
    d = DocxDocument(io.BytesIO(file_bytes))
    return "\n".join(p.text for p in d.paragraphs)

def truncate(text: str, max_chars: int = 12000) -> str:
    return text[:max_chars] if len(text) > max_chars else text

def call_claude(client: anthropic.Anthropic, system: str, user: str) -> str:
    response = client.messages.create(
        model=MODEL,
        max_tokens=2048,
        system=system,
        messages=[{"role": "user", "content": user}]
    )
    return response.content[0].text

def parse_json(text: str) -> dict | list:
    """Safely parse JSON from Claude output (strips markdown fences)."""
    cleaned = re.sub(r"```(?:json)?|```", "", text).strip()
    return json.loads(cleaned)

# ─────────────────────────────────────────────────────────────────────────────
# LITERATURE RETRIEVAL
# ─────────────────────────────────────────────────────────────────────────────

def search_semantic_scholar(query: str, limit: int = 10) -> list[dict]:
    """Returns list of {title, abstract, year, authors, url}"""
    try:
        params = {
            "query": query,
            "limit": limit,
            "fields": "title,abstract,year,authors,externalIds"
        }
        r = requests.get(SEMANTIC_SCHOLAR_URL, params=params, timeout=10)
        if r.status_code != 200:
            return []
        data = r.json().get("data", [])
        results = []
        for p in data:
            if p.get("abstract"):
                results.append({
                    "title": p.get("title", ""),
                    "abstract": p.get("abstract", ""),
                    "year": p.get("year", ""),
                    "source": "Semantic Scholar"
                })
        return results
    except Exception:
        return []

def search_arxiv(query: str, limit: int = 10) -> list[dict]:
    """Returns list of {title, abstract, year}"""
    try:
        params = {
            "search_query": f"all:{query}",
            "max_results": limit,
            "sortBy": "relevance"
        }
        r = requests.get(ARXIV_URL, params=params, timeout=10)
        if r.status_code != 200:
            return []
        # Parse Atom XML
        import xml.etree.ElementTree as ET
        ns = {"atom": "http://www.w3.org/2005/Atom"}
        root = ET.fromstring(r.text)
        results = []
        for entry in root.findall("atom:entry", ns):
            title    = entry.findtext("atom:title", "", ns).strip().replace("\n", " ")
            abstract = entry.findtext("atom:summary", "", ns).strip().replace("\n", " ")
            pub_date = entry.findtext("atom:published", "", ns)[:4]
            if abstract:
                results.append({"title": title, "abstract": abstract, "year": pub_date, "source": "arXiv"})
        return results
    except Exception:
        return []

def retrieve_papers(query: str, k: int = TOP_K_RETRIEVAL) -> list[dict]:
    """Retrieves papers from Semantic Scholar + arXiv, deduplicates by title."""
    half = k // 2
    papers = search_semantic_scholar(query, limit=half) + search_arxiv(query, limit=half)
    seen, unique = set(), []
    for p in papers:
        key = p["title"].lower()[:60]
        if key not in seen:
            seen.add(key)
            unique.append(p)
    return unique[:k]

def papers_to_context(papers: list[dict]) -> str:
    """Formats retrieved papers into a readable context string."""
    if not papers:
        return "No relevant papers retrieved."
    lines = []
    for i, p in enumerate(papers, 1):
        lines.append(
            f"[{i}] {p['title']} ({p.get('year','?')}) — {p['source']}\n"
            f"    Abstract: {p['abstract'][:400]}..."
        )
    return "\n\n".join(lines)

# ─────────────────────────────────────────────────────────────────────────────
# DEMPSTER-SHAFER FUSION
# ─────────────────────────────────────────────────────────────────────────────

def dst_combine(belief_rounds: list[float]) -> float:
    """
    Simple DST combination for a binary frame {valid, invalid}.
    Each round contributes a belief mass m(valid) = score.
    We combine using Dempster's rule (ignoring conflict for simplicity).
    Returns final belief in 'valid'.
    """
    if not belief_rounds:
        return 0.5
    # Combine pairwise: m1 ⊕ m2
    combined = belief_rounds[0]
    for m in belief_rounds[1:]:
        # m(valid) from combined = m1(valid)*m2(valid) + m1(valid)*m2(Θ) + m1(Θ)*m2(valid)
        # simplified: treat uncertainty as (1 - m)
        combined = (combined * m + combined * (1-m) + (1-combined) * m) / \
                   (1 - combined * (1-m) - (1-combined) * m + combined * m + combined * (1-m) + (1-combined) * m)
        # Clamp
        combined = min(max(combined, 0.01), 0.99)
    return round(combined, 3)

# ─────────────────────────────────────────────────────────────────────────────
# THE FIVE AGENTS
# ─────────────────────────────────────────────────────────────────────────────

def agent1_summariser(client, paper_text: str) -> dict:
    """
    Agent 1 — Summariser
    Input:  raw paper text
    Output: structured summary JSON
    """
    system = (
        "You are the Summariser agent in a multi-agent research gap discovery system. "
        "Your task is to read a research paper and produce a structured summary. "
        "Return ONLY valid JSON, no markdown, no preamble."
    )
    user = f"""Read this research paper and return a JSON object with these exact keys:
{{
  "title": "paper title",
  "domain": "main research domain",
  "problem": "the core problem the paper addresses",
  "methodology": "key methods used",
  "results": "key results/contributions",
  "limitations": ["limitation 1", "limitation 2", ...],
  "future_work": ["suggested future work 1", ...]
}}

PAPER TEXT:
{truncate(paper_text)}
"""
    raw = call_claude(client, system, user)
    try:
        return parse_json(raw)
    except Exception:
        return {"title": "Unknown", "domain": "Cybersecurity", "limitations": [], "problem": raw[:500],
                "methodology": "", "results": "", "future_work": []}

def agent2_topic_extractor(client, summary: dict) -> dict:
    """
    Agent 2 — Topic Extractor
    Input:  structured summary
    Output: topic profile + query terms for database retrieval
    """
    system = (
        "You are the Topic Extractor agent. Given a paper summary, identify the key research topics "
        "and generate precise academic database query strings. Return ONLY valid JSON."
    )
    user = f"""Given this paper summary:
{json.dumps(summary, indent=2)}

Return a JSON object:
{{
  "primary_domain": "e.g. cybersecurity / intrusion detection",
  "sub_topics": ["topic1", "topic2", ...],
  "key_concepts": ["concept1", "concept2", ...],
  "search_queries": [
    "query string 1 for database search",
    "query string 2",
    "query string 3"
  ]
}}
Queries should be specific enough to find highly relevant academic papers.
"""
    raw = call_claude(client, system, user)
    try:
        return parse_json(raw)
    except Exception:
        return {"primary_domain": summary.get("domain",""), "sub_topics": [],
                "key_concepts": [], "search_queries": [summary.get("domain","cybersecurity")]}

def agent3_gap_generator(client, summary: dict, topic_profile: dict, retrieved_context: str) -> list[dict]:
    """
    Agent 3 — Gap Generator
    Input:  summary, topic profile, retrieved papers as context
    Output: list of candidate research gaps
    """
    system = (
        "You are the Gap Generator agent. Your task is to identify genuine research gaps: "
        "problems that exist in the research area but are NOT adequately addressed in current literature. "
        "Base your gaps on the paper's limitations and the retrieved academic context. "
        "Return ONLY valid JSON."
    )
    user = f"""Given:
Paper Summary: {json.dumps(summary, indent=2)}
Topic Profile: {json.dumps(topic_profile, indent=2)}

Retrieved Academic Context (existing literature):
{retrieved_context[:4000]}

Identify 4-6 specific research gaps. Return a JSON array:
[
  {{
    "gap_id": "G1",
    "title": "Short gap title",
    "statement": "Precise description of what is missing or unsolved",
    "evidence_from_paper": "What in this paper supports this gap",
    "significance": "Why this gap matters",
    "proposed_direction": "Suggested research approach to fill this gap",
    "confidence": 0.0-1.0
  }},
  ...
]
"""
    raw = call_claude(client, system, user)
    try:
        result = parse_json(raw)
        return result if isinstance(result, list) else []
    except Exception:
        return []

def agent4_critique(client, gap: dict, query: str) -> dict:
    """
    Agent 4 — Critique Agent
    Input:  a single gap + live retrieved papers
    Output: {verdict: 'agree'|'disagree'|'partial', reasoning, evidence_papers, challenge}
    """
    # Retrieve papers specifically for this gap
    gap_query = f"{gap.get('title','')} {query}"
    papers = retrieve_papers(gap_query, k=TOP_K_RETRIEVAL)
    context = papers_to_context(papers)

    system = (
        "You are the Critique Agent — an adversarial reviewer whose job is to CHALLENGE proposed research gaps. "
        "Search the provided academic literature to find evidence that might DISPROVE or WEAKEN the gap claim. "
        "Be rigorous: a gap is only genuine if no existing work addresses it. Return ONLY valid JSON."
    )
    user = f"""Evaluate this research gap:
Gap: {json.dumps(gap, indent=2)}

Retrieved Academic Literature (use this to challenge the gap):
{context[:4000]}

Return a JSON object:
{{
  "verdict": "agree" | "disagree" | "partial",
  "reasoning": "Detailed explanation of your verdict",
  "challenge": "Specific challenge to the gap (if disagree/partial)",
  "supporting_papers": ["title of paper that addresses this gap", ...],
  "belief_mass": 0.0-1.0  // 1.0 = strongly agree gap exists, 0.0 = gap is already solved
}}

If you find papers that directly address this gap, verdict = disagree.
If papers partially address it, verdict = partial.
If no papers address it, verdict = agree.
"""
    raw = call_claude(client, system, user)
    try:
        result = parse_json(raw)
        result["retrieved_papers"] = papers
        return result
    except Exception:
        return {"verdict": "agree", "reasoning": "Could not parse critique", "challenge": "",
                "supporting_papers": [], "belief_mass": 0.7, "retrieved_papers": papers}

def agent5_defender(client, gap: dict, critique: dict, round_num: int, query: str) -> dict:
    """
    Agent 5 — Defender Agent
    Input:  gap, critique verdict, current round number
    Output: {accepted: bool, counter_argument, new_evidence, belief_mass}
    Triggers additional debate if critique disagrees.
    """
    # Retrieve fresh evidence to defend
    defense_query = f"{gap.get('title','')} limitations unsolved challenges {query}"
    papers = retrieve_papers(defense_query, k=TOP_K_RETRIEVAL)
    context = papers_to_context(papers)

    system = (
        "You are the Defender Agent. Your job is to DEFEND proposed research gaps against critique. "
        "Find evidence that the gap is GENUINE and NOT solved by existing work. "
        "Counter the Critique Agent's challenge with specific evidence. Return ONLY valid JSON."
    )
    user = f"""Defend this research gap against the critique:

Gap: {json.dumps(gap, indent=2)}

Critique Challenge: {critique.get('challenge', 'No specific challenge')}
Critique Verdict:   {critique.get('verdict', 'unknown')}
Papers cited by Critique: {critique.get('supporting_papers', [])}

Fresh Academic Evidence (use to build your defense):
{context[:4000]}

Debate Round: {round_num} of {MAX_DEBATE_ROUNDS}

Return a JSON object:
{{
  "counter_argument": "Your detailed defense of why the gap still exists",
  "new_evidence": ["title of paper that supports gap still existing", ...],
  "addresses_critique": true | false,  // Does your defense directly address the critique?
  "gap_refined": "Refined gap statement if needed (or same as original)",
  "belief_mass": 0.0-1.0  // How strongly do you believe the gap is genuine?
}}
"""
    raw = call_claude(client, system, user)
    try:
        result = parse_json(raw)
        result["retrieved_papers"] = papers
        return result
    except Exception:
        return {"counter_argument": "Could not parse defense", "new_evidence": [],
                "addresses_critique": False, "gap_refined": gap.get("statement",""),
                "belief_mass": 0.6, "retrieved_papers": papers}

# ─────────────────────────────────────────────────────────────────────────────
# PCDR DEBATE ORCHESTRATOR
# ─────────────────────────────────────────────────────────────────────────────

def run_pcdr_debate(client, gap: dict, topic_profile: dict, status_fn) -> dict:
    """
    Runs the full PCDR protocol for a single gap.
    Returns a final result dict with DST score and debate transcript.
    """
    query = " ".join(topic_profile.get("search_queries", [topic_profile.get("primary_domain","")]))
    transcript = []
    belief_rounds = []

    # ── Phase 2: Critique ────────────────────────────────────────────────────
    status_fn(f"  🔍 Critique Agent evaluating: {gap['title'][:50]}...")
    critique = agent4_critique(client, gap, query)
    transcript.append({
        "phase": "Critique",
        "verdict": critique.get("verdict"),
        "reasoning": critique.get("reasoning",""),
        "challenge": critique.get("challenge",""),
        "papers_cited": critique.get("supporting_papers",[])
    })
    belief_rounds.append(critique.get("belief_mass", 0.7))

    # If critique agrees, no debate needed
    if critique.get("verdict") == "agree":
        dst_score = dst_combine(belief_rounds)
        return {
            "gap": gap,
            "status": "Accepted",
            "dst_score": dst_score,
            "debate_rounds": 0,
            "critique_verdict": "agree",
            "transcript": transcript,
            "final_statement": gap.get("statement",""),
        }

    # ── Phase 3: Defend (multi-round if needed) ───────────────────────────────
    accepted = False
    rounds_used = 0

    for rnd in range(1, MAX_DEBATE_ROUNDS + 1):
        rounds_used = rnd
        status_fn(f"  ⚔️  Debate round {rnd}/{MAX_DEBATE_ROUNDS} for: {gap['title'][:45]}...")
        defense = agent5_defender(client, gap, critique, rnd, query)
        transcript.append({
            "phase": f"Defend (Round {rnd})",
            "counter_argument": defense.get("counter_argument",""),
            "new_evidence": defense.get("new_evidence",[]),
            "addresses_critique": defense.get("addresses_critique", False),
            "gap_refined": defense.get("gap_refined", gap.get("statement",""))
        })
        belief_rounds.append(defense.get("belief_mass", 0.6))

        # Check if defense is strong enough to close debate
        if defense.get("addresses_critique") and defense.get("belief_mass", 0) >= DEFEND_THRESHOLD:
            accepted = True
            gap["statement"] = defense.get("gap_refined", gap.get("statement",""))
            break

        # Update critique for next round (simplified: re-use original critique)
        critique["challenge"] += f"\n[Round {rnd} defense not accepted: {defense.get('counter_argument','')[:200]}]"

    # ── Phase 4: Resolve (DST) ────────────────────────────────────────────────
    dst_score = dst_combine(belief_rounds)
    # Acceptance threshold: DST > 0.6
    if not accepted:
        accepted = dst_score >= 0.60

    return {
        "gap": gap,
        "status": "Accepted" if accepted else "Rejected",
        "dst_score": dst_score,
        "debate_rounds": rounds_used,
        "critique_verdict": critique.get("verdict","unknown"),
        "transcript": transcript,
        "final_statement": gap.get("statement",""),
    }

# ─────────────────────────────────────────────────────────────────────────────
# FULL PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def run_full_pipeline(client, paper_text: str, status_fn) -> dict:
    """
    Runs the complete CMDA-F pipeline on the extracted paper text.
    Returns the final structured output.
    """
    status_fn("🤖 Agent 1 — Summariser: Reading your paper...")
    summary = agent1_summariser(client, paper_text)

    status_fn("🔬 Agent 2 — Topic Extractor: Identifying research domain and topics...")
    topic_profile = agent2_topic_extractor(client, summary)

    status_fn("📡 Retrieving relevant literature from Semantic Scholar & arXiv...")
    queries = topic_profile.get("search_queries", [topic_profile.get("primary_domain","cybersecurity")])
    all_papers = []
    for q in queries[:2]:  # Limit to 2 queries for speed
        all_papers.extend(retrieve_papers(q, k=10))
    retrieved_context = papers_to_context(all_papers[:20])

    status_fn("💡 Agent 3 — Gap Generator: Identifying candidate research gaps...")
    gaps = agent3_gap_generator(client, summary, topic_profile, retrieved_context)

    if not gaps:
        return {"error": "Gap Generator produced no gaps. Please try a different paper.", "summary": summary}

    status_fn(f"⚖️  Running PCDR debate for {len(gaps)} candidate gaps...")
    results = []
    for gap in gaps:
        result = run_pcdr_debate(client, gap, topic_profile, status_fn)
        results.append(result)
        time.sleep(0.5)  # Rate limiting courtesy

    accepted = [r for r in results if r["status"] == "Accepted"]
    rejected = [r for r in results if r["status"] == "Rejected"]

    return {
        "summary": summary,
        "topic_profile": topic_profile,
        "all_results": results,
        "accepted_gaps": accepted,
        "rejected_gaps": rejected,
        "retrieved_papers_count": len(all_papers),
    }

# ─────────────────────────────────────────────────────────────────────────────
# STREAMLIT UI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    st.set_page_config(
        page_title="CMDA-F Research Gap Discovery",
        page_icon="🔬",
        layout="wide"
    )

    st.title("🔬 CMDA-F: Research Gap Discovery")
    st.markdown(
        "**Collaborative Multi-Debate Agent Framework** — Upload any research paper and discover "
        "validated research gaps using five AI agents and live academic database retrieval."
    )
    st.divider()

    # ── Sidebar: API Key ──────────────────────────────────────────────────────
    with st.sidebar:
        st.header("⚙️ Configuration")
        api_key = st.text_input("Anthropic API Key", type="password",
                                help="Your Anthropic API key (sk-ant-...)")
        st.markdown("---")
        st.markdown("**Five Agents:**")
        st.markdown("1. 📝 Summariser")
        st.markdown("2. 🔍 Topic Extractor")
        st.markdown("3. 💡 Gap Generator")
        st.markdown("4. ⚔️ Critique Agent")
        st.markdown("5. 🛡️ Defender Agent")
        st.markdown("---")
        st.markdown("**Validation Sources:**")
        st.markdown("• Semantic Scholar (200M+ papers)")
        st.markdown("• arXiv (preprints)")
        st.markdown("**Resolution:** Dempster-Shafer Theory")

    # ── File Upload ───────────────────────────────────────────────────────────
    uploaded_file = st.file_uploader(
        "Upload your research paper",
        type=["pdf", "docx"],
        help="Upload a PDF or DOCX research paper to analyse."
    )

    if not uploaded_file:
        st.info("👆 Upload a research paper to begin gap discovery.")
        return

    if not api_key:
        st.warning("⚠️ Please enter your Anthropic API key in the sidebar.")
        return

    # ── Extract Text ──────────────────────────────────────────────────────────
    file_bytes = uploaded_file.read()
    if uploaded_file.name.endswith(".pdf"):
        paper_text = extract_text_from_pdf(file_bytes)
    else:
        paper_text = extract_text_from_docx(file_bytes)

    st.success(f"✅ Paper loaded: **{uploaded_file.name}** ({len(paper_text):,} characters extracted)")

    # ── Run Button ────────────────────────────────────────────────────────────
    if st.button("🚀 Run Gap Discovery", type="primary", use_container_width=True):
        client = anthropic.Anthropic(api_key=api_key)

        # Status display
        status_box = st.empty()
        progress_log = []

        def status_fn(msg: str):
            progress_log.append(msg)
            status_box.markdown("\n\n".join(f"`{m}`" for m in progress_log[-6:]))

        with st.spinner("Running CMDA-F pipeline..."):
            try:
                output = run_full_pipeline(client, paper_text, status_fn)
            except Exception as e:
                st.error(f"Pipeline error: {e}")
                return

        status_box.empty()

        if "error" in output:
            st.error(output["error"])
            return

        # ── Results Display ───────────────────────────────────────────────────
        st.success("✅ Analysis complete!")

        # Summary
        with st.expander("📋 Paper Summary", expanded=True):
            s = output["summary"]
            col1, col2 = st.columns(2)
            with col1:
                st.markdown(f"**Title:** {s.get('title','N/A')}")
                st.markdown(f"**Domain:** {s.get('domain','N/A')}")
                st.markdown(f"**Problem:** {s.get('problem','N/A')}")
            with col2:
                st.markdown(f"**Methodology:** {s.get('methodology','N/A')}")
                st.markdown(f"**Key Results:** {s.get('results','N/A')}")
            if s.get("limitations"):
                st.markdown("**Stated Limitations:**")
                for lim in s["limitations"]:
                    st.markdown(f"  - {lim}")

        # Topic Profile
        with st.expander("🔍 Topic Profile & Search Queries"):
            tp = output["topic_profile"]
            st.markdown(f"**Primary Domain:** {tp.get('primary_domain','')}")
            st.markdown(f"**Sub-topics:** {', '.join(tp.get('sub_topics',[]))}")
            st.markdown(f"**Key Concepts:** {', '.join(tp.get('key_concepts',[]))}")
            st.markdown("**Search Queries Used:**")
            for q in tp.get("search_queries", []):
                st.code(q)

        # Stats
        st.markdown("---")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Gaps Identified", len(output.get("all_results",[])))
        col2.metric("Gaps Accepted", len(output.get("accepted_gaps",[])))
        col3.metric("Gaps Rejected", len(output.get("rejected_gaps",[])))
        col4.metric("Papers Retrieved", output.get("retrieved_papers_count", 0))
        st.markdown("---")

        # Accepted Gaps
        st.subheader("✅ Validated Research Gaps")
        accepted = output.get("accepted_gaps", [])
        if not accepted:
            st.warning("No gaps passed validation. Consider trying a different paper or increasing debate rounds.")
        else:
            for i, res in enumerate(accepted, 1):
                g = res["gap"]
                dst = res["dst_score"]
                rounds = res["debate_rounds"]
                verdict = res["critique_verdict"]

                # Color-code by DST score
                if dst >= 0.80:
                    badge_color = "🟢"
                elif dst >= 0.65:
                    badge_color = "🟡"
                else:
                    badge_color = "🔴"

                with st.expander(
                    f"{badge_color} Gap {i}: {g.get('title','Untitled')} "
                    f"| DST Score: {dst:.3f} | Debate Rounds: {rounds}",
                    expanded=(i == 1)
                ):
                    st.markdown(f"**Gap Statement:** {res['final_statement']}")
                    st.markdown(f"**Evidence from Paper:** {g.get('evidence_from_paper','')}")
                    st.markdown(f"**Significance:** {g.get('significance','')}")
                    st.markdown(f"**Proposed Direction:** {g.get('proposed_direction','')}")
                    st.markdown(f"**Critique Verdict:** `{verdict}`")
                    st.markdown(f"**DST Belief Score:** `{dst:.3f}` (threshold: 0.60)")

                    # Debate Transcript
                    if res["transcript"]:
                        st.markdown("**🗣️ Debate Transcript:**")
                        for turn in res["transcript"]:
                            phase = turn.get("phase","")
                            if "Critique" in phase:
                                st.markdown(f"  **⚔️ {phase}:** {turn.get('reasoning','')}")
                                if turn.get("challenge"):
                                    st.markdown(f"  *Challenge:* {turn.get('challenge','')}")
                                if turn.get("papers_cited"):
                                    st.markdown(f"  *Papers cited:* {', '.join(turn['papers_cited'][:3])}")
                            elif "Defend" in phase:
                                st.markdown(f"  **🛡️ {phase}:** {turn.get('counter_argument','')}")
                                if turn.get("new_evidence"):
                                    st.markdown(f"  *New Evidence:* {', '.join(turn['new_evidence'][:3])}")
                                resolved = turn.get("addresses_critique", False)
                                st.markdown(f"  *Critique Addressed:* {'✅ Yes' if resolved else '❌ No'}")

        # Rejected Gaps
        if output.get("rejected_gaps"):
            st.subheader("❌ Rejected Gaps (already addressed in literature)")
            for res in output["rejected_gaps"]:
                g = res["gap"]
                with st.expander(f"Gap: {g.get('title','Untitled')} | DST: {res['dst_score']:.3f}"):
                    st.markdown(f"**Statement:** {g.get('statement','')}")
                    st.markdown(f"**Reason for Rejection:** DST score {res['dst_score']:.3f} < 0.60 after {res['debate_rounds']} debate rounds.")
                    if res["transcript"]:
                        last = res["transcript"][-1]
                        st.markdown(f"**Final Critique:** {last.get('reasoning', last.get('counter_argument',''))}")

        st.markdown("---")
        st.caption(
            "CMDA-F | Collaborative Multi-Debate Agent Framework | "
            "RV University, Bangalore, India | "
            "Validation via Semantic Scholar & arXiv APIs"
        )


if __name__ == "__main__":
    main()