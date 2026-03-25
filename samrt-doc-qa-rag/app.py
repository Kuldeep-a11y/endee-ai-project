"""
Smart Document Q&A — Streamlit Web UI
Run: streamlit run app.py
"""

import sys
import os
import time

import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from rag_pipeline import SmartDocQA

# ────────────────────────────────────
# Page config
# ────────────────────────────────────
st.set_page_config(
    page_title="Smart Doc Q&A | Endee",
    page_icon="🔍",
    layout="wide",
)

# ────────────────────────────────────
# Sidebar
# ────────────────────────────────────
with st.sidebar:
    st.image("https://endee.io/favicon.ico", width=40)
    st.title("Smart Doc Q&A")
    st.markdown(
        """
        **Powered by**
        - 🗄  [Endee Vector DB](https://endee.io)
        - 🤗  `all-MiniLM-L6-v2` embeddings
        - 🧠  OpenAI GPT-4o-mini (optional)
        """
    )
    st.divider()

    docs_dir = st.text_input("Documents directory", value="data/sample_docs")
    top_k    = st.slider("Top-K results", 1, 10, 5)
    openai_key = st.text_input("OpenAI API key (optional)", type="password")
    if openai_key:
        os.environ["OPENAI_API_KEY"] = openai_key

    if st.button("📥  Ingest / Re-index documents", use_container_width=True):
        with st.spinner("Indexing …"):
            qa   = st.session_state.get("qa") or SmartDocQA()
            n    = qa.ingest(docs_dir)
            st.session_state["qa"] = qa
        st.success(f"Indexed {n} chunk(s) ✅")

    st.divider()
    st.caption("© 2024 Smart Doc Q&A Demo")

# ────────────────────────────────────
# Initialise QA system
# ────────────────────────────────────
if "qa" not in st.session_state:
    with st.spinner("Connecting to Endee …"):
        st.session_state["qa"] = SmartDocQA()

if "history" not in st.session_state:
    st.session_state["history"] = []

qa: SmartDocQA = st.session_state["qa"]

# ────────────────────────────────────
# Main UI
# ────────────────────────────────────
st.title("🔍 Smart Document Q&A")
st.markdown(
    "Ask questions about your documents. Endee retrieves the most relevant passages; "
    "the LLM synthesises a grounded answer."
)

query = st.chat_input("Ask a question about your documents …")

# Display history
for item in st.session_state["history"]:
    with st.chat_message("user"):
        st.write(item["query"])
    with st.chat_message("assistant"):
        st.write(item["answer"])
        if item.get("sources"):
            st.caption(f"Sources: {', '.join(item['sources'])}  •  {item['latency_ms']} ms")

# Handle new query
if query:
    with st.chat_message("user"):
        st.write(query)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving and generating …"):
            result = qa.ask(query, top_k=top_k, return_sources=True)

        st.write(result["answer"])
        if result.get("sources"):
            st.caption(f"Sources: {', '.join(result['sources'])}  •  {result['latency_ms']} ms")

    st.session_state["history"].append({
        "query":      query,
        "answer":     result["answer"],
        "sources":    result.get("sources", []),
        "latency_ms": result.get("latency_ms", "–"),
    })