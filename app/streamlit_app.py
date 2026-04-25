"""
Streamlit frontend for the RAG Documentation Assistant.
Run with: streamlit run app/streamlit_app.py
"""

import streamlit as st
import requests
import json

API_URL = "http://localhost:8000"

st.set_page_config(
    page_title="RAG Documentation Assistant",
    page_icon="📚",
    layout="wide",
)

st.title("📚 RAG Documentation Assistant")
st.caption("Ask questions about your uploaded documents — answers include source citations.")

# --- Sidebar: Upload & Ingest ---
with st.sidebar:
    st.header("📂 Upload Documents")
    uploaded_file = st.file_uploader("Upload a PDF or TXT file", type=["pdf", "txt"])
    if st.button("Ingest Document", disabled=uploaded_file is None):
        with st.spinner("Ingesting..."):
            files = {"file": (uploaded_file.name, uploaded_file.getvalue())}
            resp = requests.post(f"{API_URL}/ingest", files=files)
            if resp.status_code == 200:
                st.success("Document ingested successfully!")
            else:
                st.error(f"Error: {resp.text}")

    st.divider()
    st.header("⚙️ Settings")
    source_filter = st.text_input("Filter by source file (optional)", value="")
    top_k = st.slider("Chunks to retrieve (top-k)", 1, 10, 5)

    st.divider()
    health = requests.get(f"{API_URL}/health").json()
    status = "🟢 Ready" if health.get("vectorstore_loaded") else "🔴 No documents loaded"
    st.caption(f"API Status: {status}")

# --- Chat Interface ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("📎 Sources"):
                for src in msg["sources"]:
                    st.markdown(
                        f"**{src['source']}** — page {src['page']} "
                        f"(score: {src['score']:.3f})\n\n"
                        f"> {src['snippet']}"
                    )
        if msg.get("metrics"):
            m = msg["metrics"]
            st.caption(
                f"⏱ Total: {m['total_time_s']}s | "
                f"Retrieval: {m['retrieval_time_s']}s | "
                f"LLM: {m['llm_time_s']}s | "
                f"Model: {m['model']}"
            )

# Chat input
if question := st.chat_input("Ask a question about your documents..."):
    # Show user message
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # Call API
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            payload = {
                "question": question,
                "source_filter": source_filter if source_filter else None,
            }
            resp = requests.post(f"{API_URL}/query", json=payload)

        if resp.status_code == 200:
            data = resp.json()
            st.markdown(data["answer"])

            # Sources expander
            with st.expander("📎 Sources"):
                for src in data["sources"]:
                    st.markdown(
                        f"**{src['source']}** — page {src['page']} "
                        f"(score: {src['score']:.3f})\n\n"
                        f"> {src['snippet']}"
                    )

            # Metrics
            st.caption(
                f"⏱ Total: {data['total_time_s']}s | "
                f"Retrieval: {data['retrieval_time_s']}s | "
                f"LLM: {data['llm_time_s']}s | "
                f"Model: {data['model']}"
            )

            # Thumbs feedback
            col1, col2, _ = st.columns([1, 1, 8])
            with col1:
                if st.button("👍", key=f"up_{len(st.session_state.messages)}"):
                    requests.post(f"{API_URL}/feedback", json={
                        "question": question, "answer": data["answer"], "rating": 1
                    })
                    st.toast("Thanks for the feedback!")
            with col2:
                if st.button("👎", key=f"down_{len(st.session_state.messages)}"):
                    requests.post(f"{API_URL}/feedback", json={
                        "question": question, "answer": data["answer"], "rating": -1
                    })
                    st.toast("Thanks for the feedback!")

            # Save to history
            st.session_state.messages.append({
                "role": "assistant",
                "content": data["answer"],
                "sources": data["sources"],
                "metrics": {
                    "total_time_s": data["total_time_s"],
                    "retrieval_time_s": data["retrieval_time_s"],
                    "llm_time_s": data["llm_time_s"],
                    "model": data["model"],
                },
            })
        else:
            try:
                err = resp.json().get("detail", "Unknown error")
            except Exception:
                err = resp.text or f"HTTP {resp.status_code}"
            st.error(f"Error: {err}")
