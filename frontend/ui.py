import os

import requests
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000").rstrip("/")
st.set_page_config(page_title="Document Intelligence", page_icon="📚", layout="wide")
st.markdown("""
<style>
.stApp {background:#f5f7fa;color:#20242b}
[data-testid="stSidebar"] {background:#202124;color:#fff}
[data-testid="stSidebar"] h1,[data-testid="stSidebar"] h2,[data-testid="stSidebar"] p {color:#fff}
[data-testid="stMetric"] {background:#e3edf9;border-radius:18px;padding:20px}
[data-testid="column"]:nth-child(2) [data-testid="stMetric"] {background:#e9e0f4}
[data-testid="column"]:nth-child(3) [data-testid="stMetric"] {background:#dcefe2}
[data-testid="stChatMessage"] {background:white;border-radius:18px;padding:16px}
.block-container {max-width:1200px;padding-top:2rem}
</style>
""", unsafe_allow_html=True)

if "messages" not in st.session_state:
    st.session_state.messages = []
if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = {}

with st.sidebar:
    st.title("Document Intelligence")
    st.caption("Workspace / Library")
    uploaded = st.file_uploader("Upload a PDF", type=["pdf"])
    if uploaded and st.button("Index document", use_container_width=True):
        try:
            with st.spinner("Extracting and indexing..."):
                response = requests.post(
                    f"{BACKEND_URL}/upload",
                    files={"file": (uploaded.name, uploaded.getvalue(), "application/pdf")},
                    timeout=120,
                )
                response.raise_for_status()
                result = response.json()
                st.session_state.indexed_files[result["filename"]] = result.get("chunks_indexed", 0)
                st.success("Document indexed")
        except (requests.RequestException, ValueError, KeyError) as exc:
            st.error(f"Indexing failed: {exc}")
    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []

st.title("Overview")
st.caption("Analyze documents and explore evidence-backed answers.")
a, b, c = st.columns(3)
a.metric("Documents indexed this session", len(st.session_state.indexed_files))
b.metric("Chunks indexed this session", sum(st.session_state.indexed_files.values()))
c.metric("Questions asked", sum(m["role"] == "user" for m in st.session_state.messages))

with st.expander("Document library", expanded=True):
    if st.session_state.indexed_files:
        st.dataframe([{"Document": name, "Chunks": count, "Status": "Indexed"} for name, count in st.session_state.indexed_files.items()], hide_index=True, use_container_width=True)
    else:
        st.info("Upload a PDF to populate your session library.")

st.subheader("Ask your documents")
def show_message(message):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Evidence and citations"):
                for source in message["sources"]:
                    st.write(f"{source['document']} — page {source['page']}")
                    st.caption(source["snippet"])

for message in st.session_state.messages:
    show_message(message)

if query := st.chat_input("Ask a question about your documents"):
    user_message = {"role": "user", "content": query}
    st.session_state.messages.append(user_message)
    show_message(user_message)
    try:
        with st.spinner("Retrieving and ranking evidence..."):
            response = requests.post(f"{BACKEND_URL}/ask", json={"query": query}, timeout=60)
            response.raise_for_status()
            result = response.json()
        message = {"role": "assistant", "content": result["answer"], "sources": result.get("sources", [])}
        st.session_state.messages.append(message)
        show_message(message)
    except (requests.RequestException, ValueError, KeyError) as exc:
        st.error(f"Could not complete the analysis: {exc}")
