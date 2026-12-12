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

def end_session():
    st.session_state.pop("workspace_token", None)
    st.session_state.pop("messages", None)


if "workspace_token" not in st.session_state:
    st.title("Document Intelligence")
    with st.form("workspace_sign_in"):
        token = st.text_input("Workspace access token", type="password")
        if st.form_submit_button("Open workspace"):
            try:
                response = requests.get(
                    f"{BACKEND_URL}/documents",
                    headers={"Authorization": f"Bearer {token.strip()}"},
                    timeout=20,
                )
                response.raise_for_status()
                st.session_state.workspace_token = token.strip()
                st.session_state.messages = []
                st.rerun()
            except requests.RequestException:
                st.error("Could not open the workspace. Check your token and backend settings.")
    st.stop()

headers = {"Authorization": f"Bearer {st.session_state.workspace_token}"}
try:
    response = requests.get(f"{BACKEND_URL}/documents", headers=headers, timeout=20)
    if response.status_code in (401, 503):
        end_session()
        st.rerun()
    response.raise_for_status()
    indexed_files = response.json()["documents"]
except (requests.RequestException, ValueError, KeyError):
    st.error("Could not load your document library.")
    st.stop()

with st.sidebar:
    st.title("Document Intelligence")
    st.caption("Workspace / Library")
    if st.button("Sign out", use_container_width=True):
        end_session()
        st.rerun()
    uploaded = st.file_uploader("Upload a PDF", type=["pdf"])
    if uploaded and st.button("Index document", use_container_width=True):
        try:
            with st.spinner("Extracting and indexing..."):
                response = requests.post(
                    f"{BACKEND_URL}/upload",
                    headers=headers,
                    files={"file": (uploaded.name, uploaded.getvalue(), "application/pdf")},
                    timeout=120,
                )
                response.raise_for_status()
                st.rerun()
        except (requests.RequestException, ValueError, KeyError) as exc:
            st.error(f"Indexing failed: {exc}")
    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []

st.title("Overview")
st.caption("Analyze documents and explore evidence-backed answers.")
a, b, c = st.columns(3)
a.metric("Documents in your workspace", len(indexed_files))
b.metric("Chunks in your workspace", sum(item["chunks_indexed"] for item in indexed_files))
c.metric("Questions asked", sum(m["role"] == "user" for m in st.session_state.messages))

with st.expander("Document library", expanded=True):
    if indexed_files:
        st.dataframe(
            [{"Document": item["filename"], "Chunks": item["chunks_indexed"]} for item in indexed_files],
            hide_index=True,
            use_container_width=True,
        )
        with st.form("delete_document"):
            documents = {item["document_id"]: item["filename"] for item in indexed_files}
            selection = st.selectbox(
                "Document to delete", list(documents), index=None,
                format_func=lambda key: f"{documents[key]} ({key[:8]})",
            )
            confirmed = st.checkbox("Permanently remove this document from my workspace")
            if st.form_submit_button("Delete document") and selection and confirmed:
                try:
                    response = requests.delete(
                        f"{BACKEND_URL}/documents/{selection}", headers=headers, timeout=20,
                    )
                    response.raise_for_status()
                    st.session_state.messages = []
                    st.rerun()
                except requests.RequestException:
                    st.error("Could not delete the document.")
    else:
        st.info("Upload a PDF to populate your workspace library.")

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
            response = requests.post(
                f"{BACKEND_URL}/ask", headers=headers, json={"query": query}, timeout=60,
            )
            response.raise_for_status()
            result = response.json()
        message = {"role": "assistant", "content": result["answer"], "sources": result.get("sources", [])}
        st.session_state.messages.append(message)
        show_message(message)
    except (requests.RequestException, ValueError, KeyError) as exc:
        st.error(f"Could not complete the analysis: {exc}")
