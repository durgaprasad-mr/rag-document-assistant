import os

import requests
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000").rstrip("/")
st.set_page_config(page_title="DocIntel", page_icon="📚", layout="wide")
# Light reference style: white/off-white ground, black bold headings,
# big rounded white cards with soft shadows, one blue accent.
st.markdown("""
<style>
.stApp {background:#f7f7f5;color:#111111}
h1,h2,h3 {color:#111111;font-weight:800;letter-spacing:-0.02em}
[data-testid="stSidebar"] {background:#ffffff;border-right:1px solid #e8e8e4}
[data-testid="stSidebar"] h1,[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] p,[data-testid="stSidebar"] label {color:#111111}
[data-testid="stMetric"] {background:#ffffff;border:1px solid #e8e8e4;
  border-radius:20px;padding:20px;box-shadow:0 2px 10px rgba(0,0,0,0.04)}
[data-testid="stMetricValue"] {color:#111111;font-weight:800}
[data-testid="stMetricLabel"] {color:#6b6b66}
[data-testid="stChatMessage"] {background:#ffffff;border:1px solid #e8e8e4;
  border-radius:20px;padding:16px;box-shadow:0 2px 10px rgba(0,0,0,0.04)}
[data-testid="stExpander"] {background:#ffffff;border:1px solid #e8e8e4;
  border-radius:20px}
.stButton>button,.stFormSubmitButton>button {background:#2563eb;color:#ffffff;
  border:none;border-radius:999px;font-weight:700;padding:0.5rem 1.2rem}
.stButton>button:hover,.stFormSubmitButton>button:hover {background:#1d4ed8;color:#ffffff}
.block-container {max-width:1100px;padding-top:2.5rem}
</style>
""", unsafe_allow_html=True)


def error_detail(exc: Exception) -> str:
    """Prefer the backend's plain-language detail (e.g. missing API key)."""
    response = getattr(exc, "response", None)
    if response is not None:
        try:
            detail = response.json().get("detail")
        except ValueError:
            detail = None
        if detail:
            return str(detail)
    return str(exc)

def end_session():
    st.session_state.pop("workspace_token", None)
    st.session_state.pop("messages", None)


if "workspace_token" not in st.session_state:
    st.title("DocIntel")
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
    st.title("DocIntel")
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
            st.error(f"Indexing failed: {error_detail(exc)}")
    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []

st.title("Overview")
st.caption("Ask questions over your PDFs — answers cite the document and page they came from.")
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
        st.error(f"Could not complete the analysis: {error_detail(exc)}")
