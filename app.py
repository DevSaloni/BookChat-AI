import os
import html
import json
import uuid
from pathlib import Path
import hashlib
import tempfile

import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate


# ==========================================
# 1. CONFIGURATION
# ==========================================

load_dotenv()

st.set_page_config(
    page_title="BookChat AI",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

DB_DIRECTORY = str(Path(__file__).resolve().parent / "chroma_db")
COLLECTION_NAME = "book_collection"
CHAT_HISTORY_PATH = Path(__file__).resolve().parent / "chat_history.json"


# ==========================================
# 2. DESIGN SYSTEM (CSS + ICONS + HELPERS)
# ==========================================

APP_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {
    --bg: #0C0F14;
    --sidebar: #11151D;
    --surface: #171D27;
    --elev: #1C2532;
    --accent: #7C9EFF;
    --accent2: #9B8AFB;
    --text: #F1F5F9;
    --muted: #94A3B8;
    --border: #273142;
    --ok: #86EFAC;
    --err: #FCA5A5;
}

/* ---------- Base ---------- */
.stApp, .stApp button, .stApp input, .stApp textarea {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}
.stApp { background: var(--bg); color: var(--text); }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stAppDeployButton"], .stAppDeployButton, [data-testid="stMainMenu"], #MainMenu, footer { display: none !important; }
.block-container { max-width: 820px; padding: 2.2rem 1.5rem 9rem; }
h1, h2, h3, h4 { color: var(--text); letter-spacing: -0.02em; }
p, li, label { color: var(--text); }
hr { border-color: var(--border) !important; margin: 0.9rem 0 !important; }
::-webkit-scrollbar { width: 8px; height: 8px; }
::-webkit-scrollbar-thumb { background: #2A3547; border-radius: 8px; }
::-webkit-scrollbar-track { background: transparent; }

/* ---------- Buttons: always full width of their container ---------- */
[class*="st-key-"], .stElementContainer:has(.stButton), .element-container:has(.stButton), [data-testid="stButton"], .stButton {
    width: 100% !important; max-width: 100% !important;
}
.stButton > button {
    width: 100%; min-height: 40px; border-radius: 10px; border: 1px solid var(--border); background: var(--surface);
    color: var(--text); font-weight: 500; font-size: 14px; padding: 0.55rem 0.85rem; transition: all 0.15s ease;
}
.stButton > button p { color: inherit; }
.stButton > button:hover { border-color: var(--accent); background: var(--elev); color: var(--text); }
.stButton > button:focus:not(:active) { border-color: var(--accent); color: var(--text); box-shadow: 0 0 0 3px rgba(124, 158, 255, 0.18); }
.stButton > button:disabled { opacity: 0.45; cursor: not-allowed; }

[class*="st-key-new_chat"] button, [class*="st-key-process_btn"] button {
    background: var(--accent); border-color: var(--accent); color: #0B1020; font-weight: 600;
}
[class*="st-key-new_chat"] button:hover, [class*="st-key-process_btn"] button:hover {
    background: #93B0FF; border-color: #93B0FF; color: #0B1020;
}
[class*="st-key-process_btn"] button:disabled, [class*="st-key-process_btn"] button:disabled:hover {
    background: var(--elev); border-color: var(--border); color: var(--muted);
}

[class*="st-key-nav_"] button, [class*="st-key-hist_"] button, [class*="st-key-clear_chat"] button {
    background: transparent; border-color: transparent; color: #C4CEDD; justify-content: flex-start; font-weight: 450;
}
[class*="st-key-nav_"] button:hover, [class*="st-key-hist_"] button:hover { background: var(--surface); border-color: transparent; color: var(--text); }
[class*="st-key-nav_"][class*="_active"] button, [class*="st-key-hist_"][class*="_active"] button {
    background: var(--elev); color: var(--text); border-color: var(--border);
}
[class*="st-key-hist_"] button { font-size: 13.5px; padding: 0 0.8rem; min-height: 38px; }
[class*="st-key-nav_"] button { padding: 0 0.8rem; min-height: 40px; }
[class*="st-key-hist_"] button > div, [class*="st-key-hist_"] [data-testid="stMarkdownContainer"] { min-width: 0; flex: 1; text-align: left; }
[class*="st-key-hist_"] button p { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; text-align: left; }
[class*="st-key-clear_chat"] button { color: var(--muted); }
[class*="st-key-clear_chat"] button:hover { background: rgba(252, 165, 165, 0.08); border-color: transparent; color: var(--err); }

[class*="st-key-sugg_"] button {
    min-height: 76px; padding: 0.9rem 1rem; border-radius: 14px;
    border-color: #303B50; background: linear-gradient(145deg, #1B2331, #151A24);
    flex-direction: row; align-items: center; justify-content: flex-start; gap: 0.75rem;
    text-align: left; font-weight: 500; cursor: pointer;
    transition: background 0.18s ease, border-color 0.18s ease, transform 0.18s ease, box-shadow 0.18s ease;
}
[class*="st-key-sugg_"] button [data-testid="stIconMaterial"] {
    padding: 7px; border-radius: 10px; background: rgba(124, 158, 255, 0.12); color: var(--accent); flex: none;
}
[class*="st-key-sugg_"] button [data-testid="stMarkdownContainer"] { min-width: 0; text-align: left; }
[class*="st-key-sugg_"] button p { margin: 0; text-align: left; line-height: 1.4; white-space: normal; color: var(--text); font-size: 13.5px; }
[class*="st-key-sugg_"] button:hover:not(:disabled) {
    transform: translateY(-2px); border-color: var(--accent); background: linear-gradient(145deg, #222D40, #171E2A);
    box-shadow: 0 8px 24px rgba(8, 12, 20, 0.24);
}
[class*="st-key-sugg_"] button:active:not(:disabled) { transform: scale(0.985); }
[class*="st-key-sugg_"] button:focus-visible { outline: 2px solid var(--accent); outline-offset: 3px; }

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"] { background: var(--sidebar); border-right: 1px solid var(--border); }
[data-testid="stSidebarHeader"] { min-height: 2.4rem; padding: 0.6rem 0.8rem 0; margin-bottom: -0.6rem; }
[data-testid="stSidebarUserContent"] { padding: 0.5rem 1rem 1.5rem; }
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: 0.45rem; }
@media (min-width: 992px) {
    [data-testid="stSidebar"][aria-expanded="true"] { min-width: 292px; max-width: 292px; }
}
.brand { display: flex; align-items: center; gap: 0.7rem; margin: 0.3rem 0 1.3rem 0.35rem; }
.brand-mark {
    width: 38px; height: 38px; border-radius: 11px; display: grid; place-items: center; flex: none;
    color: #0B1020; background: linear-gradient(135deg, var(--accent), var(--accent2));
    box-shadow: 0 6px 18px rgba(124, 158, 255, 0.25);
}
.brand-name { font-weight: 700; font-size: 17px; letter-spacing: -0.02em; color: var(--text); line-height: 1.1; }
.brand-tag { font-size: 11.5px; color: var(--muted); margin-top: 3px; line-height: 1.35; }
.side-label { font-size: 12px; font-weight: 600; color: #7B8AA3; text-transform: none; margin: 2rem 0 0.6rem 0.65rem; }
.side-book { display: flex; align-items: center; gap: 0.6rem; padding: 0.45rem 0.8rem; border-radius: 9px; font-size: 13px; color: var(--text); }
.side-book:hover { background: var(--surface); }
.side-book svg { color: var(--accent); flex: none; }
.side-book span { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.side-more { font-size: 12px; color: var(--muted); padding: 0.25rem 0.8rem; }
.side-empty { font-size: 12.5px; color: var(--muted); line-height: 1.55; padding: 0.1rem 0.8rem; }
.side-foot { font-size: 11.5px; color: #64748B; line-height: 1.5; padding: 0.4rem 0.8rem 0; }

/* ---------- File uploader ---------- */
[data-testid="stFileUploaderDropzone"] {
    background: var(--surface); border: 1.5px dashed #34425A; border-radius: 14px; padding: 1rem; transition: all 0.15s ease;
}
[data-testid="stFileUploaderDropzone"]:hover { border-color: var(--accent); background: var(--elev); }
[data-testid="stFileUploaderDropzone"] small, [data-testid="stFileUploaderDropzoneInstructions"] span { color: var(--muted); font-size: 12px; }
[data-testid="stFileUploaderDropzone"] button { background: var(--elev); border: 1px solid var(--border); color: var(--text); border-radius: 9px; }
[data-testid="stFileUploaderDropzone"] button:hover { border-color: var(--accent); color: var(--text); }
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] { flex-direction: column; align-items: stretch; gap: 0.6rem; }
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button { width: 100%; }
[data-testid="stFileUploaderFile"] {
    background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 0.35rem 0.6rem; margin-top: 0.4rem;
}
[data-testid="stFileUploaderFileName"] { color: var(--text); font-size: 13px; }
.file-summary { font-size: 12px; color: var(--muted); margin: 0.4rem 0 0.2rem 0.15rem; }

/* ---------- Progress, status, expander ---------- */
.stProgress div[data-baseweb="progress-bar"] > div { background: var(--elev); }
.stProgress div[data-baseweb="progress-bar"] > div > div { background: var(--accent); }
[data-testid="stExpander"] details, [data-testid="stStatus"] { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; }

/* ---------- Callouts ---------- */
.callout {
    display: flex; gap: 0.65rem; align-items: flex-start; border-radius: 12px; padding: 0.7rem 0.85rem; font-size: 13px;
    margin-bottom: 0.4rem; border: 1px solid var(--border); background: var(--surface); color: var(--text); line-height: 1.45;
}
.callout svg { flex: none; margin-top: 1px; }
.callout.ok svg { color: var(--ok); }
.callout.info svg { color: var(--accent); }
.callout.err svg { color: var(--err); }
.callout small { display: block; color: var(--muted); margin-top: 0.1rem; word-break: break-word; }

/* ---------- Welcome ---------- */
.hero { text-align: center; padding: 2.6rem 0 1.2rem; }
.hero-books { position: relative; height: 100px; width: 150px; margin: 0 auto 1.5rem; }
.hero-tile {
    position: absolute; top: 10px; width: 74px; height: 82px; border-radius: 18px; display: grid; place-items: center;
    border: 1px solid var(--border); background: var(--surface); color: var(--muted);
}
.hero-tile.l { left: 0; transform: rotate(-12deg); }
.hero-tile.r { right: 0; transform: rotate(12deg); }
.hero-tile.c {
    left: 38px; top: 0; z-index: 2; width: 76px; height: 92px; border: none; color: #0B1020;
    background: linear-gradient(145deg, var(--accent), var(--accent2)); box-shadow: 0 14px 40px rgba(124, 158, 255, 0.28);
}
.hero-title { font-size: 38px; font-weight: 700; letter-spacing: -0.035em; line-height: 1.12; margin-bottom: 0.6rem; color: var(--text); }
.hero-sub { color: var(--muted); font-size: 16px; max-width: 480px; margin: 0 auto; line-height: 1.55; }
.hero-chip {
    display: inline-flex; align-items: center; gap: 0.4rem; margin-top: 1.1rem; font-size: 12.5px; color: var(--ok);
    background: rgba(134, 239, 172, 0.08); border: 1px solid rgba(134, 239, 172, 0.22); border-radius: 999px; padding: 0.25rem 0.75rem;
}
.hero-note { text-align: center; font-size: 12.5px; color: var(--muted); margin-top: 0.8rem; line-height: 1.5; }
.section-label { text-align: center; font-size: 13px; font-weight: 600; color: #A3B4D0; text-transform: none; margin: 1.8rem 0 0.25rem; }
.section-hint { text-align: center; font-size: 12px; color: #74839B; margin: 0 0 0.9rem; }
.steps { display: grid; grid-template-columns: repeat(3, 1fr); gap: 0.8rem; margin: 1.6rem 0 0.2rem; }
.step { background: var(--surface); border: 1px solid var(--border); border-radius: 14px; padding: 1rem; }
.step-ico { width: 32px; height: 32px; border-radius: 9px; display: grid; place-items: center; background: var(--elev); color: var(--accent); margin-bottom: 0.7rem; }
.step-title { font-weight: 600; font-size: 14px; color: var(--text); margin-bottom: 0.2rem; }
.step-text { font-size: 13px; color: var(--muted); line-height: 1.5; }

/* ---------- Chat ---------- */
[data-testid="stBottom"], [data-testid="stBottom"] > div, [data-testid="stBottomBlockContainer"] { background: var(--bg); }
[data-testid="stBottomBlockContainer"] { max-width: 820px !important; padding-left: 1.5rem !important; padding-right: 1.5rem !important; margin: 0 auto; }
[data-testid="stChatInput"] {
    background: var(--surface); border: 1px solid var(--border); border-radius: 16px; box-shadow: 0 8px 28px rgba(0, 0, 0, 0.3);
}
[data-testid="stChatInput"] div { background: transparent !important; border-color: transparent !important; box-shadow: none !important; }
[data-testid="stChatInput"] textarea { background: transparent; color: var(--text); outline: none !important; box-shadow: none !important; }
[data-testid="stChatInput"] textarea::placeholder { color: #64748B; }
[data-testid="stChatInput"]:focus-within { border-color: var(--accent); box-shadow: 0 0 0 3px rgba(124, 158, 255, 0.14), 0 8px 28px rgba(0, 0, 0, 0.3); }
[data-testid="stChatInputSubmitButton"] { background: var(--accent); color: #0B1020; border-radius: 12px; }

[data-testid="stChatMessage"] { width: 100%; background: transparent; border: none; padding: 0.6rem 0; gap: 0.9rem; }
[data-testid="stChatMessageContent"] { flex: 1 1 auto; min-width: 0; }
.user-row { display: flex; justify-content: flex-end; width: 100%; margin: 1.6rem 0 0.7rem; }
.user-bubble {
    max-width: 78%; background: var(--elev); border: 1px solid var(--border); border-radius: 18px 18px 6px 18px;
    padding: 0.7rem 1.1rem; font-size: 15.5px; line-height: 1.6; color: var(--text); word-break: break-word;
}
[data-testid="stChatMessageAvatarAssistant"] {
    background: linear-gradient(135deg, var(--accent), var(--accent2)); color: #0B1020; border-radius: 10px;
}
[data-testid="stChatMessageContent"] p, [data-testid="stChatMessageContent"] li { font-size: 15.5px; line-height: 1.75; }
[data-testid="stChatMessageContent"] code { background: var(--elev); color: #C7D2FE; border-radius: 6px; padding: 0.1rem 0.35rem; }
[data-testid="stChatMessageContent"] pre { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; }

/* ---------- Sources ---------- */
.src-block { margin-top: 1rem; padding-top: 0.85rem; border-top: 1px solid var(--border); }
.src-label { display: flex; align-items: center; gap: 0.4rem; font-size: 12px; font-weight: 600; color: var(--muted); margin-bottom: 0.55rem; }
.src-chips { display: flex; flex-wrap: wrap; gap: 0.45rem; }
.src-chip {
    display: inline-flex; align-items: center; gap: 0.5rem; max-width: 100%; background: var(--surface);
    border: 1px solid var(--border); border-radius: 10px; padding: 0.4rem 0.7rem; font-size: 12.5px; color: var(--text);
}
.src-chip svg { color: var(--accent); flex: none; }
.src-name { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; max-width: 240px; }
.src-page { color: var(--muted); padding-left: 0.5rem; border-left: 1px solid var(--border); }

/* ---------- Library ---------- */
.view-title { font-size: 24px; font-weight: 700; letter-spacing: -0.025em; color: var(--text); }
.view-sub { font-size: 13.5px; color: var(--muted); margin-top: 0.2rem; }
.lib-card { background: var(--surface); border: 1px solid var(--border); border-radius: 16px; overflow: hidden; margin-bottom: 1rem; transition: border-color 0.15s ease, transform 0.15s ease; }
.lib-card:hover { border-color: #3A4A63; transform: translateY(-2px); }
.lib-cover { height: 140px; position: relative; padding: 1rem 1rem 1rem 1.5rem; display: flex; align-items: flex-end; }
.lib-cover::before { content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 10px; background: rgba(0, 0, 0, 0.22); }
.lib-cover svg { position: absolute; top: 0.9rem; right: 0.9rem; color: rgba(11, 16, 32, 0.7); }
.lib-cover-title {
    display: -webkit-box; -webkit-line-clamp: 3; -webkit-box-orient: vertical; overflow: hidden;
    font-weight: 700; font-size: 15px; line-height: 1.3; color: #0B1020; letter-spacing: -0.01em;
}
.lib-body { padding: 0.9rem 1rem 1rem; }
.lib-name { font-weight: 600; font-size: 14px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; color: var(--text); }
.lib-meta { font-size: 12px; color: var(--muted); margin-top: 0.25rem; }
.pill {
    display: inline-flex; align-items: center; gap: 0.35rem; font-size: 11.5px; font-weight: 600; color: var(--ok);
    background: rgba(134, 239, 172, 0.08); border: 1px solid rgba(134, 239, 172, 0.22); border-radius: 999px;
    padding: 0.15rem 0.6rem; margin-top: 0.65rem;
}
.empty-lib { text-align: center; padding: 3rem 1rem 1.5rem; }
.empty-lib .hero-tile { position: relative; margin: 0 auto 1.1rem; top: 0; width: 64px; height: 72px; background: var(--surface); }
.empty-lib-title { font-size: 20px; font-weight: 600; color: var(--text); margin-bottom: 0.35rem; }
.empty-lib-sub { font-size: 14px; color: var(--muted); max-width: 420px; margin: 0 auto 1.2rem; line-height: 1.55; }

/* ---------- Responsive ---------- */
@media (max-width: 768px) {
    .block-container { padding: 1.2rem 1rem 9rem; }
    .hero-title { font-size: 28px; }
    .hero-sub { font-size: 15px; }
    .steps { grid-template-columns: 1fr; }
    .user-bubble { max-width: 92%; }
    .src-name { max-width: 170px; }
}
</style>
"""

ICON_PATHS = {
    "book": '<path d="M2 3h6a4 4 0 0 1 4 4v14a3 3 0 0 0-3-3H2z"/><path d="M22 3h-6a4 4 0 0 0-4 4v14a3 3 0 0 1 3-3h7z"/>',
    "file": '<path d="M14.5 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7.5z"/><path d="M14 2v6h6"/><path d="M8 13h8"/><path d="M8 17h5"/>',
    "upload": '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><path d="M17 8l-5-5-5 5"/><path d="M12 3v12"/>',
    "layers": '<path d="M12 2 2 7l10 5 10-5-10-5z"/><path d="M2 17l10 5 10-5"/><path d="M2 12l10 5 10-5"/>',
    "chat": '<path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>',
    "check": '<path d="M20 6 9 17l-5-5"/>',
    "info": '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/>',
    "alert": '<circle cx="12" cy="12" r="10"/><path d="M12 8v4"/><path d="M12 16h.01"/>',
}


def icon(name, size=18):
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" '
        f'stroke-linecap="round" stroke-linejoin="round">{ICON_PATHS[name]}</svg>'
    )


def ui(markup):
    """Render HTML safely: collapse whitespace so Markdown never treats
    indented lines as code blocks."""
    compact = " ".join(line.strip() for line in markup.strip().splitlines())
    st.markdown(compact, unsafe_allow_html=True)


def format_size(num_bytes):
    size = float(num_bytes)
    for unit in ["B", "KB", "MB", "GB"]:
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024


ui(APP_CSS)


# ==========================================
# 3. LOAD MODELS
# ==========================================

@st.cache_resource
def load_embedding_model():

    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


@st.cache_resource
def load_vectorstore():

    embeddings = load_embedding_model()

    return Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=DB_DIRECTORY,
        embedding_function=embeddings
    )


@st.cache_resource
def load_llm():

    return ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        temperature=0.3
    )


embedding_model = load_embedding_model()
vectorstore = load_vectorstore()
llm = load_llm()


# ==========================================
# 4. TEXT SPLITTER
# ==========================================

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=100
)


# ==========================================
# 5. PDF UPLOAD AND PROCESSING
# ==========================================

def process_pdf(uploaded_file, on_step=None):
    # `on_step` is an optional UI callback used only to report real progress
    # (read / extract / split / embed / save). It does not alter the logic.

    def notify(stage):
        if on_step:
            on_step(stage)

    notify("read")

    file_bytes = uploaded_file.getvalue()

    # Generate unique hash for uploaded book
    file_hash = hashlib.sha256(file_bytes).hexdigest()

    # Save uploaded PDF temporarily
    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".pdf"
    ) as temp_file:

        temp_file.write(file_bytes)
        temp_path = temp_file.name

    try:

        # Load PDF
        notify("extract")
        loader = PyPDFLoader(temp_path)
        documents = loader.load()

        if not documents:
            raise ValueError("No readable pages found in PDF.")

        # Split PDF into chunks
        notify("split")
        chunks = splitter.split_documents(documents)

        if not chunks:
            raise ValueError("No text chunks found in PDF.")

        # Add metadata
        for chunk in chunks:

            chunk.metadata["source"] = uploaded_file.name
            chunk.metadata["book_id"] = file_hash

        # Create stable IDs to prevent duplicate uploads
        ids = [
            f"{file_hash}_{i}"
            for i in range(len(chunks))
        ]

        # Check whether this book is already stored
        existing = vectorstore.get(ids=ids)

        if existing["ids"]:
            return "already_exists", len(chunks)

        # Generate embeddings and store in Chroma
        notify("embed")
        vectorstore.add_documents(
            documents=chunks,
            ids=ids
        )
        notify("save")

        return "success", len(chunks)

    finally:

        if os.path.exists(temp_path):
            os.remove(temp_path)


# ==========================================
# 6. GET UPLOADED BOOKS
# ==========================================

def get_uploaded_books():

    data = vectorstore.get(
        include=["metadatas"]
    )

    books = {}

    for metadata in data["metadatas"]:

        if metadata:

            name = metadata.get("source", "Unknown")

            books[name] = True

    return list(books.keys())


def get_library_details():
    # Read-only view over the same ChromaDB metadata: chunks and page count per book.

    data = vectorstore.get(
        include=["metadatas"]
    )

    details = {}

    for metadata in data["metadatas"]:

        if metadata:

            name = metadata.get("source", "Unknown")

            entry = details.setdefault(
                name, {"name": name, "chunks": 0, "pages": 0}
            )

            entry["chunks"] += 1

            page = metadata.get("page")

            if isinstance(page, int):
                entry["pages"] = max(entry["pages"], page + 1)

    return list(details.values())


# ==========================================
# 7. RETRIEVAL AND RESPONSE
# ==========================================

NOT_FOUND_MESSAGE = "I could not find the answer in the available books."

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            f"""
            You are BookChat AI, a helpful book assistant.

            Answer questions using ONLY the provided context.

            If the answer is not available in the context,
            respond exactly with:

            {NOT_FOUND_MESSAGE}

            Give clear and simple explanations.
            """
        ),

        (
            "human",
            """
            Context:
            {context}

            Question:
            {question}
            """
        )
    ]
)


def extract_text(content):
    # Gemini 3.x can return a list of content blocks instead of a plain string.
    # Keep only the text so the answer renders as normal Markdown.

    if isinstance(content, str):
        return content

    if isinstance(content, list):

        parts = []

        for block in content:

            if isinstance(block, str):
                parts.append(block)

            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))

        return "".join(parts)

    return str(content)


def generate_answer(question, reference_book=None):

    search_kwargs = {
        "k": 4,
        "fetch_k": 10,
        "lambda_mult": 0.5
    }

    if reference_book:
        search_kwargs["filter"] = {"source": reference_book}

    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs=search_kwargs
    )

    # Retrieve relevant chunks
    docs = retriever.invoke(question)

    if not docs:
        return NOT_FOUND_MESSAGE, []

    # Combine retrieved context
    context = "\n\n".join(
        doc.page_content for doc in docs
    )

    # Generate prompt
    final_prompt = prompt.invoke({
        "context": context,
        "question": question
    })

    # Generate response
    response = llm.invoke(final_prompt)

    return extract_text(response.content), docs


def has_other_book_matches(question, reference_book, books):

    other_books = [book for book in books if book != reference_book]

    if not other_books:
        return False

    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 4,
            "fetch_k": 10,
            "lambda_mult": 0.5,
            "filter": {"source": {"$in": other_books}}
        }
    )

    return bool(retriever.invoke(question))


def build_sources(docs):
    # Same name/page logic as before (page is 1-based, taken from real metadata).
    # Identical book + page pairs are kept once.

    sources = []
    seen = set()

    for doc in docs:

        page = doc.metadata.get("page")

        source = {
            "name": doc.metadata.get("source", "Unknown"),
            "page": page + 1 if isinstance(page, int) else "Unknown"
        }

        key = (source["name"], source["page"])

        if key in seen:
            continue

        seen.add(key)
        sources.append(source)

    return sources


# ==========================================
# 8. SESSION STATE (CHAT HISTORY)
# ==========================================

def load_chat_history():

    try:
        with CHAT_HISTORY_PATH.open("r", encoding="utf-8") as history_file:
            data = json.load(history_file)
    except FileNotFoundError:
        return {"chats": {}, "chat_order": [], "active_chat": None}
    except (OSError, ValueError) as error:
        raise ValueError(f"Could not read saved chats: {error}") from error

    if (
        not isinstance(data, dict)
        or not isinstance(data.get("chats"), dict)
        or not isinstance(data.get("chat_order"), list)
    ):
        raise ValueError("The saved chat file has an invalid structure.")

    chats = data["chats"]

    for chat_id, chat in chats.items():
        if (
            not isinstance(chat_id, str)
            or not isinstance(chat, dict)
            or not isinstance(chat.get("title"), str)
            or not isinstance(chat.get("messages"), list)
        ):
            raise ValueError("The saved chat file contains an invalid chat.")

        for message in chat["messages"]:
            if (
                not isinstance(message, dict)
                or message.get("role") not in {"user", "assistant"}
                or not isinstance(message.get("content"), str)
                or not isinstance(message.get("sources", []), list)
            ):
                raise ValueError("The saved chat file contains an invalid message.")

        if chat.get("reference_book") is not None and not isinstance(chat["reference_book"], str):
            raise ValueError("The saved chat file contains an invalid book selection.")

    chat_order = list(dict.fromkeys(
        chat_id for chat_id in data["chat_order"]
        if isinstance(chat_id, str) and chat_id in chats
    ))
    chat_order.extend(chat_id for chat_id in chats if chat_id not in chat_order)
    active_chat = data.get("active_chat")

    if active_chat is not None and not isinstance(active_chat, str):
        raise ValueError("The saved chat file contains an invalid active chat.")

    if active_chat not in chats:
        active_chat = chat_order[0] if chat_order else None

    return {
        "chats": chats,
        "chat_order": chat_order,
        "active_chat": active_chat
    }


def save_chat_history():

    if st.session_state.get("chat_history_load_failed"):
        return

    history = {
        "chats": st.session_state.chats,
        "chat_order": st.session_state.chat_order,
        "active_chat": st.session_state.active_chat
    }
    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=CHAT_HISTORY_PATH.parent,
            prefix=".chat_history_",
            suffix=".tmp",
            delete=False
        ) as history_file:
            temp_path = history_file.name
            json.dump(history, history_file, ensure_ascii=False, indent=2)

        os.replace(temp_path, CHAT_HISTORY_PATH)
    except (OSError, TypeError, ValueError) as error:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
        st.error(f"Could not save chat history: {error}")


def create_chat():

    chat_id = uuid.uuid4().hex[:8]

    st.session_state.chats[chat_id] = {
        "title": "New chat",
        "messages": [],
        "reference_book": None
    }
    st.session_state.chat_order.insert(0, chat_id)
    st.session_state.active_chat = chat_id


if "chats" not in st.session_state:
    try:
        saved_history = load_chat_history()
        history_load_failed = False
    except ValueError as error:
        st.error(f"Could not restore saved chats. {error} Saving is paused to protect the existing history file.")
        saved_history = {"chats": {}, "chat_order": [], "active_chat": None}
        history_load_failed = True

    st.session_state.chats = saved_history["chats"]
    st.session_state.chat_order = saved_history["chat_order"]
    st.session_state.active_chat = saved_history["active_chat"]
    st.session_state.chat_history_load_failed = history_load_failed

if st.session_state.active_chat not in st.session_state.chats:
    create_chat()

for state_key, state_value in {
    "view": "chat",
    "uploader_nonce": 0,
    "process_log": [],
    "pending_question": None,
}.items():
    if state_key not in st.session_state:
        st.session_state[state_key] = state_value


def current_chat():
    return st.session_state.chats[st.session_state.active_chat]


def current_messages():
    return current_chat()["messages"]


def short_title(text, limit=32):
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit - 1].rstrip() + "…"


def on_new_chat():
    if current_messages():
        create_chat()
    st.session_state.view = "chat"


def on_open_chat(chat_id):
    st.session_state.active_chat = chat_id
    st.session_state.view = "chat"


def on_open_library():
    st.session_state.view = "library"


def on_clear_chat():
    chat = current_chat()
    chat["messages"] = []
    chat["title"] = "New chat"


def set_pending(text):
    st.session_state.pending_question = text


# ==========================================
# 9. UPLOAD + PROCESSING UI
# ==========================================

STAGES = {
    "read": ("Reading PDF", 0.05),
    "extract": ("Extracting content", 0.15),
    "split": ("Splitting documents into chunks", 0.35),
    "embed": ("Generating embeddings", 0.45),
    "save": ("Saving knowledge to ChromaDB", 0.95),
}


def run_processing(files):

    results = []
    total = len(files)

    with st.status("Indexing your books", expanded=True) as status:

        bar = st.progress(0.0, text="Starting...")

        for index, uploaded_file in enumerate(files):

            st.markdown(f"**{uploaded_file.name}**")

            def on_step(stage, index=index, uploaded_file=uploaded_file):
                label, fraction = STAGES[stage]
                st.markdown(f"&nbsp;&nbsp;• {label}...")
                bar.progress(
                    min((index + fraction) / total, 1.0),
                    text=f"{uploaded_file.name}: {label}"
                )

            try:

                result_status, count = process_pdf(uploaded_file, on_step=on_step)

                results.append(
                    {"status": result_status, "name": uploaded_file.name, "count": count}
                )

            except Exception as error:

                results.append(
                    {"status": "error", "name": uploaded_file.name, "error": str(error)}
                )

            bar.progress(
                (index + 1) / total,
                text=f"{index + 1} of {total} processed"
            )

        status.update(label="Processing complete", state="complete", expanded=False)

    return results


def render_process_log():

    log = st.session_state.process_log

    if not log:
        return

    for item in log:

        name = html.escape(item["name"])

        if item["status"] == "success":
            ui(
                f'<div class="callout ok">{icon("check", 16)}<div>{name}'
                f'<small>{item["count"]} chunks stored. Ready to chat.</small></div></div>'
            )

        elif item["status"] == "already_exists":
            ui(
                f'<div class="callout info">{icon("info", 16)}<div>{name}'
                f'<small>This book is already in your library.</small></div></div>'
            )

        else:
            ui(
                f'<div class="callout err">{icon("alert", 16)}<div>Could not process {name}'
                f'<small>{html.escape(item.get("error", "Unknown error"))}</small></div></div>'
            )

    st.session_state.process_log = []


def upload_block(prefix):

    render_process_log()

    files = st.file_uploader(
        "Choose PDF books",
        type=["pdf"],
        accept_multiple_files=True,
        key=f"{prefix}_uploader_{st.session_state.uploader_nonce}",
        label_visibility="collapsed"
    )

    if files:

        total_size = format_size(sum(f.size for f in files))
        noun = "file" if len(files) == 1 else "files"

        ui(f'<div class="file-summary">{len(files)} {noun} selected, {total_size} total</div>')

    clicked = st.button(
        "Process Books",
        key=f"process_btn_{prefix}",
        icon=":material/bolt:",
        disabled=not files
    )

    if clicked and files:

        st.session_state.process_log = run_processing(files)
        st.session_state.uploader_nonce += 1
        st.rerun()


# ==========================================
# 10. SIDEBAR
# ==========================================

def render_sidebar(books, main_has_uploader):

    with st.sidebar:

        ui(
            f'<div class="brand"><div class="brand-mark">{icon("book", 20)}</div>'
            f'<div class="brand-name">BookChat AI</div></div>'
        )

        st.button("New Chat", key="new_chat", icon=":material/add:", on_click=on_new_chat)

        st.button(
            "My Library",
            key=f"nav_library_{'active' if st.session_state.view == 'library' else 'idle'}",
            icon=":material/local_library:",
            on_click=on_open_library
        )

        # ----- Chat history -----
        ui('<div class="side-label">Recent chats</div>')

        history = [
            chat_id for chat_id in st.session_state.chat_order
            if st.session_state.chats[chat_id]["messages"]
        ]

        if history:

            for chat_id in history[:8]:

                is_active = (
                    chat_id == st.session_state.active_chat
                    and st.session_state.view == "chat"
                )

                st.button(
                    st.session_state.chats[chat_id]["title"],
                    key=f"hist_{chat_id}_{'active' if is_active else 'idle'}",
                    on_click=on_open_chat,
                    args=(chat_id,)
                )

        else:

            ui('<div class="side-empty">Your conversations will appear here.</div>')

        # ----- Upload -----
        ui('<div class="side-label">Add books</div>')

        if main_has_uploader:
            ui('<div class="side-empty">Use the upload area on the main screen to add your first PDF.</div>')
        else:
            upload_block("side")

        # ----- Uploaded books -----
        if books:

            ui('<div class="side-label">Your books</div>')

            for book in books[:4]:
                ui(f'<div class="side-book">{icon("file", 16)}<span>{html.escape(book)}</span></div>')

            if len(books) > 4:
                ui(f'<div class="side-more">+{len(books) - 4} more in My Library</div>')

        st.divider()

        st.button("Clear Chat", key="clear_chat", icon=":material/delete:", on_click=on_clear_chat)

        ui('<div class="side-foot">Your knowledge. Your books. One conversation.</div>')


# ==========================================
# 11. SOURCES
# ==========================================

def page_sort_key(page):
    return (0, page) if isinstance(page, int) else (1, 0)


def render_sources(sources):

    if not sources:
        return

    grouped = {}

    for source in sources:
        grouped.setdefault(source["name"], []).append(source["page"])

    chips = ""

    for name, pages in grouped.items():

        pages = sorted(pages, key=page_sort_key)
        label = "Page" if len(pages) == 1 else "Pages"

        chips += (
            f'<div class="src-chip">{icon("file", 15)}'
            f'<span class="src-name">{html.escape(str(name))}</span>'
            f'<span class="src-page">{label} {", ".join(str(p) for p in pages)}</span></div>'
        )

    ui(
        f'<div class="src-block"><div class="src-label">{icon("book", 14)} Sources</div>'
        f'<div class="src-chips">{chips}</div></div>'
    )


# ==========================================
# 12. WELCOME / EMPTY STATE
# ==========================================

SUGGESTIONS = [
    ("Summarize a book", "Summarize my uploaded book.", ":material/summarize:"),
    ("Explain key ideas", "Explain the most important concepts.", ":material/lightbulb:"),
    ("Search all books", "Find answers across my uploaded books.", ":material/travel_explore:"),
]


def render_welcome(books, show_upload):

    chip = ""

    if books:
        noun = "book" if len(books) == 1 else "books"
        chip = f'<div class="hero-chip">{icon("check", 13)} {len(books)} {noun} indexed and ready</div>'

    ui(
        f'<div class="hero"><div class="hero-books">'
        f'<div class="hero-tile l">{icon("file", 26)}</div>'
        f'<div class="hero-tile r">{icon("layers", 26)}</div>'
        f'<div class="hero-tile c">{icon("book", 34)}</div></div>'
        f'<div class="hero-title">Your books, ready to talk.</div>'
        f'<div class="hero-sub">Upload your PDFs and explore their knowledge with AI.</div>{chip}</div>'
    )

    if show_upload:

        _, middle, _ = st.columns([1, 3, 1])

        with middle:
            upload_block("hero")
            ui('<div class="hero-note">Supported format: PDF. Upload several books at once. Text-based PDFs work best.</div>')

        ui(
            f'<div class="steps">'
            f'<div class="step"><div class="step-ico">{icon("upload", 17)}</div>'
            f'<div class="step-title">Upload your books</div>'
            f'<div class="step-text">Add one or more PDFs and select Process Books.</div></div>'
            f'<div class="step"><div class="step-ico">{icon("layers", 17)}</div>'
            f'<div class="step-title">We index them</div>'
            f'<div class="step-text">Each book is split into passages and stored as embeddings in ChromaDB.</div></div>'
            f'<div class="step"><div class="step-ico">{icon("chat", 17)}</div>'
            f'<div class="step-title">Ask anything</div>'
            f'<div class="step-text">Gemini answers from the most relevant passages and shows book and page sources.</div></div>'
            f'</div>'
        )

    ui('<div class="section-label">Try asking</div>')
    ui('<div class="section-hint">Choose a prompt to start a conversation.</div>')

    columns = st.columns(3)

    for index, (column, (label, prompt, material_icon)) in enumerate(zip(columns, SUGGESTIONS)):

        with column:
            st.button(
                label,
                key=f"sugg_{index}",
                icon=material_icon,
                help=prompt,
                disabled=not books,
                on_click=set_pending,
                args=(prompt,)
            )

    if not books:
        ui('<div class="hero-note">Suggestions unlock once a book is indexed.</div>')


# ==========================================
# 13. CHAT VIEW
# ==========================================

def render_user_message(text):

    safe = html.escape(text).replace("\r", "").replace("\n", "<br>")

    st.markdown(
        f'<div class="user-row"><div class="user-bubble">{safe}</div></div>',
        unsafe_allow_html=True
    )


def render_history():

    for message in current_messages():

        if message["role"] == "user":

            render_user_message(message["content"])

        else:

            with st.chat_message("assistant"):

                st.markdown(message["content"])

                if message.get("sources"):
                    render_sources(message["sources"])


def handle_question(question, books, reference_book):

    if not books:

        st.warning("Please upload and process a book first.")
        return

    if reference_book and reference_book not in books:
        st.error("The selected book is no longer available. Choose another book.")
        return

    chat = current_chat()

    if not chat["messages"]:
        chat["title"] = short_title(question)

    # Display user message
    chat["messages"].append(
        {
            "role": "user",
            "content": question
        }
    )
    save_chat_history()

    render_user_message(question)

    # Generate AI response
    with st.chat_message("assistant"):

        with st.spinner("Searching your books..."):

            try:

                answer, retrieved_docs = generate_answer(question, reference_book)

                if reference_book and "could not find the answer" in answer.casefold():
                    if has_other_book_matches(question, reference_book, books):
                        answer = (
                            "I couldn't find an answer in the selected book. "
                            "This question may be covered by another book in your library. "
                            "Change Reference book above or choose All books, then ask again."
                        )
                    else:
                        answer = (
                            "I couldn't find an answer in the selected book. "
                            "Try choosing All books or a different book, then ask again."
                        )
                    retrieved_docs = []

                st.markdown(answer)

                sources = build_sources(retrieved_docs)

                render_sources(sources)

                # Save conversation
                chat["messages"].append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "sources": sources
                    }
                )

            except Exception as error:

                st.error(f"Something went wrong: {error}")


def render_chat_view(books):

    chat_id = st.session_state.active_chat
    scope_key = f"reference_book_{chat_id}"
    saved_reference = current_chat().get("reference_book")
    book_options = ["All books", *books]

    if scope_key not in st.session_state:
        st.session_state[scope_key] = (
            saved_reference if saved_reference in books else "All books"
        )
    elif st.session_state[scope_key] not in book_options:
        st.session_state[scope_key] = "All books"

    reference_choice = st.selectbox(
        "Reference book",
        options=book_options,
        key=scope_key,
        help="Choose one book to search, or select All books to search your full library.",
        disabled=not books
    )
    reference_book = None if reference_choice == "All books" else reference_choice
    current_chat()["reference_book"] = reference_book

    question = st.chat_input("Ask anything about your books...")

    if st.session_state.pending_question:
        question = st.session_state.pending_question
        st.session_state.pending_question = None

    has_messages = bool(current_messages())
    hero_mode = (not books) and (not has_messages)
    will_answer = bool(question) and bool(books)

    if not has_messages and not will_answer:
        render_welcome(books, show_upload=hero_mode)
    else:
        render_history()

    if question:
        handle_question(question, books, reference_book)


# ==========================================
# 14. MY LIBRARY VIEW
# ==========================================

COVER_PALETTES = [
    ("#7C9EFF", "#9B8AFB"),
    ("#6C8CE6", "#7C9EFF"),
    ("#9B8AFB", "#C4B5FD"),
    ("#5F7FB8", "#8FA8E8"),
]


def book_card(detail):

    palette = COVER_PALETTES[
        int(hashlib.md5(detail["name"].encode()).hexdigest(), 16) % len(COVER_PALETTES)
    ]

    title = html.escape(Path(detail["name"]).stem)
    name = html.escape(detail["name"])

    meta = f'{detail["chunks"]} passages'

    if detail["pages"]:
        meta += f' across {detail["pages"]} pages'

    return (
        f'<div class="lib-card">'
        f'<div class="lib-cover" style="background:linear-gradient(145deg,{palette[0]},{palette[1]})">'
        f'{icon("book", 20)}<div class="lib-cover-title">{title}</div></div>'
        f'<div class="lib-body"><div class="lib-name" title="{name}">{name}</div>'
        f'<div class="lib-meta">{meta}</div>'
        f'<div class="pill">{icon("check", 12)} Indexed</div></div></div>'
    )


def render_library_view(books):

    ui('<style>.block-container { max-width: 1080px; }</style>')

    details = get_library_details()

    ui(
        '<div class="view-title">My Library</div>'
        '<div class="view-sub">Every book here is indexed and ready for questions.</div>'
    )

    st.write("")

    if not details:

        ui(
            f'<div class="empty-lib"><div class="hero-tile">{icon("book", 28)}</div>'
            f'<div class="empty-lib-title">Your shelf is empty</div>'
            f'<div class="empty-lib-sub">Upload a PDF to start building your library. '
            f'Indexed books will appear here.</div></div>'
        )

        _, middle, _ = st.columns([1, 2.2, 1])

        with middle:
            upload_block("lib")

        return

    per_row = 3

    for start in range(0, len(details), per_row):

        columns = st.columns(per_row)

        for column, detail in zip(columns, details[start:start + per_row]):

            with column:
                ui(book_card(detail))

    ui('<div class="view-sub">Add more PDFs from the sidebar.</div>')


# ==========================================
# 15. APP ENTRY
# ==========================================

books = get_uploaded_books()

current_view = st.session_state.view

main_has_uploader = (not books) and (
    current_view == "library" or not current_messages()
)

# Main area first, so the sidebar history always reflects the newest chat title.
if current_view == "library":
    render_library_view(books)
else:
    render_chat_view(books)

render_sidebar(books, main_has_uploader)
save_chat_history()