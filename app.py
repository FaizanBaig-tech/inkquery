"""
InkQuery - Main Streamlit Application
Ask anything. Your documents know the answer.
"""

import os
import sys
import uuid
import tempfile
from pathlib import Path
from datetime import datetime

import streamlit as st
from dotenv import load_dotenv

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.pdf_processor import PDFProcessor
from src.vector_store import VectorStore
from src.rag_engine import RAGEngine
from src.chat_engine import ChatEngine
from src.history_manager import HistoryManager
from src.export_manager import ExportManager

load_dotenv()

# ==================== PAGE CONFIG ==================== #

st.set_page_config(
    page_title="InkQuery",
    page_icon="🖋️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================== CUSTOM CSS ==================== #

st.markdown("""
<style>
    /* Dark theme */
    .stApp { background-color: #0a0a0f !important; }
    .main .block-container {
        background-color: #0a0a0f !important;
        padding: 2rem 2rem !important;
    }
            
    [data-testid="stVerticalBlock"] {
        background-color: transparent !important;
    }
            
    section[data-testid="stSidebar"] {
            background-color: #0d0d0d !important;
            border-right: 1px solid #1a2e22 !important;
    }

    /* Header */
    .ink-header {
        background: linear-gradient(135deg, #0d1a14, #0f2018);
        border: 1px solid #1d9e75;
        border-radius: 12px;
        padding: 18px 24px;
        margin-bottom: 20px;
        display: flex;
        align-items: center;
        justify-content: space-between;
        box-shadow: 0 0 20px rgba(29, 158, 117, 0.1);
    }

    .ink-title { font-size: 24px; font-weight: 700; color: #e8f8f0; margin: 0; }
            
    .ink-tagline { font-size: 12px; color: #3a7a5a; margin-top: 3px; }
            
    .ink-pill {
            display: inline-flex; align-items: center; gap: 6px;
            background: #0d2018;
            border: 1px solid #1d9e75;
            border-radius: 20px; padding: 6px 14px;
            font-size: 11px; color: #1d9e75;
            box-shadow: 0 0 10px rgba(29, 158, 117, 0.15);
    }

    .ink-dot {
            width: 6px; height: 6px; background: #1d9e75;
            border-radius: 50%; display: inline-block;
            animation: blink 2s infinite;
            box-shadow: 0 0 6px #1d9e75;
    }
    @keyframes blink { 0%,100%{opacity:1} 50%{opacity:0.3} }
            

    /* Chat messages */
    .user-message {
        background: linear-gradient(135deg, #0f3020, #153828) !important;
        border: 1px solid #25b885 !important;
        border-radius: 16px 2px 16px 16px;
        padding: 12px 16px;
        color: #c0ecd4 !important;
        font-size: 13px;
        line-height: 1.7;
        box-shadow: 0 2px 12px rgba(29, 158, 117, 0.2) !important;
    }

    .agent-message {
        background: #0f1a14 !important;
        border: 1px solid #1e3a28 !important;
        border-radius: 2px 16px 16px 16px;
        padding: 12px 16px;
        color: #d0e8d8 !important;
        font-size: 13px;
        line-height: 1.7;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.4) !important;
    }
            
    .agent-message-blocked {
            background: #110e0e;
            border: 1px solid #3a1515;
            border-radius: 2px 16px 16px 16px;
            padding: 12px 16px;
            color: #4a3a3a;
            font-size: 13px;
            line-height: 1.7;
    }

    /* Source badges */
    .source-badge {
        display: inline-flex; align-items: center; gap: 4px;
        background: #0d2018;
        border: 1px solid #1d4a2e;
        color: #1d9e75; font-size: 10px;
        padding: 3px 9px; border-radius: 12px; margin: 2px;
    }

    .safety-badge {
        display: inline-flex; align-items: center; gap: 4px;
        background: #1a0e0e;
        border: 1px solid #5a2020;
        color: #e24b4a; font-size: 10px;
        padding: 3px 9px; border-radius: 12px; margin: 2px;
    }
            
    /* Confidence bar */
    .confidence-low  { color: #e24b4a; font-size: 11px; font-weight: 500; }
    .confidence-mid  { color: #ef9f27; font-size: 11px; font-weight: 500; }
    .confidence-high { color: #1d9e75; font-size: 11px; font-weight: 500; }
            
    /* Stats cards */
    .stat-card {
        background: #0f1e16;
        border: 1px solid #1a3a24;
        border-radius: 10px; padding: 14px; text-align: center;
        box-shadow: inset 0 1px 0 rgba(29, 158, 117, 0.05);
    }
    .stat-value { font-size: 24px; font-weight: 700; color: #1d9e75; }
    .stat-label { font-size: 10px; color: #2a5040; margin-top: 3px; text-transform: uppercase; letter-spacing: 0.5px; }

    /* Upload area */
    .upload-hint { text-align: center; padding: 60px 20px; }

    /* Hide streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    .stDeployButton { display: none; }
            
    /* ===== BUTTONS ===== */
    .stButton > button {
        background: #0f1e16 !important;
        border: 1px solid #1a3a24 !important;
        color: #3a7a5a !important;
        border-radius: 8px !important;
        font-size: 12px !important;
        transition: all 0.2s !important;
    }
    .stButton > button:hover {
        border-color: #1d9e75 !important;
        color: #1d9e75 !important;
        background: #0f2018 !important;
        box-shadow: 0 0 10px rgba(29, 158, 117, 0.15) !important;
    }

    /* ===== FORM SUBMIT BUTTON ===== */
    .stFormSubmitButton > button {
        background: linear-gradient(135deg, #1d9e75, #0a6e4a) !important;
        border: none !important;
        color: #fff !important;
        border-radius: 8px !important;
        font-size: 13px !important;
        font-weight: 600 !important;
        box-shadow: 0 2px 8px rgba(29, 158, 117, 0.3) !important;
    }
    .stFormSubmitButton > button:hover {
        box-shadow: 0 4px 12px rgba(29, 158, 117, 0.4) !important;
        transform: translateY(-1px) !important;
    }

    /* Input styling */
    .stTextInput > div > div > input {
        background-color: #0f1e16 !important;
        border: 1px solid #1a3a24 !important;
        color: #c0e0d0 !important;
        border-radius: 10px !important;
        font-size: 13px !important;
        padding: 10px 14px !important;
    }
    .stTextInput > div > div > input:focus{
        border-color: #1d9e75 !important;
        box-shadow: 0 0 0 2px rgba(29, 158, 117, 0.15) !important;
    }
    .stTextInput > div > div > input::placeholder {
        color: #1a3028 !important;
    }
            
    /* ===== SELECTBOX ===== */
    .stSelectbox > div > div {
        background-color: #0f1e16 !important;
        border: 1px solid #1a3a24 !important;
        color: #3a7a5a !important;
        border-radius: 8px !important;
    }
            
    /* ===== DIVIDER ===== */
    hr { border-color: #1a2e20 !important; opacity: 0.5; }
            
    /* ===== EXPANDER ===== */
    .streamlit-expanderHeader {
        background: #0f1e16 !important;
        border: 1px solid #1a3a24 !important;
        color: #3a7a5a !important;
        border-radius: 8px !important;
        font-size: 11px !important;
    }
    
    .streamlit-expanderHeader:hover {
        border-color: #1d9e75 !important;
        color: #1d9e75 !important;
    }
            
    .streamlit-expanderContent {
        background: #0a120e !important;
        border: 1px solid #1a3a24 !important;
        border-top: none !important;
        border-radius: 0 0 8px 8px !important;
    }
            
    /* ===== QUICK CHIPS ===== */
    div[data-testid="column"] .stButton > button {
        font-size: 11px !important;
        padding: 5px 12px !important;
        border-radius: 20px !important;
    }
            
    /* ===== FILE UPLOADER ===== */
    [data-testid="stFileUploader"] section {
        background: #0f1e16 !important;
        border: 1px dashed #1a3a24 !important;
        border-radius: 10px !important;
    }
    [data-testid="stFileUploader"] section:hover {
        border-color: #1d9e75 !important;
    }
            
    /* ===== SIDEBAR LABELS ===== */
    section[data-testid="stSidebar"] .stMarkdown p {
        color: #3a7a5a !important;
        font-size: 12px;
    }
            
     /* ===== SUCCESS ===== */
    .stSuccess {
        background-color: #0d2018 !important;
        border: 1px solid #1d9e75 !important;
        color: #1d9e75 !important;
        border-radius: 8px !important;
    }

    /* ===== SPINNER ===== */
    .stSpinner > div { border-top-color: #1d9e75 !important; }
</style>
""", unsafe_allow_html=True)

# ==================== INITIALIZE COMPONENTS ==================== #

@st.cache_resource
def init_components():
    """Initialize all InkQuery components."""
    processor = PDFProcessor(
        chunk_size=int(os.getenv("CHUNK_SIZE", "500")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "50"))
    )
    vector_store = VectorStore()
    rag_engine = RAGEngine(vector_store)
    chat_engine = ChatEngine(rag_engine)
    history_manager = HistoryManager()
    export_manager = ExportManager()

    return processor, vector_store, rag_engine, chat_engine, history_manager, export_manager


processor, vector_store, rag_engine, chat_engine, history_manager, export_manager = init_components()


# ==================== SESSION STATE ==================== #

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())[:8]
    chat_engine.create_session(st.session_state.session_id)

if "messages" not in st.session_state:
    st.session_state.messages = []

if "uploaded_files" not in st.session_state:
    st.session_state.uploaded_files = []

if "index_built" not in st.session_state:
    st.session_state.index_built = False

if "total_chunks" not in st.session_state:
    st.session_state.total_chunks = 0

if "doc_stats" not in st.session_state:
    st.session_state.doc_stats = {}


# ==================== SIDEBAR ==================== #

with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 10px 0 20px;'>
        <div style='font-size:32px;'>🖋️</div>
        <div style='font-size:18px; font-weight:600; color:#c8e8d8;'>InkQuery</div>
        <div style='font-size:11px; color:#3a7a5a;'>Ask anything. Your documents know the answer.</div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    # Upload Section
    st.markdown("##### Upload Documents")

    uploaded = st.file_uploader(
        "Upload PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed"
    )

    if uploaded:
        new_files = [f for f in uploaded
                     if f.name not in st.session_state.uploaded_files]

        if new_files:
            with st.spinner(f"Processing {len(new_files)} file(s)..."):
                for file in new_files:
                    with tempfile.NamedTemporaryFile(
                        delete=False, suffix=".pdf"
                    ) as tmp:
                        tmp.write(file.read())
                        tmp_path = tmp.name

                    result = processor.process_pdf(tmp_path)
                    result["pdf_data"]["file_name"] = file.name

                    for chunk in result["chunks"]:
                        chunk["source"] = file.name

                    success = vector_store.add_chunks(
                        result["chunks"], file.name
                    )

                    if success:
                        st.session_state.uploaded_files.append(file.name)
                        st.session_state.total_chunks += result["total_chunks"]
                        chat_engine.add_document(
                            st.session_state.session_id, file.name
                        )
                        st.session_state.index_built = True

                        # Store document stats
                        if "doc_stats" not in st.session_state:
                            st.session_state.doc_stats = {}

                        stats = processor.get_document_stats(result["pdf_data"])
                        st.session_state.doc_stats[file.name] = stats

                    os.unlink(tmp_path)

            st.success(f"Processed {len(new_files)} file(s)!")

    st.divider()

    # Document Stats
    st.markdown("##### Session Stats")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"""
        <div class='stat-card'>
            <div class='stat-value'>{len(st.session_state.uploaded_files)}</div>
            <div class='stat-label'>Documents</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class='stat-card'>
            <div class='stat-value'>{len(st.session_state.messages)}</div>
            <div class='stat-label'>Questions</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown(f"""
    <div class='stat-card' style='margin-top:8px;'>
        <div class='stat-value' style='font-size:18px;'>{st.session_state.total_chunks}</div>
        <div class='stat-label'>Total Chunks Indexed</div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    # Uploaded files list with stats
    if st.session_state.uploaded_files:
        st.markdown("##### Loaded Documents")
        for fname in st.session_state.uploaded_files:
            short_name = (fname[:25] + "...") if len(fname) > 25 else fname
            with st.expander(f"📄 {short_name}", expanded=False):
                stats = st.session_state.get("doc_stats", {}).get(fname, {})
                if stats:
                    st.markdown(f"""
                    <div style='font-size:11px; color:#5a8a70; line-height:1.8;'>
                        📑 Pages: <strong style='color:#1d9e75;'>{stats.get('total_pages', '—')}</strong><br>
                        📝 Words: <strong style='color:#1d9e75;'>{stats.get('total_words', '—'):,}</strong><br>
                        📊 Avg/page: <strong style='color:#1d9e75;'>{stats.get('avg_words_per_page', '—')} words</strong>
                    </div>
                   """, unsafe_allow_html=True )
                    
                    topics = stats.get("topics", [])
                    if topics:
                        st.markdown(
                            "<div style='font-size:10px;color:#1a3028;margin-top:6px;'>Topics detected:</div>",
                            unsafe_allow_html=True
                        )
                        for topic in topics:
                            st.markdown(
                                f"<span style='font-size:10px;background:#0d2018;color:#1d9e75;"
                                f"padding:2px 7px;border-radius:10px;margin:2px;display:inline-block;'>"
                                f"{topic}</span>",
                                unsafe_allow_html=True
                            )

    st.divider()

    # Controls
    st.markdown("##### Controls")

    if st.button("Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        chat_engine.clear_history(st.session_state.session_id)
        st.rerun()

    if st.button("New Session", use_container_width=True):
        st.session_state.session_id = str(uuid.uuid4())[:8]
        st.session_state.messages = []
        st.session_state.uploaded_files = []
        st.session_state.index_built = False
        st.session_state.total_chunks = 0
        st.session_state.doc_stats = {}
        vector_store.clear_index()
        chat_engine.create_session(st.session_state.session_id)
        st.rerun()

    st.divider()

    # Export
    if st.session_state.messages:
        st.markdown("##### Export Chat")

        export_format = st.selectbox(
            "Format",
            ["markdown", "text", "json"],
            label_visibility="collapsed"
        )

        if st.button("Export", use_container_width=True):
            full_messages = []
            for i, msg in enumerate(st.session_state.messages):
                full_messages.append({
                    "turn_number": i + 1,
                    "question": msg["question"],
                    "response": msg["response"],
                    "sources": msg.get("sources", []),
                    "confidence": msg.get("confidence", 0.0)
                })

            export = export_manager.get_export(
                st.session_state.session_id,
                full_messages,
                st.session_state.uploaded_files,
                export_format
            )

            st.download_button(
                label="Download",
                data=export["content"],
                file_name=f"inkquery_{st.session_state.session_id}.{export['extension']}",
                mime=export["mime_type"],
                use_container_width=True
            )

    # Session info
    st.divider()
    st.markdown(f"""
    <div style='font-size:10px; color:#333; text-align:center;'>
        Session: {st.session_state.session_id}
    </div>
    """, unsafe_allow_html=True)


# ==================== MAIN AREA ==================== #

docs_loaded = len(st.session_state.uploaded_files)
pill_text = (
    f"{docs_loaded} doc{'s' if docs_loaded != 1 else ''} · "
    f"{st.session_state.total_chunks} chunks"
    if docs_loaded > 0 else "No documents loaded"
)

# Header
st.markdown(f"""
<div class='ink-header'>
    <div>
        <div class='ink-title'>🖋️ InkQuery</div>
        <div class='ink-tagline'>Ask anything. Your documents know the answer.</div>
    </div>
    <div class='ink-pill'>
            <span class='ink-dot'></span>
            {pill_text}
    </div>
</div>
""", unsafe_allow_html=True)

# Welcome message
if not st.session_state.index_built:
    st.markdown("""
    <div class='upload-hint'>
        <div style='font-size:48px; margin-bottom:16px;'>📂</div>
        <div style='font-size:16px; color:#2a5040; margin-bottom:8px;'>
            Upload a PDF to get started
        </div>
        <div style='font-size:13px; color:#1a3028;'>
            Upload a PDF file using the sidebar,
            then ask any question about its content.
        </div>
    </div>
    """, unsafe_allow_html=True)
else:
    # Chat history display
    for msg in st.session_state.messages:
        # User message
        st.markdown(f"""
        <div style='display:flex; justify-content:flex-end; margin:8px 0;'>
            <div class='user-message' style='max-width:75%; min-width:80px;'>
                {msg['question']}
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Agent response
        safety_blocked = msg.get("safety_blocked", False)
        bubble_style = "color:#555;border-color:#1a1210;" if safety_blocked else ""

        st.markdown(f"""
        <div style='display:flex; justify-content:flex-start; margin:8px 0;'>
            <div class='agent-message' style='max-width:80%;{bubble_style}'>
                {msg['response']}
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Sources and confidence
        if msg.get("sources"):
            source_html = ""
            for src in msg["sources"]:
                source_html += (
                    f"<span class='source-badge'>"
                    f"📄 {src['file']} · Page {src['page']}"
                    f"</span> "
                )

            conf = msg.get("confidence", 0.0)
            if conf == 1.0:
                conf_class, conf_label = "confidence-high", "High"
            elif conf >= 0.5:
                conf_class, conf_label = "confidence-high", f"{conf:.0%}"
            elif conf >= 0.2:
                conf_class, conf_label = "confidence-mid", f"{conf:.0%}"
            else:
                conf_class, conf_label = "confidence-mid", f"{conf:.0%}"

            st.markdown(f"""
            <div style='margin: 4px 0 16px; padding-left: 4px;'>
                {source_html}
                <span class='{conf_class}' style='font-size:11px; margin-left:6px;'>
                    {conf_label} confidence
                </span>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("<div style='margin-bottom:16px;'></div>",
                       unsafe_allow_html=True)

    # Chat input
    st.divider()

    # Quick question chips
    if st.session_state.uploaded_files:
        st.markdown(
            "<div style='font-size:12px; color:#444; margin-bottom:8px;'>"
            "Quick questions:</div>",
            unsafe_allow_html=True
        )

        cols = st.columns(4)
        quick_questions = [
            "Summarize this document",
            "What are the key points?",
            "What is the main topic?",
            "List the important dates"
        ]

        for i, (col, question) in enumerate(zip(cols, quick_questions)):
            with col:
                if st.button(question, key=f"quick_{i}",
                            use_container_width=True):
                    st.session_state.pending_question = question
                    st.rerun()

    # Text input
    with st.form("chat_form", clear_on_submit=True):
        col1, col2 = st.columns([5, 1])

        with col1:
            question = st.text_input(
                "Ask a question",
                placeholder="Ask anything about your documents...",
                label_visibility="collapsed",
                key="question_input"
            )

        with col2:
            submitted = st.form_submit_button(
                "Ask", use_container_width=True
            )

    # Handle pending question from quick chips
    if "pending_question" in st.session_state:
        question = st.session_state.pending_question
        del st.session_state.pending_question
        submitted = True

    # Process question
    if submitted and question and question.strip():
        with st.spinner("Searching your documents..."):
            result = chat_engine.chat(
                session_id=st.session_state.session_id,
                question=question.strip()
            )

            history_manager.save_session(
                st.session_state.session_id,
                st.session_state.uploaded_files
            )
            history_manager.save_message(
                session_id=st.session_state.session_id,
                turn_number=result["turn_number"],
                question=question.strip(),
                response=result["response"],
                sources=result["sources"],
                confidence=result["confidence"]
            )

            st.session_state.messages.append({
                "question": question.strip(),
                "response": result["response"],
                "sources": result.get("sources", []),
                "confidence": result.get("confidence", 0.0),
                "safety_blocked": result.get("safety_blocked", False)
            })

        st.rerun()


# ==================== FOOTER ==================== #

st.markdown("""
<div style='text-align:center; color:#2a2a2a; font-size:11px; margin-top:40px;'>
    InkQuery · Powered by GPT-4o-mini · RAG · FAISS
</div>
""", unsafe_allow_html=True)