import streamlit as st
import os
import tempfile
import re
from pathlib import Path

# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Resume RAG Chatbot",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .main { background: #0f1117; }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(160deg, #1a1f2e 0%, #0d1117 100%);
        border-right: 1px solid #2d3748;
    }

    /* Header */
    .hero-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.4rem;
        font-weight: 700;
        text-align: center;
        padding: 0.5rem 0;
    }

    .sub-header {
        text-align: center;
        color: #718096;
        font-size: 0.95rem;
        margin-bottom: 1.5rem;
    }

    /* Cards */
    .stat-card {
        background: linear-gradient(135deg, #1e2a3a 0%, #16213e 100%);
        border: 1px solid #2d3748;
        border-radius: 12px;
        padding: 1rem;
        text-align: center;
        margin: 0.3rem 0;
    }
    .stat-card .value { font-size: 1.8rem; font-weight: 700; color: #667eea; }
    .stat-card .label { font-size: 0.75rem; color: #718096; text-transform: uppercase; letter-spacing: 0.05em; }

    /* Chat bubbles */
    .chat-user {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 0.9rem 1.2rem;
        border-radius: 18px 18px 4px 18px;
        margin: 0.5rem 0 0.5rem 20%;
        word-wrap: break-word;
        box-shadow: 0 4px 15px rgba(102,126,234,0.3);
    }
    .chat-bot {
        background: #1e2a3a;
        border: 1px solid #2d3748;
        color: #e2e8f0;
        padding: 0.9rem 1.2rem;
        border-radius: 18px 18px 18px 4px;
        margin: 0.5rem 20% 0.5rem 0;
        word-wrap: break-word;
    }
    .chat-label {
        font-size: 0.7rem;
        color: #718096;
        margin-bottom: 0.2rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.08em;
    }

    /* Candidate card */
    .candidate-card {
        background: linear-gradient(135deg, #1a2744 0%, #0d1b2a 100%);
        border-left: 3px solid #667eea;
        border-radius: 0 10px 10px 0;
        padding: 0.8rem 1rem;
        margin: 0.5rem 0;
        font-size: 0.85rem;
        color: #cbd5e0;
    }
    .candidate-name { font-weight: 700; color: #90cdf4; font-size: 1rem; }

    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: 600;
        transition: all 0.2s;
        width: 100%;
    }
    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 6px 20px rgba(102,126,234,0.4);
    }

    /* Source expander */
    .source-badge {
        display: inline-block;
        background: #2d3748;
        color: #90cdf4;
        border-radius: 20px;
        padding: 0.2rem 0.7rem;
        font-size: 0.75rem;
        margin: 0.2rem;
        border: 1px solid #4a5568;
    }

    /* Info box */
    .info-box {
        background: #1a2744;
        border: 1px solid #3182ce;
        border-radius: 10px;
        padding: 1rem;
        color: #90cdf4;
        font-size: 0.85rem;
        margin: 0.5rem 0;
    }

    /* File uploader */
    [data-testid="stFileUploader"] {
        background: #1e2a3a;
        border: 2px dashed #4a5568;
        border-radius: 12px;
        padding: 1rem;
    }

    /* Input */
    .stTextInput > div > div > input {
        background: #1e2a3a !important;
        border: 1px solid #4a5568 !important;
        color: #e2e8f0 !important;
        border-radius: 10px !important;
    }

    /* Hide streamlit branding */
    #MainMenu, footer { visibility: hidden; }
    header { visibility: hidden; }

    .divider { border: none; border-top: 1px solid #2d3748; margin: 1rem 0; }
</style>
""", unsafe_allow_html=True)


# ── Lazy imports with error handling ─────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_rag_components():
    """Load heavy ML components once and cache them."""
    try:
        from langchain_community.embeddings import HuggingFaceEmbeddings
        from langchain_community.vectorstores import FAISS
        from langchain.text_splitter import RecursiveCharacterTextSplitter
        from langchain_community.document_loaders import PyPDFLoader
        return True, None
    except ImportError as e:
        return False, str(e)


def get_embeddings():
    from langchain_community.embeddings import HuggingFaceEmbeddings
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def build_vector_store(pdf_files):
    """Extract text from PDFs, chunk, embed, and build FAISS index."""
    from langchain_community.document_loaders import PyPDFLoader
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_community.vectorstores import FAISS
    from langchain_core.documents import Document

    all_docs = []
    candidate_names = []
    failed = []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
        separators=["\n\n", "\n", ".", " "],
    )

    progress = st.progress(0, text="Processing PDFs...")
    total = len(pdf_files)

    for i, pdf_file in enumerate(pdf_files):
        progress.progress((i + 1) / total, text=f"Processing: {pdf_file.name}")
        try:
            # Save to temp file
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(pdf_file.read())
                tmp_path = tmp.name

            loader = PyPDFLoader(tmp_path)
            pages = loader.load()
            os.unlink(tmp_path)

            # Combine pages for this resume
            full_text = "\n".join([p.page_content for p in pages])

            # Try to extract candidate name from filename or first lines
            name = extract_name(pdf_file.name, full_text)
            candidate_names.append(name)

            # Chunk with metadata
            chunks = splitter.create_documents(
                [full_text],
                metadatas=[{
                    "source": pdf_file.name,
                    "candidate": name,
                    "file_index": i,
                }]
            )
            all_docs.extend(chunks)

        except Exception as e:
            failed.append(f"{pdf_file.name}: {str(e)}")

    progress.empty()

    if not all_docs:
        return None, [], failed

    with st.spinner("🔮 Building vector embeddings (this takes ~30s first time)..."):
        embeddings = get_embeddings()
        vectorstore = FAISS.from_documents(all_docs, embeddings)

    return vectorstore, candidate_names, failed


def extract_name(filename: str, text: str) -> str:
    """Best-effort candidate name extraction."""
    # From filename: remove extension, replace underscores/hyphens
    stem = Path(filename).stem
    clean = re.sub(r"[_\-]+", " ", stem).strip()

    # If filename looks like a real name (2-3 words, no numbers), use it
    parts = clean.split()
    if 2 <= len(parts) <= 4 and all(p.isalpha() for p in parts):
        return clean.title()

    # Try first non-empty line of resume text
    for line in text.split("\n")[:10]:
        line = line.strip()
        if 3 < len(line) < 40 and not any(
            kw in line.lower() for kw in ["resume", "curriculum", "vitae", "cv", "@", "http"]
        ):
            words = line.split()
            if 2 <= len(words) <= 4 and all(re.match(r"[A-Za-z'-]+", w) for w in words):
                return line.title()

    return clean.title() or "Unknown Candidate"


def search_candidates(vectorstore, query: str, k: int = 6):
    """Semantic search over vector store."""
    docs = vectorstore.similarity_search_with_score(query, k=k)
    return docs


def generate_answer_groq(query: str, context_docs, groq_api_key: str, chat_history: list):
    """Use Groq's free LLaMA API for generation."""
    from groq import Groq

    context = "\n\n---\n\n".join([
        f"[Resume: {doc.metadata.get('candidate', 'Unknown')} | File: {doc.metadata.get('source', '')}]\n{doc.page_content}"
        for doc, _ in context_docs
    ])

    history_text = "\n".join([
        f"{'User' if m['role']=='user' else 'Assistant'}: {m['content']}"
        for m in chat_history[-6:]  # last 3 turns
    ])

    system_prompt = """You are an expert HR assistant and Resume Analyst. You help recruiters find the best candidates from a resume database.

When answering:
- Be specific and cite the candidate's name clearly
- Mention relevant skills, experience, education
- Compare candidates if multiple match
- If asked for "best" candidate, rank and explain why
- Keep answers structured and professional
- If no relevant candidates found, say so honestly"""

    user_msg = f"""Conversation so far:
{history_text}

Retrieved Resume Sections:
{context}

Recruiter Question: {query}

Please provide a thorough answer based on the resumes above."""

    client = Groq(api_key=groq_api_key)
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg},
        ],
        temperature=0.3,
        max_tokens=1024,
    )
    return response.choices[0].message.content


def generate_answer_local(query: str, context_docs, chat_history: list):
    """Fallback: pure Python template-based answer without any LLM API."""
    candidates = {}
    for doc, score in context_docs:
        name = doc.metadata.get("candidate", "Unknown")
        if name not in candidates:
            candidates[name] = {"score": score, "chunks": [], "source": doc.metadata.get("source", "")}
        candidates[name]["chunks"].append(doc.page_content)

    if not candidates:
        return "❌ No matching candidates found for your query. Try rephrasing or using different keywords."

    q_lower = query.lower()
    lines = [f"📋 **Found {len(candidates)} relevant candidate(s):**\n"]

    for i, (name, data) in enumerate(sorted(candidates.items(), key=lambda x: x[1]["score"]), 1):
        combined = " ".join(data["chunks"])
        lines.append(f"### {i}. {name}")
        lines.append(f"📄 *Source: {data['source']}*\n")

        # Extract relevant snippet
        sentences = re.split(r'[.!?]+', combined)
        keywords = re.findall(r'\b\w{4,}\b', q_lower)
        relevant = [s.strip() for s in sentences
                    if any(kw in s.lower() for kw in keywords) and len(s.strip()) > 20]

        if relevant:
            lines.append("**Relevant info from resume:**")
            for r in relevant[:4]:
                lines.append(f"• {r}")
        else:
            lines.append("**Resume excerpt:**")
            lines.append(combined[:400] + "...")
        lines.append("")

    lines.append("\n---\n💡 *Tip: Add a Groq API key in the sidebar for AI-generated natural language answers.*")
    return "\n".join(lines)


# ── Session State ─────────────────────────────────────────────────────────────
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "candidates" not in st.session_state:
    st.session_state.candidates = []
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "total_chunks" not in st.session_state:
    st.session_state.total_chunks = 0


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🧠 Resume RAG System")
    st.markdown('<hr class="divider">', unsafe_allow_html=True)

    # API Key
    st.markdown("### 🔑 LLM Configuration")
    groq_key = st.text_input(
        "Groq API Key (FREE)",
        type="password",
        placeholder="gsk_xxxxxxxxxxxx",
        help="Get free key at console.groq.com — no credit card needed!",
    )

    if not groq_key:
        st.markdown("""<div class="info-box">
        🆓 <b>No API Key?</b><br>
        Works without one using smart keyword extraction.<br><br>
        For AI-powered answers, get a <b>free</b> Groq key at<br>
        <code>console.groq.com</code>
        </div>""", unsafe_allow_html=True)
    else:
        st.success("✅ Groq API key set — using LLaMA 3.3 70B")

    st.markdown('<hr class="divider">', unsafe_allow_html=True)

    # Upload
    st.markdown("### 📁 Upload Resumes")
    uploaded_files = st.file_uploader(
        "Drop PDF resumes here",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    if uploaded_files:
        st.info(f"📎 {len(uploaded_files)} PDF(s) selected")

        if st.button("⚡ Process & Index Resumes", use_container_width=True):
            with st.spinner("Indexing resumes..."):
                vs, names, errors = build_vector_store(uploaded_files)
                if vs:
                    st.session_state.vectorstore = vs
                    st.session_state.candidates = names
                    st.session_state.chat_history = []
                    st.session_state.total_chunks = vs.index.ntotal
                    st.success(f"✅ Indexed {len(names)} resumes!")
                    if errors:
                        st.warning(f"⚠️ Failed: {', '.join(errors)}")
                else:
                    st.error("❌ Failed to process PDFs. Check file formats.")

    st.markdown('<hr class="divider">', unsafe_allow_html=True)

    # Stats
    if st.session_state.vectorstore:
        st.markdown("### 📊 Index Stats")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(f"""<div class="stat-card">
                <div class="value">{len(st.session_state.candidates)}</div>
                <div class="label">Resumes</div>
            </div>""", unsafe_allow_html=True)
        with col2:
            st.markdown(f"""<div class="stat-card">
                <div class="value">{st.session_state.total_chunks}</div>
                <div class="label">Chunks</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("**Indexed Candidates:**")
        for name in st.session_state.candidates:
            st.markdown(f"• {name}")

        st.markdown('<hr class="divider">', unsafe_allow_html=True)
        if st.button("🗑️ Clear All & Reset", use_container_width=True):
            st.session_state.vectorstore = None
            st.session_state.candidates = []
            st.session_state.chat_history = []
            st.session_state.total_chunks = 0
            st.rerun()

    st.markdown("### 💡 Sample Queries")
    samples = [
        "Find candidates with Python experience",
        "Who has 5+ years in machine learning?",
        "Best candidate for a React developer role",
        "Who studied computer science?",
        "Candidates with AWS cloud skills",
    ]
    for s in samples:
        if st.button(s, use_container_width=True, key=f"sample_{s[:20]}"):
            st.session_state["prefill_query"] = s
            st.rerun()


# ── Main Area ─────────────────────────────────────────────────────────────────
st.markdown('<h1 class="hero-header">🧠 Resume RAG Chatbot</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Upload bulk resumes → Ask anything → Get AI-powered candidate insights</p>', unsafe_allow_html=True)

# How it works — shown before indexing
if not st.session_state.vectorstore:
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""<div class="stat-card">
            <div style="font-size:2rem">📤</div>
            <div class="value" style="font-size:1rem; margin-top:0.3rem">Step 1</div>
            <div class="label">Upload multiple resume PDFs in the sidebar</div>
        </div>""", unsafe_allow_html=True)
    with col2:
        st.markdown("""<div class="stat-card">
            <div style="font-size:2rem">⚡</div>
            <div class="value" style="font-size:1rem; margin-top:0.3rem">Step 2</div>
            <div class="label">Click "Process & Index Resumes" to embed them</div>
        </div>""", unsafe_allow_html=True)
    with col3:
        st.markdown("""<div class="stat-card">
            <div style="font-size:2rem">💬</div>
            <div class="value" style="font-size:1rem; margin-top:0.3rem">Step 3</div>
            <div class="label">Ask questions to find the perfect candidate</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("""<div class="info-box" style="margin-top:1.5rem; text-align:center;">
    <b>🚀 Tech Stack:</b> LangChain + FAISS + HuggingFace Embeddings (all-MiniLM-L6-v2) + 
    Groq LLaMA 3.3 70B (free) + Streamlit<br>
    <b>No OpenAI key needed!</b> Works 100% with free tools.
    </div>""", unsafe_allow_html=True)

else:
    # ── Chat Interface ────────────────────────────────────────────────────────
    chat_container = st.container()

    with chat_container:
        if not st.session_state.chat_history:
            st.markdown("""<div class="chat-bot">
                <div class="chat-label">🤖 Assistant</div>
                👋 Hi! I've indexed <b>{}</b> resumes. Ask me anything like:<br><br>
                • "Who has experience in Python and Django?"<br>
                • "Find me the best ML engineer"<br>
                • "Who has worked at a startup?"<br>
                • "Which candidate has the most experience?"
            </div>""".format(len(st.session_state.candidates)), unsafe_allow_html=True)

        for msg in st.session_state.chat_history:
            if msg["role"] == "user":
                st.markdown(f"""<div>
                    <div class="chat-label" style="text-align:right; margin-right:0.5rem">👤 You</div>
                    <div class="chat-user">{msg['content']}</div>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""<div>
                    <div class="chat-label">🤖 Assistant</div>
                    <div class="chat-bot">{msg['content']}</div>
                </div>""", unsafe_allow_html=True)

                # Show sources
                if "sources" in msg:
                    with st.expander("📎 Source Chunks Used"):
                        for doc, score in msg["sources"]:
                            similarity = round((1 - score) * 100, 1) if score <= 1 else round(100 / (1 + score), 1)
                            st.markdown(f"""<div class="candidate-card">
                                <div class="candidate-name">👤 {doc.metadata.get('candidate', 'Unknown')}</div>
                                <span class="source-badge">📄 {doc.metadata.get('source', '')}</span>
                                <span class="source-badge">🎯 Relevance: {similarity}%</span>
                                <br><br>{doc.page_content[:300]}...
                            </div>""", unsafe_allow_html=True)

    st.markdown("---")

    # Query input
    prefill = st.session_state.pop("prefill_query", "")
    query = st.text_input(
        "Ask about candidates...",
        value=prefill,
        placeholder="e.g. Who has React + Node.js experience with 3+ years?",
        label_visibility="collapsed",
    )

    col_ask, col_clear = st.columns([5, 1])
    with col_ask:
        ask_clicked = st.button("🔍 Search Candidates", use_container_width=True)
    with col_clear:
        if st.button("🗑️", help="Clear chat", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()

    if ask_clicked and query.strip():
        st.session_state.chat_history.append({"role": "user", "content": query})

        with st.spinner("🔍 Searching resumes..."):
            results = search_candidates(st.session_state.vectorstore, query, k=6)

        with st.spinner("💭 Generating answer..."):
            if groq_key:
                try:
                    answer = generate_answer_groq(
                        query, results, groq_key,
                        [m for m in st.session_state.chat_history if m["role"] != "sources"]
                    )
                except Exception as e:
                    answer = f"⚠️ Groq API error: {e}\n\n" + generate_answer_local(query, results, st.session_state.chat_history)
            else:
                answer = generate_answer_local(query, results, st.session_state.chat_history)

        st.session_state.chat_history.append({
            "role": "assistant",
            "content": answer,
            "sources": results,
        })
        st.rerun()
