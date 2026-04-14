# Resume_ChatBot
🧠 AI-powered Resume RAG Chatbot — Upload bulk resumes &amp; find the perfect candidate using LangChain, FAISS, HuggingFace Embeddings &amp; Groq LLaMA 3.3 70B (Free)
# 🧠 Resume RAG Chatbot

A **fully functional RAG (Retrieval-Augmented Generation) chatbot** for bulk resume analysis, built with LangChain + FAISS + Streamlit. Works **100% free** — no OpenAI key required.

---

## 🚀 Features

- **Upload multiple PDFs** — bulk ingest 10, 50, or 100+ resumes at once
- **Semantic search** — finds candidates based on meaning, not just keywords
- **Smart name extraction** — auto-detects candidate names from filename & resume text
- **AI-powered answers** — uses Groq's free LLaMA 3.3 70B for natural language responses
- **Fallback mode** — works without any API key using keyword extraction
- **Source transparency** — shows which resume chunks were used to answer
- **Multi-turn chat** — remembers conversation context

---

## 🛠️ Tech Stack

| Component | Tool | Cost |
|-----------|------|------|
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` | ✅ Free (runs locally) |
| Vector Store | FAISS | ✅ Free (in-memory) |
| LLM | Groq LLaMA 3.3 70B | ✅ Free tier |
| PDF Parsing | LangChain + PyPDF | ✅ Free |
| UI | Streamlit | ✅ Free |

---

## ⚙️ Setup

### 1. Clone & Install

```bash
git clone <repo>
cd resume_rag_chatbot
pip install -r requirements.txt
```

### 2. Get Free Groq API Key (Optional but recommended)

1. Go to [console.groq.com](https://console.groq.com)
2. Sign up (free, no credit card)
3. Create an API key → copy it
4. Paste it in the app sidebar

> **Without API key:** The app uses smart keyword extraction for answers.
> **With Groq key:** Full LLaMA 3.3 70B AI responses.

### 3. Run

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501)

---

## 📖 How to Use

1. **Sidebar** → Upload multiple resume PDFs
2. Click **"⚡ Process & Index Resumes"** — builds the vector index
3. Type your question in the chat:
   - *"Find candidates with Python and Django experience"*
   - *"Who has 5+ years in machine learning?"*
   - *"Best candidate for a React developer role"*
   - *"Who graduated from IIT?"*
   - *"Which candidate has AWS certification?"*

---

## 🗂️ Project Structure

```
resume_rag_chatbot/
├── app.py              # Main Streamlit application
├── requirements.txt    # Python dependencies
└── README.md           # This file
```

---

## 🔧 How RAG Works Here

```
PDF Resumes
    ↓
PyPDF (text extraction per page)
    ↓
RecursiveCharacterTextSplitter (800 chars, 150 overlap)
    ↓
HuggingFace Embeddings (all-MiniLM-L6-v2) → 384-dim vectors
    ↓
FAISS Vector Store (in-memory cosine similarity index)
    ↓
Query → Embed → Top-K Similar Chunks Retrieved
    ↓
Context + Query → Groq LLaMA 3.3 70B (or local fallback)
    ↓
Natural Language Answer with Source Attribution
```

---

## 💡 Tips for Best Results

- Name PDF files after the candidate: `John_Smith.pdf`, `Jane_Doe_Resume.pdf`
- Works best with text-based PDFs (not scanned images)
- Ask specific questions for better results
- Use the conversation — follow-up questions work!

---

## 📄 License

MIT — free to use and modify.
