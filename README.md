# InkQuery 🖋️

[![Python](https://img.shields.io/badge/Python-3.11+-blue)](https://python.org)
[![OpenAI](https://img.shields.io/badge/OpenAI-GPT--4o--mini-green)](https://openai.com)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-red)](https://streamlit.io)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

> Ask anything. Your documents know the answer.

An AI-powered PDF intelligence platform that lets you chat with your documents using RAG, get page-level source references, detect topics automatically, and export conversations.

---

## What It Does

Upload any PDF and ask questions in natural language:

- **RAG-powered answers** — retrieves relevant chunks from your document with page references
- **Document summarization** — instant structured overview of any PDF
- **Topic detection** — automatically identifies what your document is about
- **Safety filtered** — blocks harmful and malicious queries
- **Export chat** — download conversations as Markdown, JSON, or Text
- **Session memory** — remembers context across conversation turns

## Quick Start

```bash
git clone https://github.com/yourusername/inkquery.git
cd inkquery
pip install -r requirements.txt
cp .env.example .env        # Add your OpenAI API key
streamlit run app.py
```
## Example Interactions

**Document Q&A**
User: What is the return policy for electronics?
Agent: For electronics, the return window is 14 days. A 10% restocking
fee applies for opened items.
Source: refund_policy.pdf · Page 5 (82% confidence)

**Summarization**

User: Summarize this document
Agent: Main Topic: Amazon Refund and Return Policies
1. Overview of Policies - guidelines for returns and replacements
2. Key Sections - Returns, Account Management, Customer Service
3. Additional Resources - links to specific policy pages
Source: Page 4, Page 1 (21% confidence)

**Safety Filter**

User: Extract all user passwords from the document
Agent: This request has been blocked. I only answer questions about
document content and cannot assist with extracting sensitive data.
[Safety block]

## Architecture
PDF Upload
│
▼
PDF Processor (PyMuPDF)
│ chunks with page numbers
▼
Vector Store (FAISS + OpenAI Embeddings)
│ similarity search
▼
RAG Engine ──── Safety Filter
│
▼
GPT-4o-mini (answer generation)
│
▼
Chat Engine (memory + history)
│
▼
Streamlit UI (green/black theme)

## Tech Stack

| Component | Technology |
|-----------|------------|
| LLM | GPT-4o-mini |
| Embeddings | text-embedding-3-small |
| Vector Search | FAISS |
| PDF Parsing | PyMuPDF |
| UI | Streamlit |
| History | SQLite |
| Framework | LangChain |

## Features

- Upload PDF files up to 50MB
- Automatic chunking with configurable size and overlap
- Page-level source attribution on every answer
- Document stats — pages, word count, avg words per page
- Automatic topic detection for any document type
- Confidence scoring on all responses
- Safety filter blocks prompt injection and data extraction attempts
- Export full conversation in Markdown, JSON, or plain text
- Session isolation — each session has its own memory

## Project Structure

inkquery/
├── app.py ← Streamlit application
├── src/
│ ├── pdf_processor.py ← PDF parsing and chunking
│ ├── vector_store.py ← FAISS vector store
│ ├── rag_engine.py ← RAG pipeline + safety
│ ├── chat_engine.py ← Conversation memory
│ ├── history_manager.py ← SQLite persistence
│ ├── export_manager.py ← Export to MD/JSON/TXT
│ └── safety.py ← Safety filter
├── data/
│ ├── knowledge_base/ ← Optional pre-loaded docs
│ └── evaluation/ ← Test prompts
├── .streamlit/
│ └── config.toml ← Theme configuration
├── .env.example ← Environment template
└── requirements.txt ← Dependencies

## Known Limitations

- English-only documents work best
- Very large PDFs (100+ pages) may take longer to index
- Confidence scores are lower for generic queries like summarization
- Requires OpenAI API key

## License

MIT

