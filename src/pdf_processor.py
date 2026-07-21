"""
InkQuery - PDF Processor
Handles PDF parsing, text extraction and chunking
"""

import fitz
import os
from pathlib import Path
from typing import List, Dict
from langchain.text_splitter import RecursiveCharacterTextSplitter


class PDFProcessor:
    """Handles PDF loading, parsing and chunking."""

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )

    def extract_text(self, pdf_path: str) -> Dict:
        """Extract text from PDF with page numbers."""
        doc = fitz.open(pdf_path)
        pages = []
        full_text = ""

        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text()
            pages.append({
                "page_number": page_num + 1,
                "text": text,
                "char_count": len(text)
            })
            full_text += f"\n[Page {page_num + 1}]\n{text}"

        doc.close()

        return {
            "file_name": Path(pdf_path).name,
            "file_path": pdf_path,
            "total_pages": len(pages),
            "total_chars": len(full_text),
            "pages": pages,
            "full_text": full_text
        }

    def create_chunks(self, pdf_data: Dict) -> List[Dict]:
        """Split PDF text into chunks with page references."""
        chunks = []

        for page in pdf_data["pages"]:
            if not page["text"].strip():
                continue

            page_chunks = self.splitter.split_text(page["text"])

            for i, chunk_text in enumerate(page_chunks):
                chunks.append({
                    "text": chunk_text,
                    "page_number": page["page_number"],
                    "chunk_index": i,
                    "source": pdf_data["file_name"]
                })

        return chunks

    def process_pdf(self, pdf_path: str) -> Dict:
        """Full pipeline: extract and chunk."""
        pdf_data = self.extract_text(pdf_path)
        chunks = self.create_chunks(pdf_data)

        return {
            "pdf_data": pdf_data,
            "chunks": chunks,
            "total_chunks": len(chunks)
        }
    
    def get_document_stats(self, pdf_data: Dict) -> Dict:
        """
        Generate stats for an uploaded document.

        Returns:
            Dict with pages, words, chars, topics
        """
        full_text = pdf_data.get("full_text", "")
        pages = pdf_data.get("pages", [])

        # Word count
        words = len(full_text.split())

        # Character count
        chars = len(full_text)

        # Average words per page
        avg_words_per_page = round(words / len(pages)) if pages else 0

        # Detect topics (simple keyword approach)
        topics = self._detect_topics(full_text)

        # Find longest page
        longest_page = max(pages, key=lambda p: p["char_count"]) if pages else None

        return{
            "file_name": pdf_data.get("file_name"),
            "total_pages": len(pages),
            "total_words": words,
            "total_chars": chars,
            "avg_words_per_page": avg_words_per_page,
            "topics": topics,
            "longest_page": longest_page["page_number"] if longest_page else None
        }

    def _detect_topics(self, text: str) -> list:
        """Detect main topics from any type of document."""
        text_lower = text.lower()

        topic_keywords = {
            # Business & Legal
            "Policy & Terms": ["policy", "terms", "conditions", "agreement", "rules"],
            "Legal & Compliance": ["legal", "law", "regulation", "compliance", "liability"],
            "Contract": ["contract", "clause", "parties", "obligations", "breach"],

            # Finance
            "Finance & Accounting": ["revenue", "profit", "budget", "financial", "accounting"],
            "Investment": ["investment", "portfolio", "return", "risk", "asset"],
            "Tax": ["tax", "taxation", "deduction", "income", "fiscal"],

            # Technology
            "Software & Code": ["software", "code", "programming", "algorithm", "function"],
            "AI & Machine Learning": ["machine learning", "neural", "model", "training", "dataset"],
            "Cybersecurity": ["security", "encryption", "vulnerability", "threat", "firewall"],
            "Data & Analytics": ["data", "analytics", "database", "query", "visualization"],

            # Science & Research
            "Research & Methodology": ["research", "methodology", "hypothesis", "experiment", "findings"],
            "Medical & Health": ["medical", "health", "clinical", "patient", "treatment"],
            "Biology & Chemistry": ["biology", "chemistry", "molecule", "organism", "reaction"],
            "Physics & Engineering": ["physics", "engineering", "force", "energy", "mechanics"],

            # Business & Management
            "Strategy & Management": ["strategy", "management", "leadership", "objective", "planning"],
            "Marketing": ["marketing", "brand", "campaign", "audience", "promotion"],
            "Human Resources": ["employee", "recruitment", "performance", "training", "hr"],
            "Operations": ["operations", "process", "workflow", "efficiency", "logistics"],

            # Education
            "Education & Learning": ["education", "learning", "curriculum", "student", "teaching"],
            "Academic Research": ["abstract", "methodology", "literature", "citation", "journal"],

            # Commerce & Retail
            "E-Commerce & Retail": ["product", "purchase", "customer", "order", "delivery"],
            "Return & Refund": ["return", "refund", "exchange", "replacement", "policy"],

            # General
            "History & Culture": ["history", "culture", "century", "civilization", "heritage"],
            "Government & Politics": ["government", "political", "election", "policy", "public"],
            "Environment": ["environment", "climate", "sustainability", "carbon", "ecology"],
            "Travel & Tourism": ["travel", "tourism", "destination", "hotel", "flight"],
        }

        scores= {}
        for topic, keywords in topic_keywords.items():
            matches = sum(1 for kw in keywords if kw in text_lower)
            if matches >= 2:
                scores[topic] = matches

        # Sort by match count and return top 4
        sorted_topics = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [topic for topic, _ in sorted_topics[:4]]


if __name__ == "__main__":
    processor = PDFProcessor()
    print("PDF Processor ready!")
    print(f"Chunk size: {processor.chunk_size}")
    print(f"Chunk overlap: {processor.chunk_overlap}")