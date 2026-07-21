"""
InkQuery - Vector Store
Handles FAISS index creation, storage and retrieval using direct OpenAI embeddings
"""

import os
import json
import pickle
import numpy as np
import faiss
from pathlib import Path
from typing import List, Dict, Optional
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


class VectorStore:
    """Manages FAISS vector store for document chunks."""

    def __init__(self):
        self.client = OpenAI(
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("OPENAI_API_BASE")
        )
        self.index = None
        self.chunks_store = []
        self.indexed_files = []
        self.dimension = 1536  # text-embedding-3-small dimension

    def _get_embedding(self, text: str) -> List[float]:
        """Get embedding for a single text."""
        response = self.client.embeddings.create(
            model="text-embedding-3-small",
            input=text
        )
        return response.data[0].embedding

    def _get_embeddings_batch(self, texts: List[str]) -> List[List[float]]:
        """Get embeddings for multiple texts in one API call."""
        response = self.client.embeddings.create(
            model="text-embedding-3-small",
            input=texts
        )
        return [item.embedding for item in response.data]

    def build_index(self, chunks: List[Dict]) -> bool:
        """
        Build FAISS index from chunks.

        Args:
            chunks: List of chunk dicts with text, page_number, source

        Returns:
            Success status
        """
        if not chunks:
            return False

        print(f"Building index for {len(chunks)} chunks...")

        texts = [chunk["text"] for chunk in chunks]
        embeddings = self._get_embeddings_batch(texts)

        vectors = np.array(embeddings, dtype=np.float32)
        faiss.normalize_L2(vectors)

        self.index = faiss.IndexFlatIP(self.dimension)
        self.index.add(vectors)
        self.chunks_store = chunks

        print(f"Index built with {len(chunks)} chunks!")
        return True

    def add_chunks(self, chunks: List[Dict], file_name: str) -> bool:
        """
        Add new chunks to existing index.

        Args:
            chunks: New chunks to add
            file_name: Name of the PDF file

        Returns:
            Success status
        """
        if not chunks:
            return False

        texts = [chunk["text"] for chunk in chunks]
        embeddings = self._get_embeddings_batch(texts)

        vectors = np.array(embeddings, dtype=np.float32)
        faiss.normalize_L2(vectors)

        if self.index is None:
            self.index = faiss.IndexFlatIP(self.dimension)

        self.index.add(vectors)
        self.chunks_store.extend(chunks)

        if file_name not in self.indexed_files:
            self.indexed_files.append(file_name)

        return True

    def retrieve(self, query: str, k: int = 3) -> List[Dict]:
        """
        Retrieve relevant chunks for a query.

        Args:
            query: User question
            k: Number of chunks to retrieve

        Returns:
            List of relevant chunks with scores
        """
        if self.index is None or len(self.chunks_store) == 0:
            return []

        query_embedding = self._get_embedding(query)
        query_vector = np.array([query_embedding], dtype=np.float32)
        faiss.normalize_L2(query_vector)

        k = min(k, len(self.chunks_store))
        scores, indices = self.index.search(query_vector, k)

        retrieved = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < len(self.chunks_store):
                chunk = self.chunks_store[idx].copy()
                chunk["score"] = round(float(score), 3)
                retrieved.append(chunk)

        return retrieved

    def save_index(self, path: str) -> bool:
        """Save FAISS index and chunks to disk."""
        if self.index is None:
            return False

        os.makedirs(path, exist_ok=True)

        faiss.write_index(self.index, os.path.join(path, "index.faiss"))

        with open(os.path.join(path, "chunks.pkl"), "wb") as f:
            pickle.dump({
                "chunks_store": self.chunks_store,
                "indexed_files": self.indexed_files
            }, f)

        print(f"Index saved to {path}")
        return True

    def load_index(self, path: str) -> bool:
        """Load FAISS index from disk."""
        index_path = os.path.join(path, "index.faiss")
        chunks_path = os.path.join(path, "chunks.pkl")

        if not os.path.exists(index_path):
            return False

        self.index = faiss.read_index(index_path)

        if os.path.exists(chunks_path):
            with open(chunks_path, "rb") as f:
                data = pickle.load(f)
                self.chunks_store = data.get("chunks_store", [])
                self.indexed_files = data.get("indexed_files", [])

        print(f"Index loaded from {path}")
        return True

    def clear_index(self):
        """Clear the current index."""
        self.index = None
        self.chunks_store = []
        self.indexed_files = []

    def get_stats(self) -> Dict:
        """Get index statistics."""
        return {
            "indexed_files": self.indexed_files,
            "total_files": len(self.indexed_files),
            "total_chunks": len(self.chunks_store),
            "has_index": self.index is not None
        }


if __name__ == "__main__":
    store = VectorStore()
    print("Vector Store ready!")
    print(f"Stats: {store.get_stats()}")