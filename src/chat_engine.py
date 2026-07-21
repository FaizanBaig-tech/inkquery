"""
InkQuery - Chat Engine
Handles conversation management and memory
"""

import os
import uuid
from datetime import datetime
from typing import List, Dict, Optional
from dotenv import load_dotenv

load_dotenv()


class ChatEngine:
    """Manages conversation history and memory for InkQuery."""

    def __init__(self, rag_engine, max_turns: int = 10):
        self.rag_engine = rag_engine
        self.max_turns = int(os.getenv("MEMORY_MAX_TURNS", str(max_turns)))
        self.sessions = {}

    def create_session(self, session_id: Optional[str] = None) -> str:
        """Create a new chat session."""
        if session_id is None:
            session_id = str(uuid.uuid4())[:8]

        self.sessions[session_id] = {
            "session_id": session_id,
            "created_at": datetime.now().isoformat(),
            "last_active": datetime.now().isoformat(),
            "conversation_history": [],
            "turn_count": 0,
            "documents": []
        }

        return session_id

    def get_session(self, session_id: str) -> Optional[Dict]:
        """Get an existing session."""
        return self.sessions.get(session_id)

    def add_document(self, session_id: str, file_name: str):
        """Track which documents are in this session."""
        session = self.get_session(session_id)
        if session and file_name not in session["documents"]:
            session["documents"].append(file_name)

    def chat(self, session_id: str, question: str) -> Dict:
        """
        Process a question and return answer with sources.

        Args:
            session_id: Current session ID
            question: User question

        Returns:
            Dict with response, sources, confidence
        """
        session = self.get_session(session_id)
        if not session:
            session_id = self.create_session(session_id)
            session = self.get_session(session_id)

        # Get conversation history for context
        history = session["conversation_history"][-self.max_turns:]

        # Query RAG engine
        result = self.rag_engine.query(
            question=question,
            conversation_history=history
        )

        # Save turn to history
        turn = {
            "turn_number": session["turn_count"] + 1,
            "timestamp": datetime.now().isoformat(),
            "query": question,
            "response": result["response"],
            "sources": result["sources"],
            "confidence": result["confidence"]
        }

        session["conversation_history"].append({
            "query": question,
            "response": result["response"]
        })
        session["turn_count"] += 1
        session["last_active"] = datetime.now().isoformat()

        # Keep only max_turns in memory
        if len(session["conversation_history"]) > self.max_turns:
            session["conversation_history"] = (
                session["conversation_history"][-self.max_turns:]
            )

        return {
            "session_id": session_id,
            "turn_number": turn["turn_number"],
            "question": question,
            "response": result["response"],
            "sources": result["sources"],
            "confidence": result["confidence"],
            "documents_loaded": session["documents"]
        }

    def get_history(self, session_id: str) -> List[Dict]:
        """Get full conversation history for a session."""
        session = self.get_session(session_id)
        if not session:
            return []
        return session["conversation_history"]

    def clear_history(self, session_id: str) -> bool:
        """Clear conversation history for a session."""
        session = self.get_session(session_id)
        if not session:
            return False
        session["conversation_history"] = []
        session["turn_count"] = 0
        return True

    def get_session_stats(self, session_id: str) -> Dict:
        """Get stats for a session."""
        session = self.get_session(session_id)
        if not session:
            return {}
        return {
            "session_id": session_id,
            "turn_count": session["turn_count"],
            "documents": session["documents"],
            "created_at": session["created_at"],
            "last_active": session["last_active"]
        }


if __name__ == "__main__":
    from vector_store import VectorStore
    from rag_engine import RAGEngine

    store = VectorStore()
    engine = RAGEngine(store)
    chat = ChatEngine(engine)

    session_id = chat.create_session()
    print("Chat Engine ready!")
    print(f"Session created: {session_id}")
    print(f"Max turns: {chat.max_turns}")