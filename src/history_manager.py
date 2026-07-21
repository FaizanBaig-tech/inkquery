"""
InkQuery - History Manager
Saves and loads chat history using SQLite
"""

import os
import json
import sqlite3
from datetime import datetime
from typing import List, Dict, Optional
from dotenv import load_dotenv

load_dotenv()


class HistoryManager:
    """Manages persistent chat history using SQLite."""

    def __init__(self, db_path: str = None):
        self.db_path = db_path or os.getenv(
            "HISTORY_DB_PATH", "data/history/inkquery.db"
        )
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._init_db()

    def _init_db(self):
        """Initialize SQLite database and create tables."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                created_at TEXT,
                last_active TEXT,
                documents TEXT
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT,
                turn_number INTEGER,
                timestamp TEXT,
                question TEXT,
                response TEXT,
                sources TEXT,
                confidence REAL,
                FOREIGN KEY (session_id) REFERENCES sessions(session_id)
            )
        """)

        conn.commit()
        conn.close()

    def save_session(self, session_id: str, documents: List[str]):
        """Save or update a session."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        now = datetime.now().isoformat()

        cursor.execute("""
            INSERT OR REPLACE INTO sessions
            (session_id, created_at, last_active, documents)
            VALUES (?, ?, ?, ?)
        """, (
            session_id,
            now,
            now,
            json.dumps(documents)
        ))

        conn.commit()
        conn.close()

    def save_message(
        self,
        session_id: str,
        turn_number: int,
        question: str,
        response: str,
        sources: List[Dict],
        confidence: float
    ):
        """Save a single message turn."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("""
            INSERT INTO messages
            (session_id, turn_number, timestamp, question, response, sources, confidence)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            session_id,
            turn_number,
            datetime.now().isoformat(),
            question,
            response,
            json.dumps(sources),
            confidence
        ))

        # Update session last_active
        cursor.execute("""
            UPDATE sessions SET last_active = ? WHERE session_id = ?
        """, (datetime.now().isoformat(), session_id))

        conn.commit()
        conn.close()

    def get_session_messages(self, session_id: str) -> List[Dict]:
        """Get all messages for a session."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("""
            SELECT turn_number, timestamp, question, response, sources, confidence
            FROM messages
            WHERE session_id = ?
            ORDER BY turn_number ASC
        """, (session_id,))

        rows = cursor.fetchall()
        conn.close()

        messages = []
        for row in rows:
            messages.append({
                "turn_number": row[0],
                "timestamp": row[1],
                "question": row[2],
                "response": row[3],
                "sources": json.loads(row[4]),
                "confidence": row[5]
            })

        return messages

    def get_all_sessions(self) -> List[Dict]:
        """Get all sessions with basic info."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("""
            SELECT s.session_id, s.created_at, s.last_active, s.documents,
                   COUNT(m.id) as message_count
            FROM sessions s
            LEFT JOIN messages m ON s.session_id = m.session_id
            GROUP BY s.session_id
            ORDER BY s.last_active DESC
        """)

        rows = cursor.fetchall()
        conn.close()

        sessions = []
        for row in rows:
            sessions.append({
                "session_id": row[0],
                "created_at": row[1],
                "last_active": row[2],
                "documents": json.loads(row[3]) if row[3] else [],
                "message_count": row[4]
            })

        return sessions

    def delete_session(self, session_id: str) -> bool:
        """Delete a session and all its messages."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute(
            "DELETE FROM messages WHERE session_id = ?", (session_id,)
        )
        cursor.execute(
            "DELETE FROM sessions WHERE session_id = ?", (session_id,)
        )

        conn.commit()
        conn.close()
        return True

    def get_stats(self) -> Dict:
        """Get overall history statistics."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("SELECT COUNT(*) FROM sessions")
        total_sessions = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM messages")
        total_messages = cursor.fetchone()[0]

        conn.close()

        return {
            "total_sessions": total_sessions,
            "total_messages": total_messages,
            "db_path": self.db_path
        }


if __name__ == "__main__":
    history = HistoryManager()
    print("History Manager ready!")
    print(f"Stats: {history.get_stats()}")