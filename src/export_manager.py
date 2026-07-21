"""
InkQuery - Export Manager
Handles exporting chat history to different formats
"""

import os
import json
from datetime import datetime
from typing import List, Dict
from dotenv import load_dotenv

load_dotenv()


class ExportManager:
    """Handles exporting chat sessions to different formats."""

    def __init__(self):
        self.export_dir = "data/exports"
        os.makedirs(self.export_dir, exist_ok=True)

    def export_as_markdown(
        self,
        session_id: str,
        messages: List[Dict],
        documents: List[str]
    ) -> str:
        """
        Export chat session as Markdown.

        Returns:
            Markdown string
        """
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        md = f"# InkQuery - Chat Export\n\n"
        md += f"**Session ID:** {session_id}\n"
        md += f"**Exported:** {now}\n"
        md += f"**Documents:** {', '.join(documents) if documents else 'None'}\n"
        md += f"**Total Turns:** {len(messages)}\n\n"
        md += "---\n\n"

        for msg in messages:
            md += f"### Turn {msg['turn_number']}\n\n"
            md += f"**You:** {msg['question']}\n\n"
            md += f"**InkQuery:** {msg['response']}\n\n"

            if msg.get("sources"):
                md += "**Sources:**\n"
                for source in msg["sources"]:
                    md += f"- {source['file']} (Page {source['page']}, "
                    md += f"Confidence: {source['score']:.0%})\n"
                md += "\n"

            md += f"*Confidence: {msg['confidence']:.0%}*\n\n"
            md += "---\n\n"

        return md

    def export_as_json(
        self,
        session_id: str,
        messages: List[Dict],
        documents: List[str]
    ) -> str:
        """
        Export chat session as JSON string.

        Returns:
            JSON string
        """
        export_data = {
            "session_id": session_id,
            "exported_at": datetime.now().isoformat(),
            "documents": documents,
            "total_turns": len(messages),
            "messages": messages
        }

        return json.dumps(export_data, indent=2)

    def export_as_text(
        self,
        session_id: str,
        messages: List[Dict],
        documents: List[str]
    ) -> str:
        """
        Export chat session as plain text.

        Returns:
            Plain text string
        """
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        text = "InkQuery - Chat Export\n"
        text += "=" * 50 + "\n"
        text += f"Session: {session_id}\n"
        text += f"Exported: {now}\n"
        text += f"Documents: {', '.join(documents) if documents else 'None'}\n"
        text += "=" * 50 + "\n\n"

        for msg in messages:
            text += f"[Turn {msg['turn_number']}]\n"
            text += f"You: {msg['question']}\n\n"
            text += f"InkQuery: {msg['response']}\n\n"

            if msg.get("sources"):
                text += "Sources:\n"
                for source in msg["sources"]:
                    text += f"  - {source['file']} (Page {source['page']})\n"

            text += "-" * 50 + "\n\n"

        return text

    def save_export(
        self,
        session_id: str,
        content: str,
        format: str = "md"
    ) -> str:
        """
        Save export to file.

        Returns:
            File path
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"inkquery_{session_id}_{timestamp}.{format}"
        filepath = os.path.join(self.export_dir, filename)

        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)

        return filepath

    def get_export(
        self,
        session_id: str,
        messages: List[Dict],
        documents: List[str],
        format: str = "markdown"
    ) -> Dict:
        """
        Generate export in requested format.

        Args:
            session_id: Session to export
            messages: List of message dicts
            documents: List of document names
            format: 'markdown', 'json', or 'text'

        Returns:
            Dict with content and metadata
        """
        if format == "markdown":
            content = self.export_as_markdown(session_id, messages, documents)
            ext = "md"
            mime = "text/markdown"
        elif format == "json":
            content = self.export_as_json(session_id, messages, documents)
            ext = "json"
            mime = "application/json"
        else:
            content = self.export_as_text(session_id, messages, documents)
            ext = "txt"
            mime = "text/plain"

        return {
            "content": content,
            "format": format,
            "extension": ext,
            "mime_type": mime,
            "session_id": session_id,
            "total_turns": len(messages)
        }


if __name__ == "__main__":
    exporter = ExportManager()
    print("Export Manager ready!")
    print(f"Export directory: {exporter.export_dir}")