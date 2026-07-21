"""
InkQuery - RAG Engine
Handles retrieval and response generation
"""

import os
import re
from typing import List, Dict, Optional
from dotenv import load_dotenv
from openai import OpenAI
try:
    from src.safety import SafetyFilter
except ImportError:
    from safety import SafetyFilter

load_dotenv()


class RAGEngine:
    """Handles RAG-based question answering over PDF documents."""

    def __init__(self, vector_store):
        self.client = OpenAI(
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("OPENAI_API_BASE")
        )
        self.vector_store = vector_store
        self.model = os.getenv("LLM_MODEL", "gpt-4o-mini")
        self.temperature = float(os.getenv("LLM_TEMPERATURE", "0.0"))
        self.max_tokens = int(os.getenv("LLM_MAX_TOKENS", "1000"))
        self.top_k = int(os.getenv("RAG_TOP_K", "3"))
        self.confidence_threshold = float(os.getenv("RAG_CONFIDENCE_THRESHOLD", "0.35"))
        self.safety = SafetyFilter()

    def build_context(self, retrieved_chunks: List[Dict]) -> str:
        """Build context string from retrieved chunks."""
        if not retrieved_chunks:
            return "No relevant information found."

        context = ""
        for i, chunk in enumerate(retrieved_chunks, 1):
            context += (
                f"[Source {i}: {chunk['source']} | Page {chunk['page_number']}]\n"
                f"{chunk['text']}\n\n"
            )
        return context.strip()

    def compute_confidence(self, retrieved_chunks: List[Dict]) -> float:
        """Compute average confidence from retrieved chunks."""
        if not retrieved_chunks:
            return 0.0
        return round(
            sum(c["score"] for c in retrieved_chunks) / len(retrieved_chunks), 3
        )

    def generate_response(
        self,
        query: str,
        context: str,
        conversation_history: Optional[List[Dict]] = None
    ) -> str:
        """
        Generate answer using LLM with retrieved context.

        Args:
            query: User question
            context: Retrieved document context
            conversation_history: Previous conversation turns

        Returns:
            Generated answer string
        """
        system_prompt = """You are InkQuery, an intelligent document assistant.

Your job is to answer questions based ONLY on the provided document context.

Rules:
- Answer ONLY from the provided context
- If the answer is not in the context, say: "I couldn't find information about that in the uploaded documents."
- Always mention which page the information came from when possible
- Be concise and clear
- If asked for a summary, provide a structured overview
- Never make up information"""

        messages = [{"role": "system", "content": system_prompt}]

        if conversation_history:
            for turn in conversation_history[-3:]:
                messages.append({"role": "user", "content": turn["query"]})
                messages.append({"role": "assistant", "content": turn["response"]})

        user_message = f"""Document Context:
{context}

Question: {query}"""

        messages.append({"role": "user", "content": user_message})

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens
        )

        return response.choices[0].message.content

    def _generate_summary(self, question: str, context: str) -> str:
        """Generate a summary or overview response."""

        system_prompt = """You are InkQuery, an intelligent document assistant.
    
Your job is to help users understand their documents.
Based on the provided context, answer the user's question helpfully.
If they ask for a summary or key points, provide a well-structured overview.
Always be helpful and informative."""

        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": f"""Document Context:
{context}        

User Request: {question}

Please provide a helpful, structured response based on the document content above."""
            }
        ]

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.3,
            max_tokens=self.max_tokens
        )

        return response.choices[0].message.content

    def query(
        self,
        question: str,
        conversation_history: Optional[List[Dict]] = None
    ) -> Dict:
        """
        Full RAG pipeline: retrieve + generate.

        Args:
            question: User question
            conversation_history: Previous turns for context

        Returns:
            Dict with response, sources, confidence
        """
        question_lower = question.lower().strip()

        # Safety check 
        safety_result = self.safety.check(question)
        if not safety_result["is_safe"]:
            return {
                "response": safety_result["response"],
                "sources": [],
                "confidence": 0.0,
                "retrieved_chunks": [],
                "safety_blocked": True,
                "safety_category": safety_result["category"]
            }
        
        # Handle casual chat

        casual_triggers = [
            "hi", "hello", "hey", "good morning", "good evening",
            "good afternoon", "how are you", "what's up", "thanks",
            "thank you", "bye", "goodbye", "ok", "okay"
        ]

        words_in_question = set(re.findall(r'\b\w+\b', question_lower))
        if any(trigger in words_in_question for trigger in casual_triggers):
            casual_responses = {
                "hi": "Hi there! I'm InkQuery. Upload a PDF and ask me anything about it!",
                "hello": "Hello! Ready to help you explore your documents.",
                "hey": "Hey! I'm InkQuery, your document assistant.",
                "thanks": "You're welcome! Feel free to ask more questions.",
                "thank you": "Happy to help! Let me know if you have more questions.",
                "bye": "Goodbye! Come back anytime you need help.",
                "how are you": "I'm doing great and ready to help you explore your documents!",
            }

            response = "Hello! I'm InkQuery. Upload a PDF and ask me anything about it!"
            for trigger, resp in casual_responses.items():
                if trigger in question_lower:
                    response = resp
                    break

            return {
                "response" : response,
                "sources": [],
                "confidence": 1.0,
                "retrieved_chunks": []
            }
        
        # Handle generic document queries 
        generic_triggers = [
            "summarize", "summary", "key points", "main topic",
            "what is this document", "what is this about",
            "important dates", "overview", "what are the key",
            "tell me about", "explain this"
        ]
        
        is_generic = any(trigger in question_lower for trigger in generic_triggers)

        if is_generic:
            retrieved_chunks = self.vector_store.retrieve(question, k=5)

            if not retrieved_chunks:
                return {
                    "response": "Please upload a document first so I can help you!",
                    "sources": [],
                    "confidence": 0.0,
                    "retrieved_chunks": []
                }
            
            context = self.build_context(retrieved_chunks)
            confidence = self.compute_confidence(retrieved_chunks)
            summary_response = self._generate_summary(question, context)

            sources = []
            seen = set()
            for chunk in retrieved_chunks:
                key = f"{chunk['source']}_p{chunk['page_number']}"
                if key not in seen:
                    sources.append({
                        "file": chunk["source"],
                        "page": chunk["page_number"],
                        "score": chunk["score"]
                    })
                    seen.add(key)

            return {
                "response": summary_response,
                "sources": sources,
                "confidence": confidence,
                "retrieved_chunks": retrieved_chunks
            }
            
        # Standard RAG pipeline
        retrieved_chunks = self.vector_store.retrieve(question, k=self.top_k)
        confidence = self.compute_confidence(retrieved_chunks)
        
        # Check confidence threshold
        if not retrieved_chunks or confidence < self.confidence_threshold:
            return {
                "response": (
                    "I couldn't find relevant information in the uploaded documents "
                    "to answer your question. Please try rephrasing or ask about "
                    "something covered in the documents."
                ),
                "sources": [],
                "confidence": confidence,
                "retrieved_chunks": []
            }

        # Build context
        context = self.build_context(retrieved_chunks)
        response = self.generate_response(question, context, conversation_history)

        sources = []
        seen = set()
        for chunk in retrieved_chunks:
            key = f"{chunk['source']}_p{chunk['page_number']}"
            if key not in seen:
                sources.append({
                    "file": chunk["source"],
                    "page": chunk["page_number"],
                    "score": chunk["score"]
                })
                seen.add(key)

        return {
            "response": response,
            "sources": sources,
            "confidence": confidence,
            "retrieved_chunks": retrieved_chunks
        }


if __name__ == "__main__":
    from vector_store import VectorStore
    store = VectorStore()
    engine = RAGEngine(store)
    print("RAG Engine ready!")
    print(f"Model: {engine.model}")
    print(f"Top K: {engine.top_k}")
    print(f"Confidence threshold: {engine.confidence_threshold}")