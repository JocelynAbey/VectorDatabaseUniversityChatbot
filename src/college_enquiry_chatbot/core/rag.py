from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List
import re

import chromadb
import json
import numpy as np
from sentence_transformers import SentenceTransformer
from transformers import pipeline


@dataclass
class RetrievalItem:
    question: str
    answer: str
    category: str
    similarity: float


class CollegeEnquiryRAGChatbot:
    def __init__(
        self,
        data_path: Path,
        model_path: Path,
        vector_db_path: Path | None = None,
        collection_name: str = "college_enquiry_qa",
        embedder_name: str = "all-MiniLM-L6-v2",
        llm_name: str = "google/flan-t5-base",
    ) -> None:
        self.data_path = Path(data_path)
        self.model_path = Path(model_path)
        self.vector_db_path = Path(vector_db_path) if vector_db_path else self.data_path.parent / "chroma_db"
        self.collection_name = collection_name
        self.qa_data = []
        self.model_trained = False

        self.embedder = SentenceTransformer(embedder_name)
        self.llm_name = llm_name
        self.llm = None

        self.vector_client = None
        self.collection = None
        self.embeddings = None

    def load_model(self) -> bool:
        if not self.data_path.exists():
            return False
        try:
            with self.data_path.open("r", encoding="utf-8") as f:
                self.qa_data = json.load(f)
            self._init_vector_store()
            if self.collection is None or self.collection.count() == 0:
                return False
            if self.model_path.exists():
                self.embeddings = np.load(self.model_path)
            self.model_trained = True
            return True
        except Exception:
            return False

    def load_data(self) -> bool:
        try:
            with self.data_path.open("r", encoding="utf-8") as f:
                self.qa_data = json.load(f)
            return True
        except Exception:
            return False

    def train_model(self) -> bool:
        if not self.qa_data:
            return False
        try:
            questions = [q["question"] for q in self.qa_data]
            self.embeddings = self.embedder.encode(questions, convert_to_numpy=True)

            self._init_vector_store(reset_collection=True)
            if self.collection is None:
                return False

            ids = [f"qa_{i}" for i in range(len(self.qa_data))]
            metadatas = [
                {
                    "answer": item.get("answer", ""),
                    "category": item.get("category", "general"),
                    "question": item.get("question", ""),
                }
                for item in self.qa_data
            ]
            self.collection.upsert(
                ids=ids,
                embeddings=self.embeddings.tolist(),
                documents=questions,
                metadatas=metadatas,
            )
            self.model_trained = True
            return True
        except Exception:
            return False

    def save_model(self, data_output_path: Path | None = None) -> bool:
        if not self.model_trained:
            return False
        try:
            if self.embeddings is not None:
                np.save(self.model_path, self.embeddings)
            output_path = data_output_path or self.data_path
            with output_path.open("w", encoding="utf-8") as f:
                json.dump(self.qa_data, f, ensure_ascii=False, indent=2)
            return True
        except Exception:
            return False

    def retrieve_context(self, user_question: str, top_k: int = 3) -> List[RetrievalItem]:
        if not self.model_trained:
            return []
        if self.collection is None:
            self._init_vector_store()
        if self.collection is None:
            return []

        try:
            count = self.collection.count()
            if count == 0:
                return []
            q_emb = self.embedder.encode([user_question], convert_to_numpy=True)[0].tolist()
            n_results = min(top_k, count)
            results = self.collection.query(
                query_embeddings=[q_emb],
                n_results=n_results,
                include=["documents", "metadatas", "distances"],
            )

            documents = results.get("documents", [[]])[0]
            metadatas = results.get("metadatas", [[]])[0]
            distances = results.get("distances", [[]])[0]

            retrieved = []
            for question, metadata, distance in zip(documents, metadatas, distances):
                similarity = max(0.0, min(1.0, float(1 - distance)))
                meta = metadata or {}
                retrieved.append(
                    RetrievalItem(
                        question=question or meta.get("question", ""),
                        answer=meta.get("answer", ""),
                        category=meta.get("category", "general"),
                        similarity=similarity,
                    )
                )
            return retrieved
        except Exception:
            return []

    def generate_answer(self, user_question: str, threshold: float = 0.75) -> dict:
        if self._is_greeting(user_question):
            return {
                "answer": "Hello! How can I help you with college enquiries today?",
                "confidence": 1.0,
                "category": "greeting",
                "matched_question": None,
                "related_questions": [],
            }
        context_items = self.retrieve_context(user_question, top_k=3)
        if not context_items:
            return {
                "answer": "I'm sorry, I couldn't find relevant information in our college database.",
                "confidence": 0.0,
                "category": "unknown",
                "matched_question": None,
                "related_questions": [],
            }

        best_item = max(context_items, key=lambda x: x.similarity)
        sim = best_item.similarity
        if sim < threshold:
            return {
                "answer": "I'm sorry, I couldn't find relevant information in our college database.",
                "confidence": round(sim, 2),
                "category": "unknown",
                "matched_question": None,
                "related_questions": [],
            }

        context_text = "\n".join(
            [f"Q: {item.question} A: {item.answer}" for item in context_items]
        )
        prompt = f"""
You are a helpful assistant for college enquiries.
Use the following context to answer the question truthfully.

Context:
{context_text}

Question: {user_question}
Answer:
"""

        try:
            llm_response = self._get_llm()(prompt, max_length=150, num_return_sequences=1)[0][
                "generated_text"
            ].strip()
            answer_text = self._strip_prompt(prompt, llm_response)
            if sim >= 0.9:
                answer_text = best_item.answer
            elif not self._uses_context(answer_text, best_item.answer):
                answer_text = best_item.answer
        except Exception:
            answer_text = best_item.answer

        return {
            "answer": answer_text,
            "confidence": round(sim, 2),
            "category": best_item.category,
            "matched_question": best_item.question,
            "related_questions": [
                item.question for item in context_items if item.question != best_item.question
            ],
        }

    def chat(self, user_question: str) -> dict:
        return self.generate_answer(user_question)

    @staticmethod
    def _is_greeting(text: str) -> bool:
        normalized = text.strip().lower()
        greetings = {
            "hi",
            "hello",
            "hey",
            "good morning",
            "good afternoon",
            "good evening",
            "namaste",
            "hola",
        }
        return normalized in greetings

    @staticmethod
    def _uses_context(answer: str, context_answer: str) -> bool:
        answer_lower = answer.lower()
        context_lower = context_answer.lower()
        if not answer_lower:
            return False
        shared_tokens = {
            token
            for token in context_lower.split()
            if token.isalpha() and token in answer_lower
        }
        return len(shared_tokens) >= 2

    def _keyword_match(self, text: str) -> dict | None:
        tokens = self._tokenize(text)
        if not tokens:
            return None
        best = None
        best_score = 0.0
        for item in self.qa_data:
            question = item.get("question", "")
            q_tokens = self._tokenize(question)
            if not q_tokens:
                continue
            overlap = len(tokens & q_tokens) / max(1, len(tokens))
            if overlap > best_score:
                best_score = overlap
                best = item
        if best and best_score >= 0.34:
            return best
        return None

    @staticmethod
    def _tokenize(text: str) -> set[str]:
        stopwords = {
            "the",
            "is",
            "are",
            "a",
            "an",
            "of",
            "in",
            "for",
            "to",
            "what",
            "which",
            "does",
            "do",
            "at",
            "and",
        }
        normalized = text.lower().replace("fullform", "full form")
        tokens = set(re.findall(r"[a-z0-9]+", normalized))
        return {token for token in tokens if token not in stopwords}

    @staticmethod
    def _strip_prompt(prompt: str, generated: str) -> str:
        if "Answer:" in generated:
            return generated.split("Answer:")[-1].strip()
        if generated.startswith(prompt):
            return generated[len(prompt):].strip()
        return generated

    @staticmethod
    def _build_llm_pipeline(model_name: str):
        try:
            return pipeline("text2text-generation", model=model_name)
        except KeyError:
            return pipeline("text-generation", model=model_name)

    def _get_llm(self):
        if self.llm is not None:
            return self.llm
        self.llm = self._build_llm_pipeline(self.llm_name)
        return self.llm

    def _init_vector_store(self, reset_collection: bool = False) -> None:
        self.vector_db_path.mkdir(parents=True, exist_ok=True)
        self.vector_client = chromadb.PersistentClient(path=str(self.vector_db_path))

        if reset_collection:
            try:
                self.vector_client.delete_collection(name=self.collection_name)
            except Exception:
                pass

        self.collection = self.vector_client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )