"""Inspect retrieval alone (no LLM needed): show the top-k chunks and similarity scores for a few questions.

Usage:  python -m scripts.check_retrieval ["your question" ...]
"""

import sys

from src import config
from src.rag import CHAPTER_QUERY_RE, RAGAssistant, source_label

DEFAULT_QUESTIONS = [
    "What are the main ideas in chapter 3 of the LLM fundamentals notes?",
    "What is the difference between fine-tuning and RAG?",
    "Which vector databases are mentioned?",
    "What is chain-of-thought prompting?",
    "Who won the 2022 football World Cup?",
]


def main() -> None:
    store = RAGAssistant.load_vector_store()
    for question in sys.argv[1:] or DEFAULT_QUESTIONS:
        print(f"\nQ: {question}")
        match = CHAPTER_QUERY_RE.search(question)  # same chapter filter as RAGAssistant.retrieve
        search_filter = {"chapter_num": int(match.group(1))} if match else None
        if search_filter:
            print(f"  (metadata filter: {search_filter})")
        for doc, score in store.similarity_search_with_relevance_scores(question, k=config.TOP_K, filter=search_filter):
            chapter = doc.metadata.get("chapter") or "-"
            body = " ".join(doc.page_content.split("\n", 1)[-1].split())[:60]
            print(f"  {score:.2f}  {source_label(doc):34} {chapter[:40]:40} {body}...")


if __name__ == "__main__":
    main()
