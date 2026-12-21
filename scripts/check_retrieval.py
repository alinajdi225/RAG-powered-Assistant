"""Inspect retrieval alone (no LLM needed): show the top-k chunks and similarity scores for a few questions.

Usage:  python -m scripts.check_retrieval ["your question" ...]

For automated pass/fail checks of the same retrieval, run:  python -m pytest
"""

import sys

from src import config
from src.rag import RAGAssistant, search_filters, source_label

DEFAULT_QUESTIONS = [
    "What are the main ideas in chapter 3 of the LLM fundamentals notes?",
    "Summarize chapter 3 of the prompt engineering notes",
    "What is the difference between fine-tuning and RAG?",
    "Which vector databases are mentioned?",
    "What is chain-of-thought prompting?",
    "Who won the 2022 football World Cup?",
]


def main() -> None:
    store = RAGAssistant.load_vector_store()
    files = sorted({m["source"] for m in store._collection.get(include=["metadatas"])["metadatas"]})
    for question in sys.argv[1:] or DEFAULT_QUESTIONS:
        print(f"\nQ: {question}")
        # same filters, in the same order, as RAGAssistant.retrieve: the first one that returns chunks is used
        results, search_filter = [], None
        for search_filter in search_filters(question, files):
            results = store.similarity_search_with_relevance_scores(question, k=config.TOP_K, filter=search_filter)
            if results:
                break
        if not results:
            search_filter = None
            results = store.similarity_search_with_relevance_scores(question, k=config.TOP_K)
        if search_filter:
            print(f"  (metadata filter: {search_filter})")
        for doc, score in results:
            chapter = doc.metadata.get("chapter") or "-"
            body = " ".join(doc.page_content.split("\n", 1)[-1].split())[:60]
            print(f"  {score:.2f}  {source_label(doc):34} {chapter[:40]:40} {body}...")


if __name__ == "__main__":
    main()
