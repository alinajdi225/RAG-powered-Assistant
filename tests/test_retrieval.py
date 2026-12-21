"""Automated checks for retrieval and answer post-processing.

Run:  python -m pytest

- The filter and "not found" tests are pure logic and run instantly.
- The retrieval tests search the real ChromaDB index (no LLM needed) and check that each question finds
  the file and chapter it should. Run them after changing chunking, headers, embeddings or TOP_K to catch
  a drop in retrieval quality. They are skipped if the index has not been built (python -m src.ingest).
"""

import pytest
from langchain_core.documents import Document

from src.rag import NOT_FOUND_MESSAGE, RAGAssistant, RAGResult, search_filters, source_label

FILES = ["embeddings_and_vector_search.txt", "llm_fundamentals.pdf", "prompt_engineering.txt", "rag_explained.pdf"]


# ---------- metadata filters ----------

@pytest.mark.parametrize(
    "question, expected",
    [
        (
            "What are the main ideas in chapter 3 of the LLM fundamentals notes?",
            [
                {"$and": [{"chapter_num": 3}, {"source": "llm_fundamentals.pdf"}]},
                {"source": "llm_fundamentals.pdf"},
                {"chapter_num": 3},
            ],
        ),
        (
            "Summarize ch. 2 of prompt_engineering.txt",
            [
                {"$and": [{"chapter_num": 2}, {"source": "prompt_engineering.txt"}]},
                {"source": "prompt_engineering.txt"},
                {"chapter_num": 2},
            ],
        ),
        ("What does the RAG explained file say about chunking?", [{"source": "rag_explained.pdf"}]),
        ("What is in chapter 4?", [{"chapter_num": 4}]),
        # naming a topic is not naming a file: "RAG" alone must not filter to rag_explained.pdf
        ("What is the difference between fine-tuning and RAG?", []),
    ],
)
def test_search_filters(question, expected):
    assert search_filters(question, FILES) == expected


# ---------- "not found" detection and cited sources ----------

DOCS = [
    Document(page_content="a", metadata={"source": "notes.pdf", "page": 1}),
    Document(page_content="b", metadata={"source": "notes.txt"}),
]


@pytest.mark.parametrize(
    "answer, found, sources",
    [
        (NOT_FOUND_MESSAGE, False, []),
        ("Sorry, I couldn't find that in your notes.", False, []),  # words before the sentence
        ("I couldn\u2019t find any information about the World Cup in your notes.", False, []),  # variant + curly '
        ("I could not find this in the notes.", False, []),
        ("X is Y [2]. I couldn't find details about Z in your notes.", True, ["[2] notes.txt"]),  # partly answered
        ("X is Y [2][1]. Also Z [2].", True, ["[2] notes.txt", "[1] notes.pdf (p. 1)"]),  # only cited, no repeats
        ("X is Y.", True, ["[1] notes.pdf (p. 1)", "[2] notes.txt"]),  # no citations: fall back to all passages
        ("X is Y [7].", True, ["[1] notes.pdf (p. 1)", "[2] notes.txt"]),  # out-of-range citation is ignored
    ],
)
def test_found_and_sources(answer, found, sources):
    result = RAGResult(answer=answer, standalone_question="q", documents=DOCS)
    assert result.found is found
    assert result.sources == sources


# ---------- retrieval quality on the sample notes ----------

# Questions that name a chapter and a file: the filter must keep EVERY result inside that chapter of that file.
FILTERED_CASES = [
    ("What are the main ideas in chapter 3 of the LLM fundamentals notes?", "llm_fundamentals.pdf", 3),
    ("Summarize chapter 3 of the prompt engineering notes", "prompt_engineering.txt", 3),
    ("What does chapter 4 of the RAG explained notes cover?", "rag_explained.pdf", 4),
]

# Plain semantic search: the expected chapter must be among the TOP_N best results.
TOP_N = 3
SEMANTIC_CASES = [
    ("What is chain-of-thought prompting?", "prompt_engineering.txt", 3),
    ("Which vector databases are mentioned?", "embeddings_and_vector_search.txt", 4),
    ("How is cosine similarity used to compare embeddings?", "embeddings_and_vector_search.txt", 2),
    ("How do tokenizers split text into tokens?", "llm_fundamentals.pdf", 2),
    ("How should I choose the chunk size and overlap?", "rag_explained.pdf", 3),
    ("How can I evaluate the quality of a RAG system?", "rag_explained.pdf", 5),
]


@pytest.fixture(scope="module")
def assistant():
    try:
        return RAGAssistant()
    except RuntimeError as error:  # empty or missing index
        pytest.skip(str(error))


def retrieved(assistant, question):
    docs = assistant.retrieve(question)
    details = "\n".join(f"  {source_label(d)} | {d.metadata['chapter']}" for d in docs)
    return [(d.metadata["source"], d.metadata["chapter_num"]) for d in docs], f"top results were:\n{details}"


@pytest.mark.parametrize("question, source, chapter", FILTERED_CASES)
def test_chapter_and_file_filter(assistant, question, source, chapter):
    found, details = retrieved(assistant, question)
    assert found and all(hit == (source, chapter) for hit in found), details


@pytest.mark.parametrize("question, source, chapter", SEMANTIC_CASES)
def test_semantic_search_ranks_expected_chapter(assistant, question, source, chapter):
    found, details = retrieved(assistant, question)
    assert (source, chapter) in found[:TOP_N], details
