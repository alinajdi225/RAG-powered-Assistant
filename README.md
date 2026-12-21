# 📝 Chat with Your Notes: a local RAG assistant

Ask questions about your own PDF and text notes, and get answers grounded in those notes, with sources.
Everything runs **locally and for free**: sentence-transformers for embeddings, ChromaDB as the vector store,
and Llama 3.1 8B via Ollama for generation.

![Gradio chat UI](screenshots/gradio_chat.png)

## Features

- **Full RAG pipeline:** load → split → embed → store → retrieve → generate
- **PDF and TXT/MD support:** PDFs are read page by page with PyMuPDF, so answers can cite page numbers
- **Source citations:** the model cites the passages it used (`[1]`, `[2]`), and the app lists exactly those passages with their file and page
- **Follow-up questions:** chat history is used to rewrite follow-ups ("explain it more simply") into standalone questions before retrieval
- **Chapter- and file-aware retrieval:** "What are the main ideas in chapter 3 of the LLM fundamentals notes?" searches only that chapter of that file (see [How it works](#how-it-works))
- **Grounded answers:** the model is told to answer only from the retrieved context and to say so when the notes don't contain the answer
- **Two interfaces:** a Gradio web chat and a terminal CLI with a `--debug` mode that shows the retrieved chunks
- **Automated retrieval tests:** `pytest` checks that sample questions still find the right file and chapter after changes to chunking or embeddings

## Tech stack

| Step | Tool |
|---|---|
| PDF → text | [PyMuPDF](https://pymupdf.readthedocs.io/) |
| Chunking | LangChain `RecursiveCharacterTextSplitter` |
| Embeddings | [sentence-transformers](https://www.sbert.net/) `all-MiniLM-L6-v2` (384-dim, runs on CPU) |
| Vector store | [ChromaDB](https://www.trychroma.com/) (persistent, cosine similarity) |
| LLM | [Ollama](https://ollama.com/) `llama3.1:8b` (temperature 0.1) |
| Orchestration | LangChain core components |
| UI | [Gradio](https://www.gradio.app/) + CLI |

## How it works

```mermaid
flowchart LR
    subgraph Indexing["Indexing (python -m src.ingest)"]
        A[PDF / TXT notes] -->|PyMuPDF| B[Pages of text]
        B -->|split 800 chars, 100 overlap<br/>+ chapter header| C[Chunks]
        C -->|all-MiniLM-L6-v2| D[(ChromaDB)]
    end
    subgraph Query["Answering a question"]
        Q[Question + chat history] -->|LLM rewrites follow-ups| S[Standalone question]
        S -->|embed + top-4 search| D
        D --> R[Relevant chunks]
        R --> P[Prompt: rules + context + question]
        P -->|llama3.1:8b via Ollama| ANS[Answer + sources]
    end
```

### 1. Indexing: [`src/ingest.py`](src/ingest.py)

1. **Load:** each PDF page becomes one document, with `source` and `page` metadata. Text is NFKC-normalized, which turns PDF ligatures like `ﬁ` back into `fi` so words embed correctly.
2. **Split:** `RecursiveCharacterTextSplitter` cuts the text into ~800-character chunks with 100 characters of overlap. It splits on paragraphs first, then sentences, then words.
3. **Contextual chunk headers:** each chunk is prefixed with `Source: <file> | Chapter N: <title>`, and the chapter number is stored as metadata.
4. **Embed and store:** chunks are embedded with `all-MiniLM-L6-v2` (normalized vectors) and saved to a persistent ChromaDB collection that uses cosine distance. Re-running the script rebuilds the collection, so it never creates duplicates.

### 2. Answering: [`src/rag.py`](src/rag.py)

1. **Rewrite:** if there is chat history, the LLM rewrites the follow-up into a standalone question. For example, *"Which one would you pick?"* becomes *"Which vector database would you pick for a local prototype?"*. Without this step, retrieval would search for "which one".
2. **Retrieve:** the question is embedded and the top-4 most similar chunks are fetched. If the question mentions a chapter ("chapter 3") and/or a notes file ("the LLM fundamentals notes" or `llm_fundamentals.pdf`), a **metadata filter** restricts the search to those chunks. Both conditions are combined with Chroma's `$and`. If that returns nothing (for example, the file has no chapter 9), the search falls back to the file only, then to no filter.
3. **Augment:** a system prompt with grounding rules, the recent chat history, and the numbered context chunks plus the question are combined into the prompt. For a follow-up, the rewritten question is added next to the original, so a request like *"explain it more simply"* is applied to the right topic.
4. **Generate:** `llama3.1:8b` answers at low temperature and cites the numbered chunks it used, for example `[1]` or `[2][3]`. The app lists only the cited chunks as sources, numbered the same way, or all retrieved chunks if the model cited none.
5. **Detect "not found":** when the model says the notes don't contain the answer, no sources are shown. The check matches the refusal anywhere in the answer and in common variants ("Sorry, I couldn't find any information about X in your notes"), not only an exact sentence. An answer that cites passages still counts as found, even if part of the question isn't covered.

### Why the chapter handling was needed

While testing retrieval, I found that *"What are the main ideas in chapter 3?"* returned chunks from the wrong chapters. Embeddings encode **meaning**, not **document structure**, and a chunk from the middle of chapter 3 never mentions "chapter 3". I fixed it in two layers:

| Approach | Top-4 chunks for "main ideas in chapter 3 of the LLM notes" |
|---|---|
| Plain chunks | 0 of 4 from chapter 3 |
| + contextual chunk headers | 1 of 4 from chapter 3 |
| + metadata filter on `chapter_num` | **4 of 4 from chapter 3** |

The chapter filter alone wasn't enough, though. Every sample file has a "Chapter 3", so *"Summarize chapter 3 of the prompt engineering notes"* returned 3 of 4 chunks from chapter 3 of the **LLM fundamentals** notes. The question now also filters on the file it names (`chapter_num` **and** `source`), which returns only the prompt engineering chunk.

You can reproduce this with `python -m scripts.check_retrieval`, which shows retrieval results, similarity scores and the filter used, without calling the LLM. The same cases are automated in the [tests](#testing).

## Project structure

```
├── data/                          # sample notes (2 PDFs, 2 TXT); put your own files here
├── src/
│   ├── config.py                  # all settings (overridable via .env)
│   ├── ingest.py                  # load → split → embed → store
│   ├── rag.py                     # rewrite → retrieve → augment → generate
│   ├── app.py                     # Gradio web UI
│   └── cli.py                     # terminal chat
├── scripts/
│   ├── make_sample_pdfs.py        # builds the sample PDFs in data/
│   ├── check_retrieval.py         # inspect retrieval + scores (no LLM)
│   └── run_sample_questions.py    # runs test conversations → docs/sample_outputs.md
├── tests/
│   └── test_retrieval.py          # filter, "not found" and retrieval-quality tests (pytest)
├── docs/sample_outputs.md         # generated answers to the sample questions
├── screenshots/
├── requirements.txt
└── .env.example
```

## Setup

**Requirements:** Python 3.10–3.12, and [Ollama](https://ollama.com/download). A GPU is recommended for Ollama but not required. The embedding model runs fine on CPU.

```bash
# 1. Get the code
git clone https://github.com/alinajdi225/RAG-powered-Assistant.git
cd RAG-powered-Assistant

# 2. Install Ollama, then download the model (~4.9 GB)
ollama pull llama3.1:8b

# 3. Create a virtual environment and install dependencies
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt

# 4. Index the notes in data/
python -m src.ingest
```

To use a smaller or different model, pull it and set it in `.env` (copy `.env.example`):

```bash
ollama pull llama3.2:3b
echo OLLAMA_MODEL=llama3.2:3b > .env
```

## Usage

**Web UI:**

```bash
python -m src.app
# open http://127.0.0.1:7860
```

**CLI:**

```bash
python -m src.cli            # chat in the terminal (/reset clears history, /exit quits)
python -m src.cli --debug    # also print the rewritten question and the retrieved chunks
```

**Use your own notes:** put PDF / TXT / MD files in `data/` (or another folder) and re-index:

```bash
python -m src.ingest                  # data/
python -m src.ingest --data my_notes  # any folder
```

## Testing

```bash
python -m pytest
```

The tests in [`tests/test_retrieval.py`](tests/test_retrieval.py) don't need Ollama:

- **Filters:** which metadata filters a question produces. For example, a topic like "RAG" must not be mistaken for the file `rag_explained.pdf`.
- **"Not found" and citations:** refusal variants are detected, and only valid cited passages are listed as sources.
- **Retrieval quality:** questions run against the real index. Questions naming a chapter and a file must return only chunks from that chapter of that file. For plain questions, the expected chapter must be in the top 3 results.

Run them after changing chunking, chunk headers, the embedding model or `TOP_K`, to catch a drop in retrieval quality. The retrieval tests are skipped if the index hasn't been built yet (`python -m src.ingest`).

## Sample questions and outputs

**1. Question about a specific chapter** (a metadata filter limits the search to chapter 3 of that file)

> **Q:** What are the main ideas in chapter 3 of the LLM fundamentals notes?
>
> **A:** The main ideas of Chapter 3 are:
> - Transformers replaced RNNs because self-attention processes all tokens in parallel and captures long-range relationships [1]
> - Multi-head attention and positional encodings are the other essential ingredients [1]
> - A Transformer block combines multi-head attention with a feed-forward network, residual connections, and layer normalization [1]
> - There are three main families of Transformers: encoder-only (e.g. BERT), decoder-only (e.g. GPT, Llama, Mistral) and encoder-decoder (e.g. T5) [1]
>
> *Sources: [1] llm_fundamentals.pdf (p. 2)*

**2. Follow-up question** ("which one" is rewritten into a standalone question before retrieval)

> **Q:** Which vector databases are mentioned in my notes?
>
> **A:** ChromaDB, FAISS, Pinecone, Weaviate, Qdrant, Milvus, pgvector (a PostgreSQL extension)
>
> **Q:** Which one would you pick for a quick local prototype, and why?
> *Rewritten for retrieval:* Which vector database would you pick for a quick local prototype, and why?
>
> **A:** Based on your notes, I would pick ChromaDB for a quick local prototype. The reason is that it is described as "very easy to start with" and "runs locally", which suggests that it has a low barrier to entry and can be set up quickly. [1]
>
> *Sources: [1] embeddings_and_vector_search.txt*

**3. Question not covered by the notes** (the assistant refuses instead of using outside knowledge)

> **Q:** Who won the 2022 football World Cup?
>
> **A:** I couldn't find that in your notes.

All six test conversations, generated with `python -m scripts.run_sample_questions`, are in [docs/sample_outputs.md](docs/sample_outputs.md).

## Screenshots

| Chapter-specific question | Comparing two concepts |
|---|---|
| ![Chapter 3 question](screenshots/gradio_chat.png) | ![Fine-tuning vs RAG](screenshots/fine_tuning_vs_rag.png) |
| **Listing items across the notes** | **Explaining a process** |
| ![Vector databases](screenshots/vector_databases.png) | ![RAG pipeline steps](screenshots/rag_pipeline_steps.png) |

Follow-up questions and questions the notes can't answer are shown in [Sample questions and outputs](#sample-questions-and-outputs).

## Configuration

All settings live in [`src/config.py`](src/config.py) and can be overridden in `.env`:

| Variable | Default | Meaning |
|---|---|---|
| `OLLAMA_MODEL` | `llama3.1:8b` | Ollama model used for rewriting and answering |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model (re-run ingest after changing it) |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `800` / `100` | Chunking, in characters |
| `TOP_K` | `4` | Number of chunks retrieved per question |
| `TEMPERATURE` | `0.1` | Low temperature for factual answers |
| `OLLAMA_CPU_ONLY` | `false` | Run the model on the CPU only (slower, but avoids GPU problems) |
| `MAX_HISTORY_TURNS` | `4` | Chat turns kept for follow-up questions |

## Limitations and ideas for improvement

- Scanned PDFs (images only) have no extractable text and would need OCR.
- Chapter detection expects headings like `Chapter 3: Title`. Other heading styles would need another pattern.
- Possible next steps: hybrid search (BM25 + vectors), a cross-encoder re-ranker, streaming responses, uploading files from the UI, and automatic evaluation with RAGAS.

## What I learned

- Retrieval quality decides answer quality. Most of the debugging happened in the retrieval step, before the LLM was involved at all.
- Embeddings capture meaning, not structure. Questions about document structure ("chapter 3") need metadata.
- Chat needs query rewriting. Follow-up questions are often useless as search queries on their own.
- A clear "say you don't know" instruction plus low temperature keeps a local 8B model grounded in the notes.
- Every fix needs a test. Automated retrieval checks make it safe to change chunking or embeddings without silently breaking questions that used to work.
