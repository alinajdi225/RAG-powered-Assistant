"""Indexing pipeline: load -> split -> embed -> store.

Reads every PDF/TXT/MD file in the data folder, splits it into overlapping chunks,
embeds each chunk with a sentence-transformers model and stores everything in ChromaDB.

Usage:
    python -m src.ingest                 # index the default data/ folder
    python -m src.ingest --data my_notes # index another folder
"""

import argparse
import re
import unicodedata
from pathlib import Path

import pymupdf
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src import config


def get_embeddings() -> HuggingFaceEmbeddings:
    """The same embedding model must be used for indexing and for querying."""
    return HuggingFaceEmbeddings(
        model_name=config.EMBEDDING_MODEL,
        encode_kwargs={"normalize_embeddings": True},  # unit vectors -> cosine similarity
    )


def load_documents(data_dir: Path) -> list[Document]:
    """1. LOAD: turn each file into LangChain Documents (one per PDF page, one per text file)."""
    docs: list[Document] = []
    files = sorted(p for p in data_dir.rglob("*") if p.suffix.lower() in config.SUPPORTED_EXTENSIONS)

    for path in files:
        if path.suffix.lower() == ".pdf":
            with pymupdf.open(path) as pdf:  # PyMuPDF extracts the text of each page
                loaded = [
                    Document(page_content=clean(page.get_text()), metadata={"source": path.name, "page": page.number + 1})
                    for page in pdf
                ]
        else:
            loaded = [Document(page_content=clean(path.read_text(encoding="utf-8")), metadata={"source": path.name})]

        docs.extend(d for d in loaded if d.page_content.strip())
        print(f"  loaded {path.name}: {len(loaded)} page(s)")

    return docs


def clean(text: str) -> str:
    """NFKC turns PDF ligatures like "ﬁ" into plain "fi", so words embed and match normally."""
    return unicodedata.normalize("NFKC", text)


CHAPTER_RE = re.compile(r"^\s*(Chapter\s+\d+\s*[:.\-].*?)\s*$", re.IGNORECASE | re.MULTILINE)


def split_documents(docs: list[Document]) -> list[Document]:
    """2. SPLIT: cut documents into overlapping chunks. Paragraphs are tried first, then sentences, then words.

    Each chunk also gets a "contextual header" (file name + chapter it belongs to) prepended to its text.
    Embeddings capture meaning, not document structure, so without the header a question like
    "what are the main ideas in chapter 3?" cannot find chunks from the middle of chapter 3.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
        add_start_index=True,
    )

    chunks: list[Document] = []
    current_chapter: dict[str, str] = {}  # file -> chapter in effect (chapters can span several PDF pages)

    for doc in docs:
        source = doc.metadata["source"]
        headings = [(m.start(), m.group(1)) for m in CHAPTER_RE.finditer(doc.page_content)]
        chapter_at_page_start = current_chapter.get(source, "")

        for chunk in splitter.split_documents([doc]):
            start = chunk.metadata.pop("start_index")
            # chapter = last heading at/before the chunk's first line; otherwise the chapter carried over
            # from the previous page; otherwise the first heading inside the chunk (title + "Chapter 1" chunks)
            first_line_end = start + len(chunk.page_content.split("\n", 1)[0])
            before = [title for pos, title in headings if pos <= first_line_end]
            inside = [title for pos, title in headings if pos < start + len(chunk.page_content)]
            chapter = (before[-1] if before else "") or chapter_at_page_start or (inside[0] if inside else "")

            chunk.metadata["chapter"] = chapter
            number = re.search(r"\d+", chapter)
            chunk.metadata["chapter_num"] = int(number.group()) if number else 0
            header = f"Source: {source}" + (f" | {chapter}" if chapter else "")
            chunk.page_content = f"{header}\n{chunk.page_content}"
            chunks.append(chunk)

        if headings:
            current_chapter[source] = headings[-1][1]

    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = i
    return chunks


def build_vector_store(chunks: list[Document]) -> Chroma:
    """3 + 4. EMBED and STORE: embed every chunk and save the vectors to ChromaDB on disk.

    The collection is rebuilt from scratch on each run, so re-running never creates duplicates.
    """
    embeddings = get_embeddings()
    store = Chroma(
        collection_name=config.COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(config.CHROMA_DIR),
    )
    store.delete_collection()

    return Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=config.COLLECTION_NAME,
        persist_directory=str(config.CHROMA_DIR),
        collection_metadata={"hnsw:space": "cosine"},
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Index notes into ChromaDB.")
    parser.add_argument("--data", type=Path, default=config.DATA_DIR, help="folder with PDF/TXT/MD files")
    args = parser.parse_args()

    if not args.data.is_dir():
        raise SystemExit(f"Data folder not found: {args.data}")

    print(f"[1/3] Loading documents from {args.data} ...")
    docs = load_documents(args.data)
    if not docs:
        raise SystemExit("No PDF/TXT/MD files with text were found.")

    print(f"[2/3] Splitting {len(docs)} page(s) into chunks (size={config.CHUNK_SIZE}, overlap={config.CHUNK_OVERLAP}) ...")
    chunks = split_documents(docs)
    print(f"  created {len(chunks)} chunks")

    print(f"[3/3] Embedding with {config.EMBEDDING_MODEL} and storing in {config.CHROMA_DIR} ...")
    store = build_vector_store(chunks)
    print(f"Done. {store._collection.count()} chunks indexed in collection '{config.COLLECTION_NAME}'.")


if __name__ == "__main__":
    main()
