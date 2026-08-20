"""
ingest.py
Reads PDFs from ./documents, splits into chunks, embeds them with a
multilingual embedding model, and stores them in a local ChromaDB.

Usage:
    python ingest.py
"""

import os
import re
import glob
import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

DOCS_DIR = "documents"
DB_DIR = "chroma_db"
COLLECTION_NAME = "docs"
CHUNK_SIZE = 300       # words per chunk
CHUNK_OVERLAP = 50     # words of overlap between chunks
EMBED_MODEL = "intfloat/multilingual-e5-base"


def load_pdf_text(path: str) -> str:
    reader = PdfReader(path)
    text = []
    for page in reader.pages:
        page_text = page.extract_text() or ""
        text.append(page_text)
    return "\n".join(text)


def split_sentences(text: str):
    """
    Splits text into sentences. Handles standard punctuation (. ! ?) as well
    as the Devanagari danda (।) and double danda (॥) used as sentence
    terminators in Hindi, Marathi, and several other Indian languages.
    """
    # Normalize whitespace first
    text = re.sub(r"\s+", " ", text).strip()
    # Split, keeping the delimiter attached to the sentence
    sentences = re.split(r"(?<=[.!?।॥])\s+", text)
    return [s.strip() for s in sentences if s.strip()]


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP):
    """
    Groups whole sentences into chunks of roughly `chunk_size` words each,
    instead of cutting at an arbitrary word boundary. This keeps sentences
    (and the ideas in them) intact, which improves retrieval quality.
    Consecutive chunks share a small overlap (in sentences) for context
    continuity across chunk boundaries.
    """
    sentences = split_sentences(text)
    if not sentences:
        return []

    chunks = []
    current_sentences = []
    current_word_count = 0

    for sentence in sentences:
        sentence_word_count = len(sentence.split())
        if current_word_count + sentence_word_count > chunk_size and current_sentences:
            chunks.append(" ".join(current_sentences))
            # carry the last couple of sentences forward for overlap/context
            overlap_sentences = []
            overlap_words = 0
            for s in reversed(current_sentences):
                w = len(s.split())
                if overlap_words + w > overlap:
                    break
                overlap_sentences.insert(0, s)
                overlap_words += w
            current_sentences = overlap_sentences
            current_word_count = overlap_words

        current_sentences.append(sentence)
        current_word_count += sentence_word_count

    if current_sentences:
        chunks.append(" ".join(current_sentences))

    return chunks


def main():
    if not os.path.isdir(DOCS_DIR):
        os.makedirs(DOCS_DIR)
        print(f"Created '{DOCS_DIR}/' folder. Put your PDF files there and re-run this script.")
        return

    pdf_paths = glob.glob(os.path.join(DOCS_DIR, "*.pdf"))
    if not pdf_paths:
        print(f"No PDFs found in '{DOCS_DIR}/'. Add some PDF files and re-run.")
        return

    print(f"Found {len(pdf_paths)} PDF(s). Loading embedding model (first run downloads it, ~400MB)...")
    embedder = SentenceTransformer(EMBED_MODEL)

    client = chromadb.PersistentClient(path=DB_DIR)
    # Start fresh each time we re-ingest, to keep this simple
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = client.create_collection(COLLECTION_NAME)

    all_chunks = []
    all_ids = []
    all_metadatas = []

    for pdf_path in pdf_paths:
        fname = os.path.basename(pdf_path)
        print(f"Processing {fname}...")
        text = load_pdf_text(pdf_path)
        chunks = chunk_text(text)
        for i, chunk in enumerate(chunks):
            all_chunks.append(chunk)
            all_ids.append(f"{fname}-{i}")
            all_metadatas.append({"source": fname, "chunk_index": i})
        print(f"  -> {len(chunks)} chunks")

    if not all_chunks:
        print("No text extracted from PDFs (they may be scanned images). Nothing to ingest.")
        return

    print(f"Embedding {len(all_chunks)} chunks...")
    # e5 models expect a "passage: " prefix for documents being stored
    prefixed = [f"passage: {c}" for c in all_chunks]
    embeddings = embedder.encode(prefixed, show_progress_bar=True, normalize_embeddings=True)

    print("Storing in ChromaDB...")
    collection.add(
        ids=all_ids,
        embeddings=embeddings.tolist(),
        documents=all_chunks,
        metadatas=all_metadatas,
    )

    print(f"Done. Ingested {len(all_chunks)} chunks from {len(pdf_paths)} document(s) into '{DB_DIR}'.")


if __name__ == "__main__":
    main()