"""
app.py
Streamlit UI: ask a question in any language, get an answer grounded in
your ingested documents, in the same language you asked in.

Run:
    streamlit run app.py

Requires a free Hugging Face access token set as an environment variable:
    export HF_TOKEN=hf_xxxxxxxxxxxx     (Linux/Mac)
    setx HF_TOKEN hf_xxxxxxxxxxxx       (Windows)

Get a free token at: https://huggingface.co/settings/tokens
"""

import os
import tempfile
from dotenv import load_dotenv
import chromadb
from sentence_transformers import SentenceTransformer
from huggingface_hub import InferenceClient
from faster_whisper import WhisperModel
import streamlit as st

load_dotenv(override=True)  # reads HF_TOKEN from a local .env file, if present

DB_DIR = "chroma_db"
COLLECTION_NAME = "docs"
EMBED_MODEL = "intfloat/multilingual-e5-base"
LLM_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
WHISPER_MODEL_SIZE = "base"  # tiny / base / small — bigger = more accurate, slower
TOP_K = 4


@st.cache_resource
def load_whisper():
    # CPU-friendly settings; runs locally, no internet needed after first download
    return WhisperModel(WHISPER_MODEL_SIZE, device="cpu", compute_type="int8")


def transcribe_audio(audio_bytes: bytes) -> str:
    whisper_model = load_whisper()
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name
    try:
        segments, info = whisper_model.transcribe(tmp_path)
        text = " ".join(segment.text for segment in segments).strip()
        return text
    finally:
        os.unlink(tmp_path)


@st.cache_resource
def load_resources():
    embedder = SentenceTransformer(EMBED_MODEL)
    client = chromadb.PersistentClient(path=DB_DIR)
    try:
        collection = client.get_collection(COLLECTION_NAME)
    except Exception:
        collection = None
    hf_token = os.environ.get("HF_TOKEN")
    llm_client = (
        InferenceClient(model=LLM_MODEL, token=hf_token, provider="auto")
        if hf_token
        else None
    )
    return embedder, collection, llm_client


def retrieve(question: str, embedder, collection, k: int = TOP_K):
    query_vec = embedder.encode([f"query: {question}"], normalize_embeddings=True)[0].tolist()
    results = collection.query(query_embeddings=[query_vec], n_results=k)
    docs = results["documents"][0] if results["documents"] else []
    metas = results["metadatas"][0] if results["metadatas"] else []
    return docs, metas


def build_prompt(question: str, chunks: list[str]) -> str:
    context = "\n\n---\n\n".join(chunks)
    return f"""You are a helpful assistant answering questions about the documents below.

Rules:
- Answer ONLY using the information in the context below. Do not use outside knowledge.
- If the answer is not in the context, say clearly that the documents don't contain that information.
- Respond in the SAME language the question was asked in.
- Be concise and direct.

Context:
{context}

Question: {question}

Answer:"""


def main():
    st.set_page_config(page_title="Indic Document Q&A", page_icon="📄")
    st.title("📄 Ask your documents — in any Indian language")
    st.caption("Free, local, open-source RAG pipeline. No paid API required.")

    embedder, collection, llm_client = load_resources()

    if collection is None:
        st.error(
            "No documents ingested yet. Put PDFs in the `documents/` folder and run "
            "`python ingest.py` first, then restart this app."
        )
        return

    if llm_client is None:
        st.warning(
            "No HF_TOKEN found. Set the environment variable HF_TOKEN with a free "
            "Hugging Face access token (from huggingface.co/settings/tokens) and restart."
        )

    question = st.text_input("Ask a question about your documents (any language):")

    st.markdown("**Or ask by voice:**")
    audio_value = st.audio_input("Record your question")

    if audio_value is not None:
        with st.spinner("Transcribing audio..."):
            transcribed = transcribe_audio(audio_value.read())
        st.info(f"Transcribed question: {transcribed}")
        question = transcribed

    if st.button("Ask") and question.strip():
        with st.spinner("Searching documents..."):
            chunks, metas = retrieve(question, embedder, collection)

        if not chunks:
            st.warning("No relevant content found in the documents.")
            return

        with st.expander("Retrieved context (for transparency)"):
            for c, m in zip(chunks, metas):
                st.markdown(f"**Source:** {m.get('source')} (chunk {m.get('chunk_index')})")
                st.write(c)
                st.divider()

        if llm_client is None:
            st.info("Set HF_TOKEN to generate an answer. Showing retrieved context only above.")
            return

        prompt = build_prompt(question, chunks)
        with st.spinner("Generating answer..."):
            try:
                response = llm_client.chat_completion(
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=500,
                    temperature=0.2,
                )
                answer = response.choices[0].message.content
            except Exception as e:
                st.error(f"Error calling the LLM: {e}")
                return

        st.subheader("Answer")
        st.write(answer)


if __name__ == "__main__":
    main()