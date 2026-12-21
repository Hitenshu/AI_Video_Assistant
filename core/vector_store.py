
import os
from dotenv import load_dotenv

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

load_dotenv()

# ChromaDB settings
CHROMA_DIR = "vector_db"
COLLECTION_NAME = "video_transcript"

# Embedding model from .env
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2"
)


def get_embeddings():
    """Load the embedding model."""

    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"}
    )


def build_vector_store(transcript):
    """Split transcript and store its embeddings in ChromaDB."""

    if not transcript or not transcript.strip():
        raise ValueError("Transcript is empty.")

    print("Building vector store...")

    # Divide transcript into smaller chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150
    )

    chunks = splitter.split_text(transcript)

    # Convert chunks into documents
    documents = [
        Document(
            page_content=chunk,
            metadata={"chunk_index": i}
        )
        for i, chunk in enumerate(chunks)
    ]

    embeddings = get_embeddings()

    # Remove previous transcript data from this collection
    old_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR
    )

    old_store.delete_collection()

    # Store the new transcript
    vector_store = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=CHROMA_DIR
    )

    print("Vector store created successfully.")

    return vector_store


def load_vector_store():
    """Load an existing ChromaDB vector store."""

    embeddings = get_embeddings()

    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR
    )


def get_retriever(vector_store, k=4):
    """Retrieve the most relevant transcript chunks."""

    return vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k}
    )
