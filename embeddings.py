import hashlib
from functools import lru_cache
from pathlib import Path
from typing import List

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:  # Backward-compatible fallback for environments missing langchain-huggingface
    from langchain_community.embeddings import HuggingFaceEmbeddings


EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def get_text_splitter() -> RecursiveCharacterTextSplitter:
    """Create a text splitter for chunking resume text."""
    return RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        separators=["\n\n", "\n", ".", " ", ""],
    )


@lru_cache(maxsize=1)
def get_embedding_model() -> HuggingFaceEmbeddings:
    """Load the sentence-transformer embeddings model."""
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)


def split_resume_text(resume_text: str) -> List[str]:
    """Split resume text into smaller chunks."""
    splitter = get_text_splitter()
    chunks = splitter.split_text(resume_text)
    return [chunk.strip() for chunk in chunks if chunk and chunk.strip()]


def create_resume_documents(resume_text: str) -> List[Document]:
    """Split resume text into LangChain documents."""
    splitter = get_text_splitter()
    documents = splitter.create_documents([resume_text])
    return [doc for doc in documents if doc.page_content and doc.page_content.strip()]


def create_and_save_vectorstore(
    documents: List[Document],
    vectorstore_dir: str,
) -> FAISS:
    """Create a FAISS vector store from LangChain documents and save it locally."""
    if not documents:
        raise ValueError("No resume chunks were created for vector storage.")

    embeddings = get_embedding_model()
    vectorstore = FAISS.from_documents(documents, embedding=embeddings)

    store_path = Path(vectorstore_dir)
    store_path.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(store_path))
    return vectorstore


def get_resume_store_path(base_vectorstore_dir: str, resume_text: str) -> Path:
    """Create a stable subdirectory path for a specific resume."""
    resume_hash = hashlib.md5(resume_text.encode("utf-8")).hexdigest()
    return Path(base_vectorstore_dir) / resume_hash


def load_vectorstore(vectorstore_dir: str) -> FAISS:
    """Load an existing FAISS vector store from disk."""
    store_path = Path(vectorstore_dir)
    if not store_path.exists():
        raise ValueError("Vector store directory does not exist.")

    embeddings = get_embedding_model()
    return FAISS.load_local(
        str(store_path),
        embeddings,
        allow_dangerous_deserialization=True,
    )


def retrieve_relevant_chunks(
    vectorstore: FAISS,
    query: str,
    top_k: int = 4,
) -> List[Document]:
    """Retrieve top-k relevant resume chunks for the job description."""
    if not query or not query.strip():
        raise ValueError("Query for retrieval cannot be empty.")

    return vectorstore.similarity_search(query, k=top_k)
