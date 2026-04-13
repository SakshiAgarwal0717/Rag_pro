import re
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader


def clean_text(text: str) -> str:
    """Clean extracted text by removing extra whitespace."""
    cleaned_text = re.sub(r"\s+", " ", text or "")
    return cleaned_text.strip()


def load_resume_text(pdf_path: str) -> str:
    """Load text from a PDF resume using PyPDFLoader."""
    path = Path(pdf_path)
    if not path.exists():
        raise ValueError(f"Resume file not found: {pdf_path}")

    loader = PyPDFLoader(str(path))
    pages = loader.load()

    if not pages:
        raise ValueError("No readable content found in the uploaded PDF.")

    combined_text = " ".join(page.page_content for page in pages if page.page_content)
    cleaned_text = clean_text(combined_text)

    if not cleaned_text:
        raise ValueError("The uploaded resume appears to be empty after text extraction.")

    return cleaned_text
