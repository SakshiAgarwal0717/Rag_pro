# RAG-based Resume Analyzer & Job Matcher

This project lets a user upload a resume PDF, paste a job description, and analyze the match using a Retrieval-Augmented Generation (RAG) pipeline.

## Features

- Upload resume in PDF format
- Extract and clean resume text using `PyPDFLoader`
- Split resume into chunks
- Create embeddings using `SentenceTransformers`
- Store and retrieve chunks with `FAISS`
- Compare resume context against a job description
- Generate:
  - Match score
  - Skills found
  - Missing skills
  - Suggestions to improve the resume
- Show top matched resume sections
- Cache models and vector stores for better performance

## Project Structure

```text
project/
|
|-- app.py
|-- resume_parser.py
|-- embeddings.py
|-- rag_pipeline.py
|-- utils.py
|-- requirements.txt
|
|-- data/
|-- vectorstore/
```

## How It Works

1. The user uploads a resume PDF.
2. The app extracts resume text using `PyPDFLoader`.
3. The text is split into chunks.
4. Each chunk is converted into embeddings.
5. The embeddings are stored in `FAISS`.
6. The job description is used as the retrieval query.
7. A LangChain retriever fetches the top relevant resume chunks.
8. The retrieved context and job description are sent to the local model.
9. The model returns structured analysis.

## Installation

```bash
pip install -r requirements.txt
```

## Run the App

```bash
streamlit run app.py
```

Then open the local Streamlit URL shown in the terminal.

## Notes

- The first run may take longer because the embedding and generation models may be downloaded locally.
- The app stores vector indexes in the `vectorstore/` folder.
- Uploaded files are saved in the `data/` folder.
- The code avoids deprecated `langchain.chains` imports so it works with newer LangChain versions.
