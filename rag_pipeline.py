import re
from functools import lru_cache
from typing import Dict, List

from langchain_core.prompts import PromptTemplate
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from embeddings import (
    create_resume_documents,
    create_and_save_vectorstore,
    get_resume_store_path,
    load_vectorstore,
)
from resume_parser import load_resume_text


PROMPT_TEMPLATE = """
You are an intelligent resume analyzer.

Context (from resume):
{context}

Job Description:
{input}

Tasks:
1. Extract key skills from the resume
2. Compare with job description
3. Calculate match percentage
4. Identify missing skills
5. Suggest improvements

Rules:
- Only use the provided context
- Do NOT hallucinate
- If data is missing, say "Not found"
- Keep output structured and concise

Output format:
Match Score: %
Skills Found:
Missing Skills:
Suggestions:
"""

PROMPT = PromptTemplate(
    template=PROMPT_TEMPLATE,
    input_variables=["context", "input"],
)

MODEL_NAME = "google/flan-t5-base"
KNOWN_SKILLS = {
    "python",
    "sql",
    "java",
    "c++",
    "machine learning",
    "deep learning",
    "nlp",
    "rag",
    "retrieval-augmented generation",
    "llm",
    "llms",
    "generative ai",
    "data science",
    "data analysis",
    "pandas",
    "numpy",
    "scikit-learn",
    "tensorflow",
    "pytorch",
    "langchain",
    "faiss",
    "streamlit",
    "transformers",
    "hugging face",
    "embeddings",
    "vector database",
    "vector databases",
    "neural networks",
    "classification",
    "sentiment analysis",
    "ner",
    "api",
    "git",
    "docker",
    "aws",
    "azure",
    "gcp",
}


@lru_cache(maxsize=1)
def get_tokenizer() -> AutoTokenizer:
    """Load and cache the tokenizer for the local generation model."""
    return AutoTokenizer.from_pretrained(MODEL_NAME)


@lru_cache(maxsize=1)
def get_model() -> AutoModelForSeq2SeqLM:
    """Load and cache the local sequence-to-sequence generation model."""
    return AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)


def generate_response(prompt: str, max_new_tokens: int = 256) -> str:
    """Generate text without relying on the transformers pipeline task registry."""
    tokenizer = get_tokenizer()
    model = get_model()

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=2048,
    )
    output_tokens = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
    )
    return tokenizer.decode(output_tokens[0], skip_special_tokens=True).strip()


def build_prompt(context: str, job_description: str) -> str:
    """Fill the analysis prompt with retrieved context and job description."""
    return PROMPT.format(
        context=context.strip() if context else "Not found",
        input=job_description.strip(),
    )


def parse_structured_output(raw_output: str) -> Dict[str, List[str] | str]:
    """Parse the LLM response into a structured dictionary."""
    response_text = raw_output.strip()

    match_score = "Not found"
    skills_found: List[str] = []
    missing_skills: List[str] = []
    suggestions: List[str] = []

    patterns = {
        "match_score": r"Match Score:\s*([^\n\r]*)",
        "skills_found": r"Skills Found:\s*(.*?)(?=\bMissing Skills:|\bSuggestions:|$)",
        "missing_skills": r"Missing Skills:\s*(.*?)(?=\bSuggestions:|$)",
        "suggestions": r"Suggestions:\s*(.*)$",
    }

    match = re.search(patterns["match_score"], response_text, flags=re.IGNORECASE)
    if match:
        extracted_score = match.group(1).strip()
        score_match = re.search(r"\b\d{1,3}\s*%?", extracted_score)
        if score_match:
            numeric_score = score_match.group(0).replace(" ", "")
            match_score = numeric_score if numeric_score.endswith("%") else f"{numeric_score}%"

    skills_match = re.search(patterns["skills_found"], response_text, flags=re.IGNORECASE | re.DOTALL)
    if skills_match:
        skills_found = normalize_list_items(skills_match.group(1))

    missing_match = re.search(patterns["missing_skills"], response_text, flags=re.IGNORECASE | re.DOTALL)
    if missing_match:
        missing_skills = normalize_list_items(missing_match.group(1))

    suggestions_match = re.search(patterns["suggestions"], response_text, flags=re.IGNORECASE | re.DOTALL)
    if suggestions_match:
        suggestions = normalize_list_items(suggestions_match.group(1))

    return {
        "match_score": match_score,
        "skills_found": skills_found or ["Not found"],
        "missing_skills": missing_skills or ["Not found"],
        "suggestions": suggestions or ["Not found"],
    }


def normalize_list_items(section_text: str) -> List[str]:
    """Convert comma-separated or line-based output into a clean list."""
    if not section_text:
        return []

    normalized_text = section_text.replace("\n", ",")
    parts = re.split(r",|\u2022|-|\d+\.", normalized_text)
    cleaned_items = []
    for item in parts:
        cleaned_item = item.strip(" :\t\r\n")
        if not cleaned_item:
            continue
        if cleaned_item.lower() in {"skills found", "missing skills", "suggestions", "match score"}:
            continue
        cleaned_items.append(cleaned_item)
    return cleaned_items


def extract_skills(text: str) -> List[str]:
    """Extract known skills from text using a simple deterministic matcher."""
    lowered_text = text.lower()
    matched_skills = []
    for skill in sorted(KNOWN_SKILLS):
        if skill in lowered_text:
            matched_skills.append(skill.title())
    return matched_skills


def calculate_match_score(found_skills: List[str], missing_skills: List[str]) -> str:
    """Calculate a simple overlap-based match percentage."""
    total_skills = len(found_skills) + len(missing_skills)
    if total_skills == 0:
        return "Not found"

    score = round((len(found_skills) / total_skills) * 100)
    return f"{score}%"


def build_fallback_analysis(context: str, job_description: str) -> Dict[str, List[str] | str]:
    """Create a deterministic fallback analysis when the model output is weak."""
    resume_skills = extract_skills(context)
    job_skills = extract_skills(job_description)

    found_skills = [skill for skill in resume_skills if skill in job_skills]
    missing_skills = [skill for skill in job_skills if skill not in resume_skills]

    suggestions: List[str] = []
    if missing_skills:
        suggestions.append(f"Add evidence of these skills if you have them: {', '.join(missing_skills[:5])}.")
    if not found_skills:
        suggestions.append("Highlight more relevant projects, tools, and achievements that match the job description.")
    suggestions.append("Use stronger resume bullets with measurable impact and role-specific keywords.")

    return {
        "match_score": calculate_match_score(found_skills, missing_skills),
        "skills_found": found_skills or ["Not found"],
        "missing_skills": missing_skills or ["Not found"],
        "suggestions": suggestions or ["Not found"],
    }


def merge_with_fallback(
    parsed_output: Dict[str, List[str] | str],
    fallback_output: Dict[str, List[str] | str],
) -> Dict[str, List[str] | str]:
    """Fill weak model outputs with deterministic fallback values."""
    merged_output = dict(parsed_output)

    if merged_output.get("match_score") in {"Not found", "%", ""}:
        merged_output["match_score"] = fallback_output["match_score"]

    if merged_output.get("skills_found") == ["Not found"]:
        merged_output["skills_found"] = fallback_output["skills_found"]

    if merged_output.get("missing_skills") == ["Not found"]:
        merged_output["missing_skills"] = fallback_output["missing_skills"]

    if merged_output.get("suggestions") == ["Not found"]:
        merged_output["suggestions"] = fallback_output["suggestions"]

    return merged_output


def analyze_resume_against_job(
    resume_path: str,
    job_description: str,
    vectorstore_dir: str,
    top_k: int = 4,
) -> Dict[str, List[str] | str]:
    """Run the end-to-end RAG flow for resume-job analysis."""
    if not job_description or not job_description.strip():
        raise ValueError("Job description cannot be empty.")

    resume_text = load_resume_text(resume_path)
    documents = create_resume_documents(resume_text)

    if not documents:
        raise ValueError("Could not split the resume into meaningful chunks.")

    resume_store_path = get_resume_store_path(vectorstore_dir, resume_text)
    if resume_store_path.exists():
        vectorstore = load_vectorstore(str(resume_store_path))
    else:
        vectorstore = create_and_save_vectorstore(documents, str(resume_store_path))

    retriever = vectorstore.as_retriever(search_kwargs={"k": top_k})

    retrieved_results = retriever.invoke(job_description)

    if not retrieved_results:
        return {
            "match_score": "0%",
            "skills_found": ["Not found"],
            "missing_skills": ["Not found"],
            "suggestions": ["No relevant resume sections were retrieved."],
            "matched_sections": [],
        }

    matched_sections = [doc.page_content for doc in retrieved_results]
    context = "\n\n".join(matched_sections)
    prompt = build_prompt(context=context, job_description=job_description)
    answer = generate_response(prompt)

    parsed_response = parse_structured_output(answer)
    fallback_response = build_fallback_analysis(context, job_description)
    final_response = merge_with_fallback(parsed_response, fallback_response)
    final_response["matched_sections"] = matched_sections
    final_response["raw_model_output"] = answer
    return final_response
