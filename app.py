from pathlib import Path

import streamlit as st

from rag_pipeline import analyze_resume_against_job
from utils import ensure_directories, format_list_output, save_uploaded_file


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
VECTORSTORE_DIR = PROJECT_ROOT / "vectorstore"


st.set_page_config(
    page_title="RAG Resume Analyzer & Job Matcher",
    page_icon="📄",
    layout="wide",
)


def render_results(result: dict) -> None:
    st.subheader("Analysis Results")

    match_score = result.get("match_score", "Not found")
    st.markdown(
        f"""
        <div style="padding: 1rem; border-radius: 0.75rem; background-color: #e8f5e9; border: 1px solid #81c784;">
            <h3 style="margin: 0; color: #1b5e20;">Match Score: {match_score}</h3>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### Skills Found")
        st.write(format_list_output(result.get("skills_found", [])))

    with col2:
        st.markdown("### Missing Skills")
        st.write(format_list_output(result.get("missing_skills", [])))

    st.markdown("### Suggestions")
    st.write(format_list_output(result.get("suggestions", [])))

    matched_sections = result.get("matched_sections", [])
    if matched_sections:
        st.markdown("### Top Matched Resume Sections")
        for index, section in enumerate(matched_sections, start=1):
            st.markdown(f"**Section {index}:** {section}")

    raw_model_output = result.get("raw_model_output")
    if raw_model_output:
        with st.expander("Debug: Raw Model Output"):
            st.code(raw_model_output)


def main() -> None:
    ensure_directories([DATA_DIR, VECTORSTORE_DIR])

    st.title("RAG-based Resume Analyzer & Job Matcher")
    st.write(
        "Upload a resume PDF, paste a job description, and analyze the fit using a retrieval-augmented pipeline."
    )

    uploaded_file = st.file_uploader("Upload Resume (PDF)", type=["pdf"])
    job_description = st.text_area(
        "Paste Job Description",
        height=250,
        placeholder="Enter the job description here...",
    )

    if st.button("Analyze", type="primary"):
        if uploaded_file is None:
            st.error("Please upload a resume PDF before analyzing.")
            return

        if not job_description or not job_description.strip():
            st.error("Please paste a job description before analyzing.")
            return

        resume_path = save_uploaded_file(uploaded_file, DATA_DIR)

        with st.spinner("Parsing resume, building vector store, and running analysis..."):
            try:
                result = analyze_resume_against_job(
                    resume_path=str(resume_path),
                    job_description=job_description,
                    vectorstore_dir=str(VECTORSTORE_DIR),
                )
            except ValueError as error:
                st.error(str(error))
                return
            except Exception as error:
                st.error(f"An unexpected error occurred: {error}")
                return

        render_results(result)


if __name__ == "__main__":
    main()
