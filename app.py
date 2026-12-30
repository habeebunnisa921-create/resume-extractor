import os
import streamlit as st
from pypdf import PdfReader
from docx import Document

# Keep your existing guardrail, Redis cache, Langfuse, and LCEL imports & triage_candidate() function above

st.set_page_config(page_title="Resume Triage & Candidate Routing", layout="wide")
st.title("Resume Triage & Candidate Routing")

def extract_resume_text(uploaded_file) -> str:
    if uploaded_file is None:
        return ""
    filename = uploaded_file.name.lower()
    if filename.endswith(".pdf"):
        reader = PdfReader(uploaded_file)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    if filename.endswith(".docx"):
        doc = Document(uploaded_file)
        return "\n".join(p.text for p in doc.paragraphs)
    return uploaded_file.read().decode("utf-8", errors="ignore")

with st.form("triage_form"):
    col1, col2 = st.columns(2)
    with col1:
        resume_file = st.file_uploader("Upload Resume (PDF, DOCX, TXT)", type=["pdf", "docx", "txt"])
        resume_text_input = st.text_area("Or Paste Resume Text", height=220)
    with col2:
        target_role = st.text_input("Target Role", placeholder="e.g., Data Analyst")
        job_description = st.text_area("Job Description", height=220)
    submitted = st.form_submit_button("Evaluate & Route Candidate")

if submitted:
    resume_text = extract_resume_text(resume_file) if resume_file else resume_text_input.strip()
    if not resume_text or not target_role.strip() or not job_description.strip():
        st.warning("Please provide a resume, target role, and job description.")
    else:
        with st.spinner("Running triage pipeline..."):
            # Call your existing function that returns cache_status, status, ticket, and email_draft
            result = triage_candidate(resume_text, target_role.strip(), job_description.strip())

        st.info(f"Cache Status: **{result.get('cache_status', 'MISS')}** | Status: **{result.get('status', 'VALID')}**")

        if result.get("status") == "INVALID (Guardrail)":
            st.error(result.get("message", "Blocked by prompt-injection guardrail."))
        else:
            st.subheader("Triage Ticket (JSON)")
            st.json(result.get("ticket", {}))
            st.subheader("Candidate Routing Email Draft")
            st.markdown(result.get("email_draft", ""))
