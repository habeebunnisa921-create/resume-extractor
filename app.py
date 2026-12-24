import os
import streamlit as st
from pypdf import PdfReader
from docx import Document

from project1_workflow import full_pipeline

st.set_page_config(page_title="Resume Triage & Screening Assistant", layout="wide")
st.title("Resume Triage & Screening Assistant")
st.caption("Powered by LangChain parallel analysis, conditional routing, and structured screening tickets.")

# Ensure Streamlit Secrets work seamlessly with langchain-google-genai
if "GEMINI_API_KEY" in st.secrets and not os.getenv("GEMINI_API_KEY"):
    os.environ["GEMINI_API_KEY"] = st.secrets["GEMINI_API_KEY"]
if "GOOGLE_API_KEY" in st.secrets and not os.getenv("GOOGLE_API_KEY"):
    os.environ["GOOGLE_API_KEY"] = st.secrets["GOOGLE_API_KEY"]
if not os.getenv("GOOGLE_API_KEY") and os.getenv("GEMINI_API_KEY"):
    os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]


def extract_uploaded_text(uploaded_file) -> str:
    name = uploaded_file.name.lower()
    if name.endswith(".txt"):
        return uploaded_file.read().decode("utf-8", errors="ignore")
    if name.endswith(".pdf"):
        reader = PdfReader(uploaded_file)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    if name.endswith(".docx"):
        doc = Document(uploaded_file)
        return "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    return ""


target_role = st.text_input("Target Role", value="HR Executive")
uploaded = st.file_uploader("Upload Resume (PDF, DOCX, or TXT — optional)", type=["pdf", "docx", "txt"])
default_text = extract_uploaded_text(uploaded) if uploaded else ""

candidate_text = st.text_area(
    "Candidate Resume / Inquiry Text",
    value=default_text,
    height=220,
    placeholder="Paste resume text or test a scenario (complete, missing phone, no experience, spam, prompt injection)...",
)

if st.button("Run Screening Workflow", type="primary"):
    if not candidate_text.strip():
        st.warning("Please upload a resume or paste candidate text first.")
    elif not (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")):
        st.error("Missing API key. Add GEMINI_API_KEY in Streamlit Secrets or your environment.")
    else:
        with st.spinner("Running parallel analysis, routing, and ticket creation..."):
            ticket = full_pipeline.invoke({
                "target_role": target_role.strip() or "General Role",
                "candidate_text": candidate_text.strip(),
            })

        col1, col2, col3 = st.columns(3)
        col1.metric("Priority", ticket["priority"])
        col2.metric("Assigned Team", ticket["assigned_team"])
        col3.metric("Human Review", "Yes" if ticket["human_review_required"] else "No")

        st.subheader("Extracted Resume (Structured JSON)")
        st.json(ticket["extracted_resume"])

        st.subheader("Triage Details")
        st.write(f"**Fit Level:** {ticket['fit_level']}")
        st.write(f"**Compliance Flag:** {ticket['compliance_flag']}")
        st.write(f"**Missing Details:** {ticket['missing_details']}")
        st.write(f"**Skills List:** {', '.join(ticket['skills_list']) if ticket['skills_list'] else 'None'}")

        st.subheader("Generated HR Reply / Action")
        st.code(ticket["generated_reply"], language="text")
        
