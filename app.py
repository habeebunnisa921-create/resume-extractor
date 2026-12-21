import io
import json
import streamlit as st
from pypdf import PdfReader
from docx import Document
from extractor import extract_resume_info

st.set_page_config(page_title="Resume Information Extractor", page_icon="📄", layout="centered")

def parse_uploaded_file(uploaded_file) -> str:
    ext = uploaded_file.name.split(".")[-1].lower()
    if ext == "pdf":
        reader = PdfReader(io.BytesIO(uploaded_file.read()))
        return "\n".join(page.extract_text() or "" for page in reader.pages).strip()
    if ext == "docx":
        doc = Document(io.BytesIO(uploaded_file.read()))
        return "\n".join(p.text for p in doc.paragraphs).strip()
    if ext == "txt":
        return uploaded_file.read().decode("utf-8").strip()
    return ""

st.title("📄 Resume Information Extractor")
st.caption("Phase 1 Project — LLM Application Engineer Internship")

tab1, tab2 = st.tabs(["📁 Upload Resume", "✍️ Paste Raw Text"])
raw_resume_text = ""

with tab1:
    uploaded_file = st.file_uploader("Upload PDF, DOCX, or TXT", type=["pdf", "docx", "txt"])
    if uploaded_file is not None:
        raw_resume_text = parse_uploaded_file(uploaded_file)

with tab2:
    pasted_text = st.text_area("Paste raw resume text here", height=180)
    if pasted_text.strip():
        raw_resume_text = pasted_text.strip()

if st.button("Extract Candidate Details", type="primary", use_container_width=True):
    if not raw_resume_text:
        st.warning("Upload a file or paste resume text first.")
    else:
        with st.spinner("Extracting..."):
            data = extract_resume_info(raw_resume_text)
            st.json(data)
            st.download_button(
                "Download JSON",
                data=json.dumps(data, indent=2),
                file_name="extracted_resume.json",
                mime="application/json",
            )
            
