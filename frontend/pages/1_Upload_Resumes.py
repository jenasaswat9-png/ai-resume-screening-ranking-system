"""
Streamlit Page: Upload Resumes

Handles multi-file resume upload, text extraction, and preview.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from backend.services.parser_service import parse_resume
from backend.services.preprocessing_service import preprocess_resume_text

st.markdown("## 📤 Upload Candidate Resumes")
st.markdown("Upload multiple resumes in PDF, DOCX, or TXT format.")

uploaded_files = st.file_uploader(
    "Choose resume files",
    type=["pdf", "docx", "txt"],
    accept_multiple_files=True,
    help="You can upload multiple files at once. Supported formats: PDF, DOCX, TXT",
)

if uploaded_files:
    st.markdown(f"**{len(uploaded_files)} file(s) uploaded**")

    progress_bar = st.progress(0)
    status_text = st.empty()

    new_resumes = []
    for i, uploaded_file in enumerate(uploaded_files):
        progress = (i + 1) / len(uploaded_files)
        progress_bar.progress(min(progress, 0.99))
        status_text.text(f"Processing {uploaded_file.name}... ({i+1}/{len(uploaded_files)})")

        # Check if already processed
        existing = [r for r in st.session_state.resumes if r["filename"] == uploaded_file.name]
        if existing:
            continue

        file_bytes = uploaded_file.read()
        result = parse_resume(file_bytes, uploaded_file.name)

        if result.success:
            preprocessed = preprocess_resume_text(result.text)
            new_resumes.append({
                "filename": result.filename,
                "text": result.text,
                "preprocessed": preprocessed,
                "word_count": result.word_count,
                "email": result.email,
                "phone": result.phone,
            })
        else:
            st.warning(f"⚠️ {result.filename}: {result.error_message}")

    progress_bar.empty()
    status_text.empty()

    # Add new resumes to session state
    if new_resumes:
        st.session_state.resumes.extend(new_resumes)
        st.success(f"✅ Successfully processed {len(new_resumes)} new resume(s)")

# Display uploaded resumes
if st.session_state.resumes:
    st.markdown("---")
    st.markdown(f"### 📋 Uploaded Resumes ({len(st.session_state.resumes)} total)")

    for idx, resume in enumerate(st.session_state.resumes):
        with st.expander(f"📄 {resume['filename']} ({resume['word_count']} words)"):
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**Contact Info:**")
                st.write(f"📧 Email: {resume.get('email') or 'Not found'}")
                st.write(f"📞 Phone: {resume.get('phone') or 'Not found'}")
            with col2:
                st.markdown("**Stats:**")
                st.write(f"📝 Words: {resume['word_count']}")
                st.write(f"🔤 Characters: {len(resume['text'])}")

            st.markdown("**Preview:**")
            preview_text = resume['text'][:800].replace(chr(10), ' ')
            st.text(preview_text + ("..." if len(resume['text']) > 800 else ""))

    # Clear button
    if st.button("🗑️ Clear All Resumes", type="secondary"):
        st.session_state.resumes = []
        st.session_state.ranking_results = []
        st.session_state.ranking_done = False
        st.rerun()
else:
    st.info("👆 Upload resume files to get started.")
