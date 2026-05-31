"""
Streamlit Page: Job Description

Handles job description input, validation, and skill extraction preview.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from backend.services.preprocessing_service import preprocess_job_description
from backend.services.skill_service import get_skill_service
from backend.services.model_service import get_model_service

skill_service = get_skill_service()
model_service = get_model_service()

st.markdown("## 💼 Job Description")
st.markdown("Paste the job description to match candidates against.")

# Job description input
job_description = st.text_area(
    "Job Description",
    value=st.session_state.job_description,
    height=300,
    placeholder="Paste the full job description here... Include responsibilities, requirements, skills, and qualifications.",
    help="A detailed job description improves ranking accuracy.",
)

if job_description != st.session_state.job_description:
    st.session_state.job_description = job_description
    st.session_state.ranking_done = False

if st.session_state.job_description:
    st.markdown("---")

    # Preprocess and analyze
    jd_clean = preprocess_job_description(st.session_state.job_description)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 📝 Analysis")
        word_count = len(st.session_state.job_description.split())
        st.write(f"**Word count:** {word_count}")
        st.write(f"**Cleaned length:** {len(jd_clean.split())} words")

        # Predict JD category
        category_result = model_service.predict_category(jd_clean)
        if category_result.get("model_loaded"):
            st.write(f"**Predicted category:** `{category_result['predicted_category']}`")
            st.write(f"**Category confidence:** {category_result['confidence']:.2%}")

    with col2:
        st.markdown("### 🔑 Required Skills Detected")
        jd_skills = skill_service.extract_skills(jd_clean)
        if jd_skills:
            st.write(f"**{len(jd_skills)} skills found:**")
            skill_cols = st.columns(3)
            for i, skill in enumerate(jd_skills):
                skill_cols[i % 3].markdown(f"<span style='background-color:#E3F2FD;padding:4px 10px;border-radius:12px;font-size:0.85rem;'>{skill}</span>", unsafe_allow_html=True)
        else:
            st.write("No specific skills detected. Try adding more detail.")

    st.markdown("---")

    # Preview preprocessed text
    with st.expander("🔍 View Preprocessed Text"):
        st.text(jd_clean[:2000])

    # Sample job descriptions
    st.markdown("---")
    st.markdown("### 💡 Need inspiration?")
    with st.expander("View sample job descriptions"):
        st.markdown("""
        **Data Scientist:**
        > We are seeking a Data Scientist with 3+ years of experience in Python, Machine Learning, and Deep Learning.
        > The ideal candidate has expertise in NLP, TensorFlow, PyTorch, SQL, and cloud platforms like AWS or Azure.
        > Responsibilities include building predictive models, analyzing large datasets, and deploying ML solutions.

        **Software Engineer:**
        > Looking for a Software Engineer proficient in Java, Python, and JavaScript.
        > Experience with FastAPI, React, PostgreSQL, Docker, and Kubernetes is required.
        > The role involves building scalable web applications and REST APIs.

        **ML Engineer:**
        > Hiring an ML Engineer with strong skills in Python, TensorFlow, PyTorch, and MLOps.
        > Must have experience with CI/CD, Docker, Kubernetes, and cloud deployment.
        > The role focuses on productionizing machine learning models at scale.
        """)
else:
    st.info("👆 Paste a job description to analyze required skills and prepare for ranking.")
