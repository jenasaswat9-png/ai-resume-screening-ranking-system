"""
AI Resume Screening & Candidate Ranking System - Streamlit Frontend

Main entry point for the Streamlit application.
Provides navigation and shared state management across pages.
"""

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

# Page configuration - must be the first Streamlit command
st.set_page_config(
    page_title="AI Resume Screener",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for styling (UPDATED FOR DARK MODE COMPATIBILITY)
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #E2E8F0;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #A0AEC0;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #1E293B;
        border-radius: 10px;
        padding: 1rem;
        border-left: 4px solid #3B82F6;
        color: #F8FAFC;
    }
    .metric-card h4 {
        color: #F8FAFC !important;
    }
    .metric-card p {
        color: #CBD5E1 !important;
    }
    .score-high { color: #4ADE80; font-weight: 600; }
    .score-medium { color: #FACC15; font-weight: 600; }
    .score-low { color: #F87171; font-weight: 600; }
    .skill-matched { background-color: rgba(74, 222, 128, 0.2); color: #4ADE80; padding: 2px 8px; border-radius: 12px; font-size: 0.85rem; }
    .skill-missing { background-color: rgba(248, 113, 113, 0.2); color: #F87171; padding: 2px 8px; border-radius: 12px; font-size: 0.85rem; }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] { padding: 8px 16px; border-radius: 4px; }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if "resumes" not in st.session_state:
    st.session_state.resumes = []  # List of {filename, text, preprocessed}

if "job_description" not in st.session_state:
    st.session_state.job_description = ""

if "ranking_results" not in st.session_state:
    st.session_state.ranking_results = []

if "ranking_done" not in st.session_state:
    st.session_state.ranking_done = False

# Sidebar navigation
st.sidebar.title("📄 AI Resume Screener")
st.sidebar.markdown("---")

# Navigation
page = st.sidebar.radio(
    "Navigate",
    ["🏠 Home", "📤 Upload Resumes", "💼 Job Description", "📊 Rankings", "📈 Analytics"],
    index=0,
)

st.sidebar.markdown("---")
st.sidebar.info("""
**How it works:**
1. Upload candidate resumes (PDF, DOCX, TXT)
2. Paste a job description
3. Click **Rank Candidates** to get AI-powered rankings
4. View detailed analytics and score breakdowns
""")

# Status indicator
st.sidebar.markdown("---")
st.sidebar.subheader("📋 Session Status")
st.sidebar.write(f"Resumes uploaded: **{len(st.session_state.resumes)}**")
jd_status = "✅ Set" if st.session_state.job_description else "❌ Not set"
st.sidebar.write(f"Job description: **{jd_status}**")

if st.session_state.ranking_done:
    st.sidebar.write(f"Rankings: **✅ Complete**")

# Main content based on navigation
if page == "🏠 Home":
    st.markdown('<div class="main-header">AI Resume Screening & Candidate Ranking</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Intelligent candidate ranking powered by NLP and Machine Learning</div>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="metric-card">
        <h4>📤 Upload Resumes</h4>
        <p>Upload multiple resumes in PDF, DOCX, or TXT format. The system automatically extracts and processes text.</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="metric-card">
        <h4>💼 Job Description</h4>
        <p>Paste the job description to match against. The AI analyzes requirements and extracts key skills.</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="metric-card">
        <h4>📊 Smart Ranking</h4>
        <p>Get ranked candidates with explainable scores based on similarity, skills, and category alignment.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # Ranking formula explanation
    st.subheader("🧮 Ranking Formula")
    st.code("""
Final Score = 0.55 x TF-IDF Cosine Similarity
            + 0.20 x Skill Match Score
            + 0.15 x Category Alignment
            + 0.10 x Classifier Confidence
    """)

    st.markdown("""
    **Components explained:**
    - **TF-IDF Similarity (55%)**: Measures text overlap between resume and job description
    - **Skill Match (20%)**: Compares extracted technical skills against job requirements
    - **Category Alignment (15%)**: Ensures resume category matches the job category
    - **Classifier Confidence (10%)**: Leverages ML model confidence in predictions
    """)

    st.markdown("---")
    st.info("👈 Use the sidebar to navigate through the application steps.")

# (UPDATED: Added encoding="utf-8" to all file readers to prevent Windows crashes)
elif page == "📤 Upload Resumes":
    exec(open(str(Path(__file__).parent / "pages" / "1_Upload_Resumes.py"), encoding="utf-8").read())

elif page == "💼 Job Description":
    exec(open(str(Path(__file__).parent / "pages" / "2_Job_Description.py"), encoding="utf-8").read())

elif page == "📊 Rankings":
    exec(open(str(Path(__file__).parent / "pages" / "3_Rankings.py"), encoding="utf-8").read())

elif page == "📈 Analytics":
    exec(open(str(Path(__file__).parent / "pages" / "4_Analytics.py"), encoding="utf-8").read())