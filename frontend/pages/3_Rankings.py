"""
Streamlit Page: Rankings

Displays candidate rankings with detailed score breakdowns and explanations.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st

from backend.services.ranking_service import get_ranking_service

ranking_service = get_ranking_service()

st.markdown("## 📊 Candidate Rankings")

# Validation
if not st.session_state.resumes:
    st.warning("⚠️ Please upload resumes first in the **📤 Upload Resumes** page.")
    st.stop()

if not st.session_state.job_description:
    st.warning("⚠️ Please enter a job description in the **💼 Job Description** page.")
    st.stop()

# Rank button
st.markdown(f"**{len(st.session_state.resumes)} resumes** ready to rank against the job description.")

if st.button("🚀 Rank Candidates", type="primary", use_container_width=True):
    with st.spinner("🔄 AI is analyzing and ranking candidates... This may take a moment."):
        try:
            results = ranking_service.rank_candidates(
                [
                    {"filename": r["filename"], "text": r["text"]}
                    for r in st.session_state.resumes
                ],
                st.session_state.job_description,
            )
            st.session_state.ranking_results = results
            st.session_state.ranking_done = True
        except Exception as e:
            st.error(f"❌ Ranking failed: {str(e)}")
            st.stop()

# Display results
if st.session_state.ranking_done and st.session_state.ranking_results:
    results = st.session_state.ranking_results

    st.markdown("---")
    st.success(f"✅ Ranking complete! Top candidate: **{results[0]['filename']}** (Score: {results[0]['final_score']:.3f})")

    # Summary metrics
    cols = st.columns(4)
    with cols[0]:
        st.metric("Total Candidates", len(results))
    with cols[1]:
        avg_score = sum(r["final_score"] for r in results) / len(results)
        st.metric("Average Score", f"{avg_score:.3f}")
    with cols[2]:
        st.metric("Top Score", f"{results[0]['final_score']:.3f}")
    with cols[3]:
        if len(results) > 1:
            score_range = results[0]["final_score"] - results[-1]["final_score"]
            st.metric("Score Range", f"{score_range:.3f}")

    st.markdown("---")

    # Results table
    st.subheader("📋 Ranking Table")

    df_data = []
    for r in results:
        sb = r.get("score_breakdown", {})
        df_data.append({
            "Rank": r["rank"],
            "Candidate": r["filename"],
            "Final Score": round(r["final_score"], 4),
            "Similarity": round(sb.get("tfidf_similarity", 0), 4),
            "Skills Match": round(sb.get("skill_match_score", 0), 4),
            "Category": r.get("predicted_category", "unknown"),
            "Cat. Conf.": round(r.get("category_confidence", 0), 4),
            "Matched Skills": len(r.get("matched_skills", [])),
            "Missing Skills": len(r.get("missing_skills", [])),
        })

    df = pd.DataFrame(df_data)
    st.dataframe(df, use_container_width=True, hide_index=True)

    # Download CSV
    csv = df.to_csv(index=False)
    st.download_button(
        label="📥 Download Results as CSV",
        data=csv,
        file_name="candidate_rankings.csv",
        mime="text/csv",
    )

    st.markdown("---")

    # Detailed candidate cards
    st.subheader("📇 Candidate Detail Cards")

    for r in results:
        sb = r.get("score_breakdown", {})
        final_score = r["final_score"]

        # Color code by score
        if final_score >= 0.6:
            score_class = "score-high"
            border_color = "#28A745"
        elif final_score >= 0.35:
            score_class = "score-medium"
            border_color = "#FFC107"
        else:
            score_class = "score-low"
            border_color = "#DC3545"

        with st.container():
            st.markdown(f"""
            <div style="border: 2px solid {border_color}; border-radius: 10px; padding: 16px; margin-bottom: 16px;">
                <div style="display: flex; justify-content: space-between; align-items: center;">
                    <h4>#{r["rank"]} - {r["filename"]}</h4>
                    <span class="{score_class}" style="font-size: 1.5rem;">{final_score:.3f}</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

            with st.expander("View Details"):
                # Score breakdown
                st.markdown("**🧮 Score Breakdown:**")
                breakdown_cols = st.columns(4)
                with breakdown_cols[0]:
                    st.metric("TF-IDF", f"{sb.get('tfidf_similarity', 0):.3f}", f"x{sb.get('weighted_tfidf', 0):.3f}")
                with breakdown_cols[1]:
                    st.metric("Skills", f"{sb.get('skill_match_score', 0):.3f}", f"x{sb.get('weighted_skill', 0):.3f}")
                with breakdown_cols[2]:
                    st.metric("Category", f"{sb.get('category_alignment', 0):.3f}", f"x{sb.get('weighted_category', 0):.3f}")
                with breakdown_cols[3]:
                    st.metric("Confidence", f"{sb.get('classifier_confidence', 0):.3f}", f"x{sb.get('weighted_confidence', 0):.3f}")

                # Skills
                st.markdown("**🔑 Matched Skills:**")
                matched = r.get("matched_skills", [])
                if matched:
                    st.markdown(" ".join([f"<span class='skill-matched'>{s}</span>" for s in matched]), unsafe_allow_html=True)
                else:
                    st.write("None")

                st.markdown("**❌ Missing Skills:**")
                missing = r.get("missing_skills", [])
                if missing:
                    st.markdown(" ".join([f"<span class='skill-missing'>{s}</span>" for s in missing]), unsafe_allow_html=True)
                else:
                    st.write("None")

                # Category info
                st.markdown(f"**🏷️ Predicted Category:** `{r.get('predicted_category', 'unknown')}` (confidence: {r.get('category_confidence', 0):.2%})")
                st.markdown(f"**📝 Explanation:** {r.get('explanation', '')}")

    st.markdown("---")

    # Visualizations
    st.subheader("📈 Score Visualization")

    chart_data = pd.DataFrame([
        {"Candidate": r["filename"][:30], "Final Score": r["final_score"],
         "Similarity": r.get("score_breakdown", {}).get("tfidf_similarity", 0),
         "Skill Match": r.get("score_breakdown", {}).get("skill_match_score", 0)}
        for r in results
    ])

    st.bar_chart(chart_data.set_index("Candidate")[["Final Score", "Similarity", "Skill Match"]])

elif not st.session_state.ranking_done:
    st.info("👆 Click **Rank Candidates** to start the AI ranking process.")
