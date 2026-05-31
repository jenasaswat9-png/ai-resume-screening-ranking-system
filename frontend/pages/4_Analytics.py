"""
Streamlit Page: Analytics

Provides detailed analytics, model information, and insights.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import json
import os

import pandas as pd
import streamlit as st

from backend.services.model_service import get_model_service

model_service = get_model_service()

st.markdown("## 📈 Analytics & Model Information")

# Model Info
st.subheader("🤖 Classifier Model Status")
model_info = model_service.get_model_info()

if model_info["loaded"]:
    st.success("✅ Model loaded and ready")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Categories", model_info["num_categories"])
    with col2:
        categories = model_info.get("categories", [])
        st.write("**Categories:**")
        for cat in categories[:10]:
            st.write(f"- {cat}")
        if len(categories) > 10:
            st.write(f"... and {len(categories) - 10} more")
    with col3:
        metrics = model_info.get("metrics", {})
        if metrics:
            st.write("**Test Metrics:**")
            for k, v in metrics.items():
                if isinstance(v, float):
                    st.write(f"- {k}: {v:.4f}")
                else:
                    st.write(f"- {k}: {v}")
        else:
            st.write("No metrics available")
else:
    st.warning("⚠️ Model not loaded. Run the training notebooks to generate model artifacts.")

st.markdown("---")

# Artifacts Info
st.subheader("📦 Model Artifacts")
artifacts_info = model_service.get_artifacts_info()

artifacts_data = []
for name, info in artifacts_info.items():
    artifacts_data.append({
        "Artifact": name,
        "Exists": "✅" if info["exists"] else "❌",
        "Size (KB)": round(info["size_bytes"] / 1024, 2) if info["exists"] else 0,
    })

df_artifacts = pd.DataFrame(artifacts_data)
st.dataframe(df_artifacts, use_container_width=True, hide_index=True)

st.markdown("---")

# Ranking Formula Deep Dive
st.subheader("🧮 Ranking Formula Deep Dive")

st.markdown("""
The final candidate score is computed as a weighted combination of four components:

```
Final Score = (0.55 x TF-IDF Similarity)
            + (0.20 x Skill Match Score)
            + (0.15 x Category Alignment)
            + (0.10 x Classifier Confidence)
```

**Why these weights?**

| Component | Weight | Rationale |
|-----------|--------|-----------|
| TF-IDF Similarity | 55% | Primary signal for content relevance between resume and JD |
| Skill Match | 20% | Direct technical skill alignment is critical for hiring |
| Category Alignment | 15% | Ensures domain/category fit (e.g., Data Science vs. Web Dev) |
| Classifier Confidence | 10% | Higher model confidence increases trust in predictions |

**All four components are normalized to [0, 1] range before weighting.**
""")

st.markdown("---")

# Session analytics
if st.session_state.ranking_done and st.session_state.ranking_results:
    st.subheader("📊 Current Session Analysis")

    results = st.session_state.ranking_results

    # Score distribution
    scores = [r["final_score"] for r in results]
    st.markdown("**Score Distribution:**")
    score_df = pd.DataFrame({"Score": scores})
    st.bar_chart(score_df)

    # Category distribution
    categories = [r.get("predicted_category", "unknown") for r in results]
    cat_counts = pd.Series(categories).value_counts()
    st.markdown("**Predicted Category Distribution:**")
    st.bar_chart(cat_counts)

    # Skill match distribution
    skill_scores = [r.get("score_breakdown", {}).get("skill_match_score", 0) for r in results]
    st.markdown("**Skill Match Score Distribution:**")
    skill_df = pd.DataFrame({"Skill Match": skill_scores})
    st.bar_chart(skill_df)

else:
    st.info("Run a ranking analysis to see session analytics here.")

st.markdown("---")

# How to train
st.subheader("🎓 How to Train the Model")
st.markdown("""
To train the classifier and generate model artifacts:

1. **Download the dataset** from [Kaggle Resume Dataset](https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset)
2. **Place it** in `data/raw/` folder
3. **Run notebooks in order:**
   - `01_eda.ipynb` - Explore the data
   - `02_preprocessing.ipynb` - Clean and prepare data
   - `03_model_implementation.ipynb` - Train the classifier
   - `04_training_results.ipynb` - Evaluate and save artifacts
   - `05_performance_evaluation.ipynb` - Test ranking logic

4. **Restart the backend** to load new artifacts
""")
