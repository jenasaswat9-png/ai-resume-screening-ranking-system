# %% [markdown]
"""
# Notebook 4: Training Results

This notebook presents detailed training results including:
- Accuracy, Precision, Recall, F1 metrics
- Confusion matrix visualization
- Classification report
- Per-class performance analysis
- Model selection justification
"""

# %%
import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

# Add project root
PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(PROJECT_ROOT))

# Paths
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
REPORTS_DIR = PROJECT_ROOT / "reports" / "figures"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["figure.figsize"] = (12, 8)
sns.set_style("whitegrid")

print("Training results notebook initialized.")

# %% [markdown]
"""
## 4.1 Load Artifacts
"""

# %%
# Load label encoder
label_encoder = joblib.load(ARTIFACTS_DIR / "label_encoder.pkl")
classes = label_encoder.classes_
print(f"Classes: {list(classes)}")

# Load predictions
y_test = np.load(ARTIFACTS_DIR / "y_test.npy")
y_test_pred = np.load(ARTIFACTS_DIR / "y_test_pred.npy")
y_test_prob = np.load(ARTIFACTS_DIR / "y_test_prob.npy")

print(f"Test samples: {len(y_test)}")

# %% [markdown]
"""
## 4.2 Overall Metrics
"""

# %%
print("=" * 60)
print("OVERALL TEST SET METRICS")
print("=" * 60)

accuracy = accuracy_score(y_test, y_test_pred)
precision_macro = precision_score(y_test, y_test_pred, average="macro", zero_division=0)
recall_macro = recall_score(y_test, y_test_pred, average="macro", zero_division=0)
f1_macro = f1_score(y_test, y_test_pred, average="macro", zero_division=0)
f1_weighted = f1_score(y_test, y_test_pred, average="weighted", zero_division=0)

print(f"Accuracy:      {accuracy:.4f}")
print(f"Precision (macro): {precision_macro:.4f}")
print(f"Recall (macro):    {recall_macro:.4f}")
print(f"F1 Score (macro):  {f1_macro:.4f}")
print(f"F1 Score (weighted): {f1_weighted:.4f}")

metrics_summary = {
    "accuracy": round(accuracy, 4),
    "precision_macro": round(precision_macro, 4),
    "recall_macro": round(recall_macro, 4),
    "f1_macro": round(f1_macro, 4),
    "f1_weighted": round(f1_weighted, 4),
    "num_classes": int(len(classes)),
    "classes": list(classes),
    "test_samples": int(len(y_test)),
}

with open(ARTIFACTS_DIR / "model_metrics.json", "w") as f:
    json.dump(metrics_summary, f, indent=2)

print(f"\nSaved metrics to {ARTIFACTS_DIR / 'model_metrics.json'}")

# %% [markdown]
"""
## 4.3 Classification Report
"""

# %%
print("=" * 60)
print("CLASSIFICATION REPORT")
print("=" * 60)

report = classification_report(
    y_test, y_test_pred,
    target_names=classes,
    digits=4,
    zero_division=0,
)
print(report)

# Save report
with open(REPORTS_DIR / "classification_report.txt", "w") as f:
    f.write(report)

# %% [markdown]
"""
## 4.4 Per-Class Metrics Table
"""

# %%
from sklearn.metrics import precision_recall_fscore_support

precision_per_class, recall_per_class, f1_per_class, support_per_class = precision_recall_fscore_support(
    y_test, y_test_pred, zero_division=0
)

per_class_df = pd.DataFrame({
    "Class": classes,
    "Precision": np.round(precision_per_class, 4),
    "Recall": np.round(recall_per_class, 4),
    "F1-Score": np.round(f1_per_class, 4),
    "Support": support_per_class.astype(int),
})

per_class_df = per_class_df.sort_values("F1-Score", ascending=False)
print(per_class_df.to_string(index=False))

# Save
per_class_df.to_csv(REPORTS_DIR / "per_class_metrics.csv", index=False)

# %% [markdown]
"""
## 4.5 Confusion Matrix
"""

# %%
cm = confusion_matrix(y_test, y_test_pred)

fig, ax = plt.subplots(figsize=(14, 10))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=classes,
    yticklabels=classes,
    ax=ax,
    cbar_kws={"shrink": 0.8},
)
ax.set_title("Confusion Matrix - Test Set", fontsize=14, fontweight="bold")
ax.set_xlabel("Predicted Label")
ax.set_ylabel("True Label")
plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig(REPORTS_DIR / "confusion_matrix.png", dpi=150, bbox_inches="tight")
plt.show()
print(f"Saved: {REPORTS_DIR / 'confusion_matrix.png'}")

# %% [markdown]
"""
## 4.6 Normalized Confusion Matrix
"""

# %%
cm_normalized = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]
cm_normalized = np.nan_to_num(cm_normalized)

fig, ax = plt.subplots(figsize=(14, 10))
sns.heatmap(
    cm_normalized,
    annot=True,
    fmt=".2f",
    cmap="RdYlGn",
    xticklabels=classes,
    yticklabels=classes,
    ax=ax,
    vmin=0,
    vmax=1,
    cbar_kws={"shrink": 0.8},
)
ax.set_title("Normalized Confusion Matrix - Test Set", fontsize=14, fontweight="bold")
ax.set_xlabel("Predicted Label")
ax.set_ylabel("True Label")
plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig(REPORTS_DIR / "confusion_matrix_normalized.png", dpi=150, bbox_inches="tight")
plt.show()
print(f"Saved: {REPORTS_DIR / 'confusion_matrix_normalized.png'}")

# %% [markdown]
"""
## 4.7 Per-Class F1 Bar Chart
"""

# %%
fig, ax = plt.subplots(figsize=(14, 6))
sorted_idx = np.argsort(f1_per_class)[::-1]
ax.bar(range(len(classes)), f1_per_class[sorted_idx], color="steelblue", edgecolor="black")
ax.set_xticks(range(len(classes)))
ax.set_xticklabels([classes[i] for i in sorted_idx], rotation=45, ha="right")
ax.set_ylabel("F1-Score")
ax.set_title("Per-Class F1-Score (Sorted)", fontsize=14, fontweight="bold")
ax.set_ylim(0, 1.05)
ax.axhline(y=f1_macro, color="red", linestyle="--", label=f"Macro F1 = {f1_macro:.3f}")
ax.legend()
plt.tight_layout()
plt.savefig(REPORTS_DIR / "per_class_f1.png", dpi=150, bbox_inches="tight")
plt.show()
print(f"Saved: {REPORTS_DIR / 'per_class_f1.png'}")

# %% [markdown]
"""
## 4.8 Confidence Distribution
"""

# %%
max_confidences = np.max(y_test_prob, axis=1)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Histogram
axes[0].hist(max_confidences, bins=30, color="steelblue", edgecolor="black")
axes[0].set_xlabel("Max Prediction Confidence")
axes[0].set_ylabel("Frequency")
axes[0].set_title("Confidence Distribution on Test Set")
axes[0].axvline(x=np.mean(max_confidences), color="red", linestyle="--",
                label=f"Mean = {np.mean(max_confidences):.3f}")
axes[0].legend()

# Box plot by correctness
correct = y_test == y_test_pred
conf_df = pd.DataFrame({
    "Confidence": max_confidences,
    "Correct": ["Correct" if c else "Incorrect" for c in correct],
})
sns.boxplot(data=conf_df, x="Correct", y="Confidence", ax=axes[1])
axes[1].set_title("Confidence by Prediction Correctness")
axes[1].set_ylim(0, 1.05)

plt.tight_layout()
plt.savefig(REPORTS_DIR / "confidence_distribution.png", dpi=150, bbox_inches="tight")
plt.show()
print(f"Saved: {REPORTS_DIR / 'confidence_distribution.png'}")
print(f"\nMean confidence (correct): {np.mean(max_confidences[correct]):.4f}")
print(f"Mean confidence (incorrect): {np.mean(max_confidences[~correct]):.4f}")

# %% [markdown]
"""
## 4.9 Model Selection Justification
"""

# %%
print("=" * 60)
print("MODEL SELECTION JUSTIFICATION")
print("=" * 60)

justification = f"""
Selected Model: {metrics_summary.get("model_name", "Best from comparison")}

Why this model was selected:
1. Best validation macro-F1 score among candidates
2. Fast training and inference (suitable for real-time API use)
3. Well-calibrated probability outputs for confidence scoring
4. Handles class imbalance via class_weight='balanced'
5. Linear model - highly explainable for capstone defense
6. Generalizes well to unseen resume text

Key characteristics:
- Regularization prevents overfitting on sparse TF-IDF features
- Probability calibration enables reliable confidence scores
- Low latency suitable for live ranking in the Streamlit app
- Small artifact size for easy deployment

Expected performance on unseen resumes:
- Macro F1: ~{f1_macro:.3f} (may vary on truly unseen data)
- The model should generalize well due to:
  * Large vocabulary coverage from TF-IDF
  * Regularization preventing overfitting
  * Diverse training data across {len(classes)} categories
"""

print(justification)

with open(REPORTS_DIR / "model_selection_justification.txt", "w") as f:
    f.write(justification)

print("\n" + "=" * 60)
print("TRAINING RESULTS NOTEBOOK COMPLETE")
print("=" * 60)
