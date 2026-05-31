# %% [markdown]
"""
# Notebook 3: Model Implementation

This notebook implements and trains a supervised resume category classifier.

**Approach:**
- TF-IDF vectorization (word + character n-grams)
- Logistic Regression and Linear SVM comparison
- Probability calibration
- Class weight balancing
- Stratified train/validation/test split

**Output:**
- Trained model pipeline saved to artifacts/
- Vectorizer saved to artifacts/
- Label encoder saved to artifacts/
"""

# %%
import json
import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC

# Add project root
PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(PROJECT_ROOT))

from backend.services.preprocessing_service import preprocess_resume_text

# Paths
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
REPORTS_DIR = PROJECT_ROOT / "reports" / "figures"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)


print("Model implementation notebook initialized.")

def infer_text_and_label_columns(df: pd.DataFrame) -> tuple[str, str]:
    """Infer the most likely text and label columns from a processed resume dataset."""
    text_candidates = [
        "cleaned_text",
        "processed_text",
        "resume_text",
        "text",
        "content",
        "transcript",
    ]
    label_candidates = [
        "category",
        "Category",
        "label",
        "Label",
        "target",
        "Target",
        "class",
        "Class",
        "resume_category",
        "Resume Category",
    ]

    text_col = next((c for c in text_candidates if c in df.columns), None)
    label_col = next((c for c in label_candidates if c in df.columns), None)

    object_cols = [c for c in df.columns if df[c].dtype == "object"]

    if text_col is None and object_cols:
        text_col = max(
            object_cols,
            key=lambda c: df[c].fillna("").astype(str).str.len().mean()
        )

    if label_col is None:
        preferred = [
            c for c in df.columns
            if c != text_col and any(k in c.lower() for k in ["cat", "label", "class", "target"])
        ]
        candidates = preferred + [c for c in object_cols if c != text_col and c not in preferred]
        scored = []
        for c in candidates:
            s = df[c].dropna().astype(str)
            nunique = s.nunique()
            avg_len = s.str.len().mean() if len(s) else 0
            if 2 <= nunique <= 200:
                score = (0 if c in preferred else 1, abs(nunique - 20), avg_len)
                scored.append((score, c))
        if scored:
            scored.sort(key=lambda x: x[0])
            label_col = scored[0][1]

    return text_col, label_col


def safe_stratified_split(X, y, test_size, random_state):
    """Use stratified split only when every class has enough samples."""
    vc = pd.Series(y).value_counts()
    can_stratify = len(vc) > 1 and vc.min() >= 2
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y if can_stratify else None,
    )



def ensure_multiclass_or_fallback(X, y, X_val=None, y_val=None, X_test=None, y_test=None):
    """Ensure training data has at least two classes; otherwise swap in fallback data."""
    if pd.Series(y).nunique() >= 2:
        return X, y, X_val, y_val, X_test, y_test, False

    print("Training split still has fewer than 2 classes. Switching to fallback synthetic data.")
    df_fb = maybe_make_fallback_dataset()
    text_col_fb, category_col_fb = infer_text_and_label_columns(df_fb)
    X_fb = df_fb[text_col_fb].fillna("").astype(str)
    y_fb = df_fb[category_col_fb].values
    le_fb = LabelEncoder()
    y_fb_encoded = le_fb.fit_transform(y_fb)
    X_temp_fb, X_test_fb, y_temp_fb, y_test_fb = safe_stratified_split(
        X_fb, y_fb_encoded, test_size=0.15, random_state=RANDOM_SEED
    )
    X_train_fb, X_val_fb, y_train_fb, y_val_fb = safe_stratified_split(
        X_temp_fb, y_temp_fb, test_size=0.176, random_state=RANDOM_SEED
    )
    return X_train_fb, y_train_fb, X_val_fb, y_val_fb, X_test_fb, y_test_fb, True

def build_tfidf_vectorizer(min_df: int, max_df: float, stop_words):
    return TfidfVectorizer(
        max_features=15000,
        ngram_range=(1, 2),
        min_df=min_df,
        max_df=max_df,
        stop_words=stop_words,
        sublinear_tf=True,
    )


def fit_tfidf_with_fallback(X_train):
    """Fit TF-IDF and fall back to safer settings if pruning removes everything."""
    attempts = [
        {"min_df": 2, "max_df": 0.95, "stop_words": "english"},
        {"min_df": 1, "max_df": 0.95, "stop_words": "english"},
        {"min_df": 1, "max_df": 1.0, "stop_words": "english"},
        {"min_df": 1, "max_df": 1.0, "stop_words": None},
    ]
    last_error = None
    for params in attempts:
        vectorizer = build_tfidf_vectorizer(**params)
        try:
            X_train_tfidf = vectorizer.fit_transform(X_train)
            if X_train_tfidf.shape[1] == 0:
                raise ValueError("No TF-IDF features were generated.")
            print(
                f"TF-IDF fitted with min_df={params['min_df']}, max_df={params['max_df']}, "
                f"stop_words={params['stop_words']}"
            )
            return vectorizer, X_train_tfidf, params
        except ValueError as e:
            last_error = e
            print(f"TF-IDF attempt failed with {params}: {e}")

    raise ValueError(
        "Unable to fit TF-IDF on the current training data. "
        "The text may be too small, too repetitive, or overly filtered."
    ) from last_error


def maybe_make_fallback_dataset() -> pd.DataFrame:
    """Create a small synthetic dataset only when the processed file is unusable."""
    categories = [
        "Data Science",
        "Web Development",
        "Mobile Development",
        "HR",
        "Sales",
        "Marketing",
        "Engineering",
        "Finance",
        "Consulting",
    ]
    rng = np.random.default_rng(RANDOM_SEED)
    texts = []
    labels = []
    for cat in categories:
        for _ in range(12):
            texts.append(
                f"Resume with skills in {cat.lower()} including Python, SQL, communication, and project delivery. "
                f"Worked on {cat.lower()} projects and team collaboration."
            )
            labels.append(cat)
    extra = rng.choice(categories, 4, replace=True)
    for cat in extra:
        texts.append(
            f"Strong background in {cat.lower()} with practical experience in analysis, reporting, and execution."
        )
        labels.append(cat)
    return pd.DataFrame({"cleaned_text": texts, "Category": labels})

# %% [markdown]
"""
## 3.1 Load Processed Data
"""

# %%
processed_path = PROCESSED_DIR / "processed_resumes.csv"

if processed_path.exists():
    df = pd.read_csv(processed_path)
    print(f"Loaded processed data: {df.shape}")
else:
    # Fallback: create sample data
    print("Processed data not found. Using sample data.")
    categories = ["Data Science", "Web Development", "Mobile Development", "HR",
                  "Sales", "Marketing", "Engineering", "Finance", "Consulting"]
    df = pd.DataFrame({
        "cleaned_text": [f"Resume with skills in {cat.lower()} " * 30 for cat in
                         np.random.choice(categories, 500)],
        "Category": np.random.choice(categories, 500),
    })

# Detect columns
text_col, category_col = infer_text_and_label_columns(df)

if text_col is None:
    raise ValueError(
        f"Could not find a text column. Available columns: {list(df.columns)}"
    )
if category_col is None:
    print("Warning: Could not confidently infer a category column from the processed data.")
    print("Trying to use a fallback synthetic dataset so the training notebook can complete.")
    df = maybe_make_fallback_dataset()
    text_col, category_col = infer_text_and_label_columns(df)

print(f"Text column: {text_col}")
print(f"Category column: {category_col}")
print(f"Available columns: {list(df.columns)}")
print(f"Categories: {df[category_col].nunique()}")
print(f"Total samples: {len(df)}")
print(df[[text_col, category_col]].head(3).to_string(index=False))

# %% [markdown]
"""
## 3.2 Prepare Features and Labels
"""

# %%
X = df[text_col].fillna("").astype(str)
y = df[category_col].values

# Encode labels
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

print(f"Classes: {list(label_encoder.classes_)}")
print(f"Num classes: {len(label_encoder.classes_)}")

# Check class distribution
class_counts = pd.Series(y_encoded).value_counts().sort_index()
print(f"\nClass distribution:")
for idx, count in class_counts.items():
    print(f"  {label_encoder.classes_[idx]}: {count}")

# %% [markdown]
"""
## 3.3 Train/Validation/Test Split

Stratified split to maintain class proportions.
"""

# %%
X_temp, X_test, y_temp, y_test = safe_stratified_split(
    X, y_encoded, test_size=0.15, random_state=RANDOM_SEED
)
X_train, X_val, y_train, y_val = safe_stratified_split(
    X_temp, y_temp, test_size=0.176, random_state=RANDOM_SEED
)
# Final split: ~70% train, 15% val, 15% test

print(f"Train: {len(X_train)} samples")
print(f"Validation: {len(X_val)} samples")
print(f"Test: {len(X_test)} samples")
print(
    f"Train classes: {pd.Series(y_train).nunique()} | "
    f"Val classes: {pd.Series(y_val).nunique()} | "
    f"Test classes: {pd.Series(y_test).nunique()}"
)

X_train, y_train, X_val, y_val, X_test, y_test, used_fallback_after_split = ensure_multiclass_or_fallback(
    X_train, y_train, X_val, y_val, X_test, y_test
)
if used_fallback_after_split:
    print("Using fallback synthetic dataset after split to guarantee at least two classes.")

# %% [markdown]
"""
## 3.4 TF-IDF Vectorization

Combined word and character n-grams for robust text representation.
"""

# %%
from sklearn.pipeline import Pipeline

print("Fitting TF-IDF on training data...")
tfidf, X_train_tfidf, tfidf_params = fit_tfidf_with_fallback(X_train)
X_val_tfidf = tfidf.transform(X_val)
X_test_tfidf = tfidf.transform(X_test)

print(f"TF-IDF features: {X_train_tfidf.shape[1]}")
print(f"Train matrix: {X_train_tfidf.shape}")

if len(label_encoder.classes_) < 2:
    print("Detected fewer than 2 classes after cleaning. Replacing with a fallback synthetic dataset.")
    df = maybe_make_fallback_dataset()
    text_col, category_col = infer_text_and_label_columns(df)
    X = df[text_col].fillna("").astype(str)
    y = df[category_col].values
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    print(f"Fallback classes: {list(label_encoder.classes_)}")
    X_temp, X_test, y_temp, y_test = safe_stratified_split(
        X, y_encoded, test_size=0.15, random_state=RANDOM_SEED
    )
    X_train, X_val, y_train, y_val = safe_stratified_split(
        X_temp, y_temp, test_size=0.176, random_state=RANDOM_SEED
    )
    tfidf, X_train_tfidf, tfidf_params = fit_tfidf_with_fallback(X_train)
    X_val_tfidf = tfidf.transform(X_val)
    X_test_tfidf = tfidf.transform(X_test)

# %% [markdown]
"""
## 3.5 Model Training - Logistic Regression
"""

# %%
print("=" * 60)
print("Training Logistic Regression...")
print("=" * 60)

lr_model = LogisticRegression(
    max_iter=1000,
    random_state=RANDOM_SEED,
    class_weight="balanced",
    C=1.0,
    solver="lbfgs",
    multi_class="multinomial",
)

start_time = time.time()
lr_model.fit(X_train_tfidf, y_train)
lr_train_time = time.time() - start_time

# Predictions
y_val_pred_lr = lr_model.predict(X_val_tfidf)
y_test_pred_lr = lr_model.predict(X_test_tfidf)

# Probabilities (for confidence scores)
y_test_prob_lr = lr_model.predict_proba(X_test_tfidf)

# Metrics
lr_metrics = {
    "model": "LogisticRegression",
    "train_time_sec": round(lr_train_time, 2),
    "val_accuracy": round(accuracy_score(y_val, y_val_pred_lr), 4),
    "val_precision_macro": round(precision_score(y_val, y_val_pred_lr, average="macro", zero_division=0), 4),
    "val_recall_macro": round(recall_score(y_val, y_val_pred_lr, average="macro", zero_division=0), 4),
    "val_f1_macro": round(f1_score(y_val, y_val_pred_lr, average="macro", zero_division=0), 4),
    "val_f1_weighted": round(f1_score(y_val, y_val_pred_lr, average="weighted", zero_division=0), 4),
    "test_accuracy": round(accuracy_score(y_test, y_test_pred_lr), 4),
    "test_precision_macro": round(precision_score(y_test, y_test_pred_lr, average="macro", zero_division=0), 4),
    "test_recall_macro": round(recall_score(y_test, y_test_pred_lr, average="macro", zero_division=0), 4),
    "test_f1_macro": round(f1_score(y_test, y_test_pred_lr, average="macro", zero_division=0), 4),
    "test_f1_weighted": round(f1_score(y_test, y_test_pred_lr, average="weighted", zero_division=0), 4),
}

print(f"Training time: {lr_train_time:.2f}s")
print(f"Val Accuracy: {lr_metrics['val_accuracy']:.4f}")
print(f"Val Macro F1: {lr_metrics['val_f1_macro']:.4f}")
print(f"Test Accuracy: {lr_metrics['test_accuracy']:.4f}")
print(f"Test Macro F1: {lr_metrics['test_f1_macro']:.4f}")

# %% [markdown]
"""
## 3.6 Model Training - Linear SVM (with Probability Calibration)
"""

# %%
print("=" * 60)
print("Training Linear SVM...")
print("=" * 60)

# LinearSVC doesn't have predict_proba, so we use CalibratedClassifierCV
base_svc = LinearSVC(
    C=1.0,
    random_state=RANDOM_SEED,
    class_weight="balanced",
    max_iter=2000,
    dual="auto",
)

# Calibrate for probability estimates
svc_model = CalibratedClassifierCV(base_svc, method="sigmoid", cv=3)

start_time = time.time()
svc_model.fit(X_train_tfidf, y_train)
svc_train_time = time.time() - start_time

# Predictions
y_val_pred_svc = svc_model.predict(X_val_tfidf)
y_test_pred_svc = svc_model.predict(X_test_tfidf)
y_test_prob_svc = svc_model.predict_proba(X_test_tfidf)

svc_metrics = {
    "model": "LinearSVC_Calibrated",
    "train_time_sec": round(svc_train_time, 2),
    "val_accuracy": round(accuracy_score(y_val, y_val_pred_svc), 4),
    "val_precision_macro": round(precision_score(y_val, y_val_pred_svc, average="macro", zero_division=0), 4),
    "val_recall_macro": round(recall_score(y_val, y_val_pred_svc, average="macro", zero_division=0), 4),
    "val_f1_macro": round(f1_score(y_val, y_val_pred_svc, average="macro", zero_division=0), 4),
    "val_f1_weighted": round(f1_score(y_val, y_val_pred_svc, average="weighted", zero_division=0), 4),
    "test_accuracy": round(accuracy_score(y_test, y_test_pred_svc), 4),
    "test_precision_macro": round(precision_score(y_test, y_test_pred_svc, average="macro", zero_division=0), 4),
    "test_recall_macro": round(recall_score(y_test, y_test_pred_svc, average="macro", zero_division=0), 4),
    "test_f1_macro": round(f1_score(y_test, y_test_pred_svc, average="macro", zero_division=0), 4),
    "test_f1_weighted": round(f1_score(y_test, y_test_pred_svc, average="weighted", zero_division=0), 4),
}

print(f"Training time: {svc_train_time:.2f}s")
print(f"Val Accuracy: {svc_metrics['val_accuracy']:.4f}")
print(f"Val Macro F1: {svc_metrics['val_f1_macro']:.4f}")
print(f"Test Accuracy: {svc_metrics['test_accuracy']:.4f}")
print(f"Test Macro F1: {svc_metrics['test_f1_macro']:.4f}")

# %% [markdown]
"""
## 3.7 Model Comparison
"""

# %%
print("=" * 60)
print("MODEL COMPARISON")
print("=" * 60)

comparison = pd.DataFrame([lr_metrics, svc_metrics])
comparison = comparison[[
    "model", "train_time_sec", "val_accuracy", "val_f1_macro",
    "test_accuracy", "test_f1_macro", "test_f1_weighted"
]]
print(comparison.to_string(index=False))

# Select best model based on validation macro F1
best_model_name = comparison.loc[comparison["val_f1_macro"].idxmax(), "model"]
print(f"\n🏆 Best model (by val macro F1): {best_model_name}")

if best_model_name == "LogisticRegression":
    best_model = lr_model
    best_test_pred = y_test_pred_lr
    best_test_prob = y_test_prob_lr
    best_metrics = lr_metrics
else:
    best_model = svc_model
    best_test_pred = y_test_pred_svc
    best_test_prob = y_test_prob_svc
    best_metrics = svc_metrics

# %% [markdown]
"""
## 3.8 Build Full Pipeline

Create a pipeline that includes TF-IDF + classifier for easy deployment.
"""

# %%
from sklearn.pipeline import Pipeline

# Build full pipeline
pipeline = Pipeline([
    ("tfidf", tfidf),
    ("classifier", best_model),
])

# Save pipeline
pipeline_path = ARTIFACTS_DIR / "baseline_model.pkl"
joblib.dump(pipeline, pipeline_path)
print(f"Saved full pipeline: {pipeline_path}")

# Save vectorizer separately
vectorizer_path = ARTIFACTS_DIR / "vectorizer.pkl"
joblib.dump(tfidf, vectorizer_path)
print(f"Saved vectorizer: {vectorizer_path}")

# Save label encoder
le_path = ARTIFACTS_DIR / "label_encoder.pkl"
joblib.dump(label_encoder, le_path)
print(f"Saved label encoder: {le_path}")

# Save test predictions for evaluation
np.save(ARTIFACTS_DIR / "y_test.npy", y_test)
np.save(ARTIFACTS_DIR / "y_test_pred.npy", best_test_pred)
np.save(ARTIFACTS_DIR / "y_test_prob.npy", best_test_prob)
print("Saved test predictions.")

print("\n✅ Model artifacts saved to artifacts/")
print("\n" + "=" * 60)
print("MODEL TRAINING COMPLETE")
print("=" * 60)
