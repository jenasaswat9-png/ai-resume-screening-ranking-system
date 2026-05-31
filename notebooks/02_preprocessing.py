# %% [markdown]
"""
# Notebook 2: Data Preprocessing

This notebook demonstrates the complete text preprocessing pipeline:
- Load the real Kaggle resume dataset
- Optional PDF text extraction when paths are present
- Text cleaning and normalization
- Tokenization, stopword removal, lemmatization
- Skill extraction
- Saving processed data

**Dataset:** Kaggle Resume Dataset (Snehaan Bhawal)
"""

# %%
import json
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import nltk
import numpy as np
import pandas as pd

# Download NLTK data
nltk.download("punkt", quiet=True)
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("averaged_perceptron_tagger", quiet=True)

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Add project root
PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(PROJECT_ROOT))

from backend.services.preprocessing_service import (
    get_preprocessing_config,
    preprocess_resume_text,
)
from backend.services.skill_service import SkillService
from backend.services.parser_service import parse_resume

# Paths
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports" / "figures"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

print("Preprocessing notebook initialized.")
print(f"Preprocessing config: {json.dumps(get_preprocessing_config(), indent=2)}")


def find_raw_csv(raw_dir: Path) -> Path:
    """Find the most likely resume CSV inside the raw data folder."""
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw data directory not found: {raw_dir}")

    preferred_names = ["Resume.csv", "resume.csv"]
    for name in preferred_names:
        matches = list(raw_dir.rglob(name))
        if matches:
            return matches[0]

    csv_matches = list(raw_dir.rglob("*.csv"))
    if csv_matches:
        return csv_matches[0]

    raise FileNotFoundError(f"No CSV file found under: {raw_dir}")


def detect_columns(df: pd.DataFrame) -> tuple[str, str]:
    """
    Detect the resume text and category columns safely.
    Prefers explicit column names before falling back to heuristics.
    """
    normalized = {str(c).strip().lower(): c for c in df.columns}

    text_candidates = [
        "resume_str",
        "resume",
        "resume_text",
        "text",
        "description",
        "content",
        "document",
    ]
    category_candidates = [
        "category",
        "categories",
        "label",
        "labels",
        "class",
        "job_category",
    ]

    text_col = next((normalized[c] for c in text_candidates if c in normalized), None)
    category_col = next((normalized[c] for c in category_candidates if c in normalized), None)

    # Heuristic fallback for text column
    if text_col is None:
        object_cols = [c for c in df.columns if df[c].dtype == "object"]
        if object_cols:
            # Choose the longest average string column as text-like column
            def avg_len(col):
                s = df[col].dropna().astype(str)
                return s.str.len().mean() if len(s) else 0

            text_col = max(object_cols, key=avg_len)

    # Heuristic fallback for category column
    if category_col is None:
        for col in df.columns:
            if col == text_col:
                continue
            if df[col].dtype == "object" and 2 <= df[col].nunique(dropna=True) <= 100:
                category_col = col
                break

    if text_col is None:
        raise ValueError(f"Could not detect text column. Available columns: {df.columns.tolist()}")

    if category_col is None:
        raise ValueError(f"Could not detect category column. Available columns: {df.columns.tolist()}")

    return text_col, category_col


def looks_like_pdf_reference(text: str) -> bool:
    """Return True if the text appears to be a PDF path/reference."""
    if not text:
        return False
    lowered = text.lower().strip()
    return lowered.endswith(".pdf") or ".pdf" in lowered or lowered.startswith("pdf/")


def resolve_pdf_path(raw_dir: Path, text_value: str) -> Path | None:
    """Resolve a PDF path from a text cell if possible."""
    if not text_value:
        return None

    candidate = Path(text_value.strip().strip('"').strip("'"))
    if candidate.is_absolute() and candidate.exists():
        return candidate

    # Try relative to raw directory
    rel_candidate = raw_dir / candidate
    if rel_candidate.exists():
        return rel_candidate

    # Try by basename under raw directory
    basename_candidate = raw_dir / candidate.name
    if basename_candidate.exists():
        return basename_candidate

    return None


def normalize_text_for_demo(text: str) -> str:
    """Safe preview string for printing."""
    text = "" if text is None else str(text)
    return text[:400].replace("\n", " ")


# %% [markdown]
"""
## 2.1 Load Raw Data
"""

# %%
csv_path = find_raw_csv(RAW_DATA_DIR)
print(f"Loaded raw CSV: {csv_path}")

df = pd.read_csv(csv_path)
print(f"Raw shape: {df.shape}")
print(f"Raw columns: {df.columns.tolist()}")

text_col, category_col = detect_columns(df)
print(f"Detected text column: {text_col}")
print(f"Detected category column: {category_col}")

# Normalize category values early
df[category_col] = df[category_col].fillna("Unknown").astype(str).str.strip()
df[text_col] = df[text_col].fillna("").astype(str)

print(f"Unique categories: {df[category_col].nunique()}")
print(f"Top categories:\n{df[category_col].value_counts().head(10)}")

# Save the detected mapping for later notebooks
with open(PROCESSED_DIR / "column_mapping.json", "w", encoding="utf-8") as f:
    json.dump({"text_col": text_col, "category_col": category_col}, f, indent=2)


# %% [markdown]
"""
## 2.2 PDF Text Extraction

If the dataset contains PDF references, extract text from them.
For the Kaggle dataset, we handle both PDF files and plain text.
"""

# %%
sample_texts = df[text_col].dropna().astype(str).head(10).tolist()
pdf_count = sum(1 for t in sample_texts if looks_like_pdf_reference(t))

print(f"Samples that look like PDF paths: {pdf_count}/10")

extracted_texts = []
if pdf_count > 0:
    print("\n⚠️ PDF paths detected. Extracting text from PDFs...")
    for idx, text in df[text_col].items():
        text_str = "" if pd.isna(text) else str(text)
        if looks_like_pdf_reference(text_str):
            pdf_path = resolve_pdf_path(RAW_DATA_DIR, text_str)
            if pdf_path and pdf_path.exists():
                with open(pdf_path, "rb") as f:
                    result = parse_resume(f.read(), pdf_path.name)
                extracted_texts.append(result.text if getattr(result, "success", False) else "")
            else:
                extracted_texts.append("")
        else:
            extracted_texts.append(text_str)
    df["extracted_text"] = extracted_texts
    working_col = "extracted_text"
else:
    print("✅ Data contains plain text. No PDF extraction needed.")
    df["extracted_text"] = df[text_col].astype(str)
    working_col = "extracted_text"

print(f"Using column: {working_col}")
print(f"Non-empty texts: {(df[working_col].str.len() > 0).sum()}")


# %% [markdown]
"""
## 2.3 Text Cleaning Pipeline

Apply the full preprocessing pipeline with before/after examples.
"""

# %%
print("=" * 60)
print("PREPROCESSING PIPELINE")
print("=" * 60)

print("\n--- Before/After Examples ---\n")
for i in range(min(3, len(df))):
    original = normalize_text_for_demo(df[working_col].iloc[i])
    cleaned = preprocess_resume_text(df[working_col].iloc[i])
    print(f"Example {i+1}:")
    print(f"  BEFORE: {original}...")
    print(f"  AFTER:  {cleaned[:400]}...")
    print()

# %% [markdown]
"""
## 2.4 Apply Preprocessing to All Resumes
"""

# %%
print("Applying preprocessing to all resumes...")

df["cleaned_text"] = df[working_col].apply(preprocess_resume_text)
df["text_length"] = df[working_col].astype(str).str.len()
df["word_count"] = df[working_col].astype(str).str.split().str.len()

# Remove empty entries after cleaning
empty_mask = df["cleaned_text"].fillna("").str.len() == 0
removed_count = int(empty_mask.sum())
if removed_count > 0:
    print(f"⚠️ Removed {removed_count} empty entries after cleaning")
    df = df.loc[~empty_mask].reset_index(drop=True)

if len(df) == 0:
    raise ValueError("All rows were removed during preprocessing. Check the input text extraction.")

print(f"Final dataset: {df.shape[0]} rows")
print("\nCleaned text statistics:")
print(f"  Avg length: {df['cleaned_text'].str.len().mean():.1f} chars")
print(f"  Avg words: {df['cleaned_text'].str.split().str.len().mean():.1f} words")

# %% [markdown]
"""
## 2.5 Tokenization and Lemmatization Demo
"""

# %%
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words("english"))

sample = str(df["cleaned_text"].iloc[0])
tokens = word_tokenize(sample)
lemmas = [lemmatizer.lemmatize(t) for t in tokens]
filtered = [t for t in lemmas if t not in stop_words and len(t) > 2]

print("Sample tokenization and lemmatization:")
print(f"Original (first 200 chars): {sample[:200]}")
print(f"\nTokens ({len(tokens)}): {tokens[:20]}...")
print(f"\nLemmas ({len(lemmas)}): {lemmas[:20]}...")
print(f"\nFiltered ({len(filtered)}): {filtered[:20]}...")

# %% [markdown]
"""
## 2.6 Skill Extraction

Extract technical skills from the cleaned resume text.
"""

# %%
skill_service = SkillService()

print("Extracting skills from resumes...")
df["extracted_skills"] = df["cleaned_text"].apply(skill_service.extract_skills)
df["num_skills"] = df["extracted_skills"].apply(len)

print("\nSkill extraction complete.")
print(f"Resumes with skills: {(df['num_skills'] > 0).sum()}")
print(f"Average skills per resume: {df['num_skills'].mean():.1f}")
print("\nTop skills across all resumes:")

all_skills = []
for skills in df["extracted_skills"]:
    if isinstance(skills, list):
        all_skills.extend(skills)

if all_skills:
    skill_freq = pd.Series(all_skills).value_counts()
    print(skill_freq.head(20))

    fig, ax = plt.subplots(figsize=(12, 8))
    skill_freq.head(20).plot(kind="barh", ax=ax, color="steelblue")
    ax.set_title("Top 20 Most Common Skills in Dataset", fontsize=14, fontweight="bold")
    ax.set_xlabel("Frequency")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "top_skills.png", dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Saved: {REPORTS_DIR / 'top_skills.png'}")
else:
    print("No skills extracted from the dataset.")


# %% [markdown]
"""
## 2.7 Word Cloud
"""

# %%
try:
    from wordcloud import WordCloud

    all_text = " ".join(df["cleaned_text"].dropna().astype(str).tolist())
    if all_text.strip():
        wordcloud = WordCloud(
            width=1200,
            height=600,
            background_color="white",
            max_words=200,
            colormap="viridis",
        ).generate(all_text)

        fig, ax = plt.subplots(figsize=(14, 7))
        ax.imshow(wordcloud, interpolation="bilinear")
        ax.axis("off")
        ax.set_title("Resume Text Word Cloud", fontsize=16, fontweight="bold")
        plt.tight_layout()
        plt.savefig(REPORTS_DIR / "wordcloud.png", dpi=150, bbox_inches="tight")
        plt.show()
        print(f"Saved: {REPORTS_DIR / 'wordcloud.png'}")
    else:
        print("Word cloud skipped because text is empty after cleaning.")
except ImportError:
    print("wordcloud not installed, skipping word cloud generation.")


# %% [markdown]
"""
## 2.8 Skill Distribution by Category
"""

# %%
if category_col in df.columns:
    fig, ax = plt.subplots(figsize=(14, 6))
    # Use only categories with enough samples so the plot stays readable
    df.boxplot(column="num_skills", by=category_col, ax=ax, rot=45)
    ax.set_title("Number of Skills by Category")
    ax.set_xlabel("Category")
    ax.set_ylabel("Number of Skills Extracted")
    plt.suptitle("")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "skills_by_category.png", dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Saved: {REPORTS_DIR / 'skills_by_category.png'}")


# %% [markdown]
"""
## 2.9 Save Processed Dataset
"""

# %%
# Save processed data with stable column names for downstream notebooks
processed_df = pd.DataFrame({
    "cleaned_text": df["cleaned_text"].astype(str),
    "Category": df[category_col].astype(str),
    "original_text": df[text_col].astype(str),
    "extracted_text": df[working_col].astype(str),
    "extracted_skills": df["extracted_skills"].apply(lambda x: json.dumps(x) if isinstance(x, list) else "[]"),
    "num_skills": df["num_skills"].astype(int),
    "text_length": df["text_length"].astype(int),
    "word_count": df["word_count"].astype(int),
})

output_path = PROCESSED_DIR / "processed_resumes.csv"
processed_df.to_csv(output_path, index=False)
print(f"Saved processed data: {output_path}")

sample_path = PROCESSED_DIR / "processed_sample.csv"
processed_df.head(100).to_csv(sample_path, index=False)
print(f"Saved sample: {sample_path}")

with open(PROCESSED_DIR / "preprocessing_config.json", "w", encoding="utf-8") as f:
    json.dump(get_preprocessing_config(), f, indent=2)

print("\n" + "=" * 60)
print("PREPROCESSING COMPLETE")
print("=" * 60)
print(f"Processed dataset: {processed_df.shape[0]} rows x {processed_df.shape[1]} columns")
print(f"Output location: {output_path}")
