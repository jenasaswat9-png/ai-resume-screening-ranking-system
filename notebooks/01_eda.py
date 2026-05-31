# %% [markdown]
"""
# Notebook 1: Exploratory Data Analysis (EDA)

This notebook loads the Kaggle resume dataset and performs comprehensive exploratory analysis.

**Dataset:** [Resume Dataset](https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset)
"""

# %%
import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Add project root to path
PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(PROJECT_ROOT))

# Configuration
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports" / "figures"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# Plotting style
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (12, 6)
plt.rcParams["font.size"] = 10

print(f"Project root: {PROJECT_ROOT}")
print(f"Raw data dir: {RAW_DATA_DIR}")
print(f"Looking for dataset files...")

# %% [markdown]
"""
## 1.1 Load and Inspect Data

Automatically detect the dataset file layout.
"""

# %%
# Find dataset files
raw_files = list(RAW_DATA_DIR.iterdir()) if RAW_DATA_DIR.exists() else []
print(f"Files in raw/: {[f.name for f in raw_files]}")

# Try to load the dataset - common formats
df = None

# Option 1: CSV file
if df is None:
    csv_candidates = list(RAW_DATA_DIR.glob("*.csv"))
    if csv_candidates:
        try:
            df = pd.read_csv(csv_candidates[0])
            print(f"Loaded CSV: {csv_candidates[0].name}")
        except Exception as e:
            print(f"Failed to load CSV: {e}")

# Option 2: JSON file
if df is None:
    json_candidates = list(RAW_DATA_DIR.glob("*.json"))
    if json_candidates:
        try:
            with open(json_candidates[0], "r") as f:
                data = json.load(f)
            if isinstance(data, list):
                df = pd.DataFrame(data)
            elif isinstance(data, dict):
                # Try to find the main data key
                for key, value in data.items():
                    if isinstance(value, list) and len(value) > 0:
                        df = pd.DataFrame(value)
                        print(f"Loaded JSON with key: {key}")
                        break
            print(f"Loaded JSON: {json_candidates[0].name}")
        except Exception as e:
            print(f"Failed to load JSON: {e}")

# Option 3: ZIP file (Kaggle often provides zips)
if df is None:
    zip_candidates = list(RAW_DATA_DIR.glob("*.zip"))
    if zip_candidates:
        print(f"Found ZIP file: {zip_candidates[0].name}")
        print("Please extract the ZIP file first, then re-run this cell.")

# Option 4: Check if there's an extracted folder
if df is None:
    for subdir in RAW_DATA_DIR.iterdir() if RAW_DATA_DIR.exists() else []:
        if subdir.is_dir():
            subdir_files = list(subdir.glob("*.csv"))
            if subdir_files:
                try:
                    df = pd.read_csv(subdir_files[0])
                    print(f"Loaded CSV from subdir: {subdir_files[0]}")
                    break
                except Exception as e:
                    print(f"Failed: {e}")

if df is None:
    print("=" * 60)
    print("WARNING: No dataset file found in data/raw/")
    print("Please download the Kaggle dataset and place it in data/raw/")
    print("Dataset URL: https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset")
    print("=" * 60)
    # Create a sample dataframe for demonstration
    df = pd.DataFrame({
        "Resume": ["Sample resume text " * 50 for _ in range(100)],
        "Category": np.random.choice(["Data Science", "Web Development", "Mobile Development",
                                       "HR", "Sales", "Marketing", "Engineering"], 100)
    })
    print("Using sample data for demonstration.")
else:
    print(f"Dataset loaded: {df.shape[0]} rows x {df.shape[1]} columns")

# %% [markdown]
"""
## 1.2 Dataset Overview
"""

# %%
print("=" * 60)
print("DATASET OVERVIEW")
print("=" * 60)
print(f"Shape: {df.shape}")
print(f"Columns: {list(df.columns)}")
print(f"Column Types:")
print(df.dtypes)
print(f"Missing Values:")
print(df.isnull().sum())
print(f"Duplicated Rows: {df.duplicated().sum()}")
print(f"First few rows:")
df.head()

# %% [markdown]
"""
## 1.3 Column Analysis

Detect which columns contain resume text and category labels.
"""

# %%
# Auto-detect text and category columns
text_col = None
category_col = None

for col in df.columns:
    col_lower = col.lower()
    if any(kw in col_lower for kw in ["resume", "text", "content", "cv", "description", "summary"]):
        text_col = col
    if any(kw in col_lower for kw in ["category", "label", "class", "role", "job", "position", "field"]):
        category_col = col

# Fallback: use string columns for text, categorical for category
if text_col is None:
    for col in df.columns:
        if df[col].dtype == "object" and df[col].str.len().mean() > 100:
            text_col = col
            break

if category_col is None and text_col:
    for col in df.columns:
        if col != text_col and df[col].dtype == "object" and df[col].nunique() < 50:
            category_col = col
            break

print(f"Detected text column: '{text_col}'")
print(f"Detected category column: '{category_col}'")

# Store for later use
column_mapping = {
    "text_col": text_col,
    "category_col": category_col,
}
with open(PROCESSED_DIR / "column_mapping.json", "w") as f:
    json.dump(column_mapping, f, indent=2)

# %% [markdown]
"""
## 1.4 Category Distribution
"""

# %%
if category_col and category_col in df.columns:
    print("=" * 60)
    print("CATEGORY DISTRIBUTION")
    print("=" * 60)

    category_counts = df[category_col].value_counts()
    print(f"Number of unique categories: {df[category_col].nunique()}")
    print(f"Top categories:")
    print(category_counts.head(15))

    # Plot
    fig, ax = plt.subplots(figsize=(14, 6))
    category_counts.plot(kind="bar", ax=ax, color="steelblue")
    ax.set_title("Resume Category Distribution", fontsize=14, fontweight="bold")
    ax.set_xlabel("Category")
    ax.set_ylabel("Count")
    ax.tick_params(axis="x", rotation=45)
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "category_distribution.png", dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Saved: {REPORTS_DIR / 'category_distribution.png'}")

# %% [markdown]
"""
## 1.5 Text Length Analysis
"""

# %%
if text_col and text_col in df.columns:
    print("=" * 60)
    print("TEXT LENGTH ANALYSIS")
    print("=" * 60)

    df["text_length"] = df[text_col].fillna("").astype(str).str.len()
    df["word_count"] = df[text_col].fillna("").astype(str).str.split().str.len()

    print(f"Character Length Statistics:")
    print(df["text_length"].describe())
    print(f"Word Count Statistics:")
    print(df["word_count"].describe())

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    df["text_length"].hist(bins=50, ax=axes[0], color="steelblue", edgecolor="black")
    axes[0].set_title("Resume Character Length Distribution")
    axes[0].set_xlabel("Characters")
    axes[0].set_ylabel("Frequency")

    df["word_count"].hist(bins=50, ax=axes[1], color="darkgreen", edgecolor="black")
    axes[1].set_title("Resume Word Count Distribution")
    axes[1].set_xlabel("Words")
    axes[1].set_ylabel("Frequency")

    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "text_length_distribution.png", dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Saved: {REPORTS_DIR / 'text_length_distribution.png'}")

# %% [markdown]
"""
## 1.6 Text Length by Category
"""

# %%
if text_col and category_col and category_col in df.columns:
    fig, ax = plt.subplots(figsize=(14, 6))
    df.boxplot(column="word_count", by=category_col, ax=ax, rot=45)
    ax.set_title("Word Count Distribution by Category")
    ax.set_xlabel("Category")
    ax.set_ylabel("Word Count")
    plt.suptitle("")  # Remove default title
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "wordcount_by_category.png", dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Saved: {REPORTS_DIR / 'wordcount_by_category.png'}")

# %% [markdown]
"""
## 1.7 Class Imbalance Analysis
"""

# %%
if category_col and category_col in df.columns:
    print("=" * 60)
    print("CLASS IMBALANCE ANALYSIS")
    print("=" * 60)

    category_counts = df[category_col].value_counts()
    max_count = category_counts.max()
    min_count = category_counts.min()
    imbalance_ratio = max_count / min_count if min_count > 0 else float("inf")

    print(f"Max class size: {max_count}")
    print(f"Min class size: {min_count}")
    print(f"Imbalance ratio: {imbalance_ratio:.2f}:1")
    print(f"Classes with fewer than 10 samples:")
    small_classes = category_counts[category_counts < 10]
    if len(small_classes) > 0:
        print(small_classes)
    else:
        print("None")

    # Plot class distribution pie chart (top 10)
    fig, ax = plt.subplots(figsize=(10, 10))
    top_10 = category_counts.head(10)
    others_count = category_counts.iloc[10:].sum() if len(category_counts) > 10 else 0
    plot_data = top_10.copy()
    if others_count > 0:
        plot_data["Others"] = others_count

    colors = plt.cm.Set3(np.linspace(0, 1, len(plot_data)))
    plot_data.plot(kind="pie", ax=ax, autopct="%1.1f%%", colors=colors, startangle=90)
    ax.set_title("Category Distribution (Top 10 + Others)", fontsize=14, fontweight="bold")
    ax.set_ylabel("")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "category_pie_chart.png", dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Saved: {REPORTS_DIR / 'category_pie_chart.png'}")

# %% [markdown]
"""
## 1.8 Check for PDF Content

Detect whether the dataset contains PDF file references or plain text.
"""

# %%
if text_col and text_col in df.columns:
    sample_texts = df[text_col].dropna().astype(str).head(20).tolist()

    pdf_refs = sum(1 for t in sample_texts if ".pdf" in t.lower())
    html_tags = sum(1 for t in sample_texts if "<" in t and ">" in t)
    avg_length = np.mean([len(t) for t in sample_texts])

    print("=" * 60)
    print("CONTENT TYPE ANALYSIS")
    print("=" * 60)
    print(f"Average text length (first 20 samples): {avg_length:.0f} chars")
    print(f"Samples with '.pdf' references: {pdf_refs}")
    print(f"Samples with HTML tags: {html_tags}")

    if pdf_refs > 5:
        print("\n⚠️ Dataset appears to contain PDF file paths. Text extraction needed.")
    elif avg_length > 200:
        print("\n✅ Dataset appears to contain resume text content.")
    else:
        print("\n⚠️ Short text detected. May need further investigation.")

    print("\n--- Sample text (first 300 chars) ---")
    for i, t in enumerate(sample_texts[:3]):
        print(f"\nSample {i+1}: {t[:300]}...")

# %% [markdown]
"""
## 1.9 Save EDA Summary
"""

# %%
eda_summary = {
    "dataset_shape": list(df.shape) if df is not None else None,
    "columns": list(df.columns) if df is not None else None,
    "text_column": text_col,
    "category_column": category_col,
    "num_categories": int(df[category_col].nunique()) if category_col and category_col in df.columns else None,
    "category_counts": df[category_col].value_counts().to_dict() if category_col and category_col in df.columns else None,
    "avg_text_length": float(df["text_length"].mean()) if "text_length" in df.columns else None,
    "avg_word_count": float(df["word_count"].mean()) if "word_count" in df.columns else None,
    "duplicate_rows": int(df.duplicated().sum()) if df is not None else None,
    "missing_values": df.isnull().sum().to_dict() if df is not None else None,
}

with open(PROCESSED_DIR / "eda_summary.json", "w") as f:
    json.dump(eda_summary, f, indent=2, default=str)

print("EDA Summary saved to data/processed/eda_summary.json")
print("\n" + "=" * 60)
print("EDA COMPLETE")
print("=" * 60)
