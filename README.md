# AI Resume Screening & Candidate Ranking System

An intelligent, end-to-end resume screening and candidate ranking system built with Python, FastAPI, Streamlit, and scikit-learn. The system uses NLP preprocessing, TF-IDF vectorization, skill matching, and a supervised machine learning classifier to rank candidates against job descriptions with explainable scores.

---

## Project Overview

This project implements a complete AI-powered resume screening pipeline:

1. **Upload resumes** (PDF, DOCX, TXT) via the Streamlit frontend
2. **Paste a job description** to match against
3. **AI ranks candidates** using a weighted scoring formula:

```
Final Score = 0.55 x TF-IDF Cosine Similarity
            + 0.20 x Skill Match Score
            + 0.15 x Category Alignment
            + 0.10 x Classifier Confidence
```

4. **View detailed results** with score breakdowns, matched/missing skills, predicted categories, and explanations

---

## Dataset Information

**Primary Dataset:** [Kaggle Resume Dataset](https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset)

- Used for offline EDA, preprocessing, supervised model training, evaluation, and report generation
- Contains resume text and category labels
- The trained model artifact is then loaded by the backend for live predictions

**Important:** The deployed app does NOT depend on the Kaggle dataset at runtime. It works with live uploaded resumes + live job descriptions. The dataset is used exclusively to train the classifier and evaluate the ranking logic offline.

---

## Folder Structure

```
resume_screening_system/
├── backend/
│   ├── __init__.py
│   ├── main.py                       # FastAPI entry point
│   ├── api/
│   │   ├── __init__.py
│   │   └── routes.py                 # API endpoints
│   ├── models/
│   │   ├── __init__.py
│   │   └── schemas.py                # Pydantic models
│   ├── services/
│   │   ├── __init__.py
│   │   ├── parser_service.py         # Resume parsing (PDF/DOCX/TXT)
│   │   ├── preprocessing_service.py  # NLP text preprocessing
│   │   ├── skill_service.py          # Skill extraction and matching
│   │   ├── ranking_service.py        # Candidate ranking engine
│   │   ├── model_service.py          # Classifier model loading/inference
│   │   └── utils_service.py          # Utility functions
│   └── utils/
│       ├── __init__.py
│       └── helpers.py                # Path helpers
├── frontend/
│   ├── app.py                        # Streamlit main app
│   └── pages/
│       ├── 1_Upload_Resumes.py       # Resume upload page
│       ├── 2_Job_Description.py      # JD input page
│       ├── 3_Rankings.py             # Ranking results page
│       └── 4_Analytics.py            # Analytics and model info page
├── notebooks/
│   ├── 01_eda.py                     # Exploratory Data Analysis
│   ├── 02_preprocessing.py           # Text preprocessing pipeline
│   ├── 03_model_implementation.py    # Model training
│   ├── 04_training_results.py        # Results and evaluation
│   └── 05_performance_evaluation.py  # Ranking logic evaluation
├── reports/
│   ├── final_analytical_report.md    # Final project report
│   └── figures/                      # Generated plots
├── data/
│   ├── raw/                          # Place Kaggle dataset here
│   ├── processed/                    # Cleaned data output
│   └── skills_database.json          # Technical skills database
├── artifacts/                        # Saved model artifacts
├── tests/                            # Unit tests
├── requirements.txt                  # Python dependencies
├── README.md                         # This file
└── .gitignore
```

---

## Installation Steps

### 1. Clone and Setup Environment

```bash
# Create virtual environment
python -m venv venv

# Activate (Linux/Mac)
source venv/bin/activate

# Activate (Windows)
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Download the Dataset

1. Download the [Kaggle Resume Dataset](https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset)
2. Extract the CSV file(s) and place them in `data/raw/`
3. The expected location is: `data/raw/resume_dataset.csv` (exact filename may vary)

---

## Notebook Execution Order

Run the notebooks in this order to generate model artifacts:

```bash
# Notebook 1: Exploratory Data Analysis
jupyter notebook notebooks/01_eda.py

# Notebook 2: Preprocessing
jupyter notebook notebooks/02_preprocessing.py

# Notebook 3: Model Training
jupyter notebook notebooks/03_model_implementation.py

# Notebook 4: Training Results
jupyter notebook notebooks/04_training_results.py

# Notebook 5: Ranking Evaluation
jupyter notebook notebooks/05_performance_evaluation.py
```

**Note:** These are `.py` files with cell markers (`# %%`) that Jupyter can open as notebooks. Alternatively, you can run them as scripts or convert them with `jupytext`.

After running notebooks 1-3, the model artifacts will be saved to `artifacts/`:
- `baseline_model.pkl` - Trained classifier pipeline
- `vectorizer.pkl` - TF-IDF vectorizer
- `label_encoder.pkl` - Label encoder
- `model_metrics.json` - Test metrics

---

## Backend Run Steps

Start the FastAPI backend server:

```bash
# From the project root
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

The API will be available at:
- API Base: `http://localhost:8000`
- Interactive Docs: `http://localhost:8000/docs`
- Health Check: `http://localhost:8000/api/v1/health`

### API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | API info |
| GET | `/api/v1/health` | Health check |
| POST | `/api/v1/parse-resume` | Parse a resume file |
| POST | `/api/v1/rank-candidates` | Rank candidates against JD |
| POST | `/api/v1/score-single` | Score a single resume |
| GET | `/api/v1/skills` | Get skills database |
| GET | `/api/v1/model-info` | Get model information |
| GET | `/api/v1/artifacts-info` | Get artifacts status |

---

## Frontend Run Steps

Start the Streamlit frontend:

```bash
# From the project root
streamlit run frontend/app.py
```

The app will open in your browser at `http://localhost:8501`

### Frontend Pages

1. **Home** - Project overview and ranking formula explanation
2. **Upload Resumes** - Upload multiple PDF, DOCX, or TXT resumes
3. **Job Description** - Paste the job description to match against
4. **Rankings** - View ranked candidates with detailed score breakdowns
5. **Analytics** - Model info, artifacts status, and session analytics

---

## How the Ranking Works

The ranking engine scores each candidate using a weighted combination of four signals:

| Component | Weight | Description |
|-----------|--------|-------------|
| **TF-IDF Similarity** | 55% | Cosine similarity between resume and job description text vectors |
| **Skill Match** | 20% | Overlap of extracted technical skills vs. required skills |
| **Category Alignment** | 15% | Whether the resume category matches the JD category |
| **Classifier Confidence** | 10% | Model confidence in its category prediction |

### Ranking Process

1. **Text Preprocessing** - Both resumes and JD are cleaned (lowercase, remove URLs/emails, lemmatize, remove stopwords)
2. **TF-IDF Vectorization** - Resumes and JD are converted to TF-IDF vectors
3. **Cosine Similarity** - Content overlap is measured via cosine similarity
4. **Skill Extraction** - Technical skills are extracted from both resume and JD
5. **Category Prediction** - The trained classifier predicts the resume and JD categories
6. **Score Combination** - All four components are weighted and combined into a final score
7. **Ranking** - Candidates are sorted by final score in descending order

### Why These Weights?

- **TF-IDF (55%)** is the strongest signal for content relevance
- **Skill Match (20%)** directly measures technical fit
- **Category Alignment (15%)** ensures domain/category fit
- **Classifier Confidence (10%)** reflects model certainty

This formula is easy to explain in interviews and has been validated through offline experiments (see Notebook 5).

---

## Model Training Summary

### Classifier
- **Algorithm:** Logistic Regression or Linear SVM (auto-selected by validation F1)
- **Features:** TF-IDF word n-grams (1-2), max 15,000 features
- **Classes:** Resume categories from the Kaggle dataset
- **Training:** 70/15/15 stratified split, class_weight="balanced"
- **Output:** Predicted category + probability distribution

### Expected Performance
- Accuracy: 75-90%
- Macro F1: 70-85%
- Weighted F1: 75-90%

*Actual metrics depend on the dataset and are saved to `artifacts/model_metrics.json` after training.*

---

## Evaluation Summary

Offline evaluation (Notebook 5) compares three ranking strategies:

1. **TF-IDF Only** - Baseline content matching
2. **TF-IDF + Skills** - Content + technical skill overlap
3. **Full Model** - All four components combined

Results show that the full model consistently outperforms simpler strategies, especially for domain-specific job descriptions. Latency remains under 100ms for all strategies, making the system suitable for real-time use.

---

## Running Tests

```bash
# Run all tests
pytest tests/ -v

# Run specific test file
pytest tests/test_parser.py -v
pytest tests/test_preprocessing.py -v
pytest tests/test_ranking.py -v
pytest tests/test_model.py -v
pytest tests/test_api.py -v
```

---

## Troubleshooting

### "Model file not found" warning
- Run notebooks 1-3 to generate model artifacts in `artifacts/`
- The backend works without a model but category predictions will show "unknown"

### "No dataset file found"
- Download the Kaggle dataset and place CSV files in `data/raw/`
- Notebooks will use sample data if no dataset is found

### PDF extraction fails
- Ensure PyPDF2 is installed: `pip install PyPDF2`
- For image-based PDFs, install tesseract: `pip install pytesseract` and install the system tesseract binary

### NLTK data download
- The app auto-downloads required NLTK data (punkt, stopwords, wordnet)
- If download fails, run manually:
  ```python
  import nltk
  nltk.download("punkt")
  nltk.download("stopwords")
  nltk.download("wordnet")
  ```

### Port conflicts
- Backend default port: 8000
- Frontend default port: 8501
- Change ports with `--port` flag if needed

---

## Deployment Instructions

### Local Deployment
```bash
# Terminal 1 - Start backend
uvicorn backend.main:app --host 0.0.0.0 --port 8000

# Terminal 2 - Start frontend
streamlit run frontend/app.py
```

### Streamlit Community Cloud
1. Push the repository to GitHub
2. Connect to [Streamlit Community Cloud](https://streamlit.io/cloud)
3. Set main file to `frontend/app.py`
4. Deploy

**Note:** For cloud deployment, ensure model artifacts are committed or generated during the build process.

---

## Notes on Dataset Independence

- The **Kaggle dataset** is used **only** for offline training and evaluation
- The **deployed app** uses **live uploaded resumes** and **live job descriptions**
- Model artifacts (`baseline_model.pkl`, `vectorizer.pkl`, `label_encoder.pkl`) bridge the gap between training and deployment
- This ensures the app remains functional and independent of the original dataset

---

## How the Notebook-Trained Model Is Used

1. **Notebooks 01-03** process the Kaggle dataset and train a classifier
2. The trained pipeline is saved as `artifacts/baseline_model.pkl`
3. The backend (`backend/services/model_service.py`) loads this artifact at startup
4. When a resume or JD is submitted, the backend uses the loaded model to predict its category
5. The ranking engine incorporates this category prediction into the final score
6. The frontend displays the category and confidence to the user

This architecture ensures the notebook outputs directly contribute to the deployed application's functionality.

---

## Future Improvements

- Semantic skill matching using word embeddings
- BERT-based classifier for improved accuracy
- Resume section parsing (education, experience, projects)
- Multi-language resume support
- Integration with Applicant Tracking Systems (ATS)
- Candidate feedback loop for continuous improvement
- Adaptive ranking weights based on job type

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Backend API | FastAPI |
| Frontend | Streamlit |
| ML/NLP | scikit-learn, NLTK |
| Text Parsing | PyPDF2, python-docx |
| Data | pandas, numpy |
| Visualization | matplotlib, seaborn |
| Deployment | uvicorn, Streamlit Cloud |

---

## License

This project is intended for educational and capstone purposes.
