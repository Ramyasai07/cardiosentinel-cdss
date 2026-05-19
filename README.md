# CardioSentinel CDSS

Clinical Decision Support System for explainable cardiovascular triage simulation.

## Description

CardioSentinel CDSS is a Streamlit-based Clinical Decision Support System built on the UCI Cleveland Heart Disease dataset. It combines machine learning, explainability, audit logging, EHR-style record fetch, and clinical report generation to simulate a hospital triage workflow.

## System Architecture

```text
cardiorisk-ai/
├── heart_disease_prediction/
│   ├── app.py                  # Main Streamlit CDSS interface and workflow orchestration
│   ├── data.py                 # UCI dataset loading, cleaning, validation, and preprocessing
│   ├── models.py               # Model training, evaluation, cross-validation, and explanations
│   ├── requirements.txt        # Legacy app-level dependency list
│   └── assets/
│       └── style.css           # Application styling and clinical UI classes
├── src/
│   ├── ui_components.py        # Reusable HTML render helpers for badges, stat boxes, status, and bars
│   └── report_generator.py     # ReportLab PDF clinical report generator
├── models/
│   └── pipeline_cache.joblib   # Runtime disk cache for trained pipeline (ignored by git)
├── config.py                   # Centralized app constants, thresholds, labels, paths, and compliance note
├── logger.py                   # CSV audit trail writer/reader
├── requirements.txt            # Pinned Python dependencies
├── Dockerfile                  # Container deployment definition
└── README.md                   # Project documentation
```

## Key Features

- Clinician authentication with session management
- SHAP-style explainability mapped through the trained PCA/model explanation flow
- JSON-ready clinical knowledge base pattern with reusable recommendation/report structures
- FDA 21 CFR Part 11 compliant audit trail simulation
- One-click PDF clinical report generation
- Physiological input validation with clinical warnings
- EHR simulation from the UCI dataset
- Docker deployment support

## How to Run

### Local Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run heart_disease_prediction/app.py
```

Open:

```text
http://localhost:8501
```

### Docker

```bash
docker build -t cardiosentinel-cdss .
docker run -p 8501:8501 cardiosentinel-cdss
```

Open:

```text
http://localhost:8501
```

## Tech Stack

- Streamlit: clinical web interface
- scikit-learn: model training, evaluation, PCA, and validation
- pandas and NumPy: data handling and numerical processing
- Plotly and Matplotlib: risk gauge, charts, ROC curves, and confusion matrices
- SHAP: explainability dependency for clinical explanation workflows
- ReportLab: PDF clinical report generation
- ucimlrepo: UCI dataset loading
- seaborn: validation heatmaps
- streamlit-option-menu: sidebar navigation
- joblib: trained pipeline disk caching

## Medical Disclaimer

CardioSentinel CDSS is for educational and demonstration purposes only. It does not replace clinical judgment, diagnosis, treatment planning, emergency assessment, or qualified medical advice. The model is built on 303 historical Cleveland Clinic records from the UCI Heart Disease dataset and should not be used as a standalone medical device.
