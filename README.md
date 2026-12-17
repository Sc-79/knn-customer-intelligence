# KNN Customer Intelligence Pipeline

A production-grade **K-Nearest Neighbors (KNN)** classification project that automatically ingests datasets from Kaggle via `kagglehub`, trains a tuned Scikit-Learn pipeline, and includes automated `pytest` checks and Docker support.

## Run Locally
```bash
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m src.train
python -m pytest -v