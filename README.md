# Clinical Intelligence MLOps Platform (`PySpark` • `PyTorch` • `MLflow` • `Clinical RAG` • `FastAPI`)

An end-to-end healthcare machine learning and clinical decision-support microservice uniting distributed physiological feature engineering, deep learning risk scoring, and citation-grounded Retrieval-Augmented Generation (RAG).

## System Architecture
1. **Medallion ETL Pipeline (`src/spark_etl.py`):** Ingests longitudinal ICU patient vitals into Bronze/Silver/Gold Parquet layers using **PySpark**, enforcing physiological range guardrails and computing leak-free causal 6-hour rolling window features (`rowsBetween(-5, 0)`) and Shock Index metrics.
2. **Deep Learning & Experiment Tracking (`src/train_pytorch.py`):** Trains a class-weighted **PyTorch** neural network (`ClinicalRiskNet`) using patient-grouped splits (`GroupShuffleSplit`) to prevent data leakage, logging `PR-AUC`, `ROC-AUC`, and versioned model/scaler artifacts in **MLflow**.
3. **Citation-Grounded Clinical RAG (`src/clinical_rag.py`):** Indexes Surviving Sepsis Campaign protocols and ICU clinical trial criteria into a **FAISS** vector index (`SentenceTransformers`), outputting structured **Pydantic v2** clinical briefs with inline citations and automated faithfulness checks.
4. **Production Serving & CI/CD (`src/api.py`, `tests/test_pipeline.py`):** Serves unified risk assessments and protocol guidance via **FastAPI**, validated with automated **pytest** integration tests and GitHub Actions CI.

## Quickstart
```bash
pip install -r requirements.txt
pytest -v
uvicorn src.api:app --reload
```
