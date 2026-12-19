import os
from contextlib import asynccontextmanager
from typing import List
import joblib
import numpy as np
import torch
import torch.nn as nn
import faiss
from fastapi import FastAPI
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer

class ClinicalRiskNet(nn.Module):
    def __init__(self, in_features: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)

CLINICAL_DOCS = [
    {
        "doc_id": "SOP-SEPSIS-01",
        "title": "Surviving Sepsis Campaign — Hour-1 Bundle",
        "text": (
            "For patients with suspected sepsis or lactate > 2.0 mmol/L, measure serum lactate "
            "immediately, obtain blood cultures prior to administering broad-spectrum antimicrobials, "
            "and administer 30 mL/kg IV crystalloid fluid within 3 hours for hypotension or lactate >= 4.0 mmol/L."
        ),
    },
    {
        "doc_id": "SOP-HEMO-02",
        "title": "Hemodynamic & Vasopressor Management Protocol",
        "text": (
            "If Mean Arterial Pressure (MAP) remains < 65 mmHg during or after fluid resuscitation, "
            "initiate norepinephrine as the first-line vasopressor to maintain a target MAP >= 65 mmHg. "
            "Monitor Shock Index (HR/MAP) hourly; values > 1.0 indicate persistent hemodynamic instability."
        ),
    },
    {
        "doc_id": "TRIAL-ICU-104",
        "title": "Phase III Sepsis Biomarker & Early-Intervention Trial (NCT0599104)",
        "text": (
            "Inclusion criteria: Adult ICU patients (age >= 18) with predicted deterioration risk >= 0.70, "
            "serum lactate between 2.0 and 6.0 mmol/L, and Shock Index > 0.90 within 24 hours of admission."
        ),
    },
]

class PatientTelemetryInput(BaseModel):
    patient_id: str = Field(..., example="PT_0014")
    heart_rate: float = Field(..., ge=30, le=220)
    map_mmhg: float = Field(..., ge=25, le=180)
    lactate_mmol: float = Field(..., ge=0.2, le=25.0)
    hr_6h_mean: float = Field(..., ge=30, le=220)
    hr_6h_max: float = Field(..., ge=30, le=220)
    map_6h_min: float = Field(..., ge=25, le=180)
    lactate_6h_mean: float = Field(..., ge=0.2, le=25.0)
    lactate_1h_delta: float = Field(default=0.0)
    hr_1h_delta: float = Field(default=0.0)

class ClinicalIntelligenceOutput(BaseModel):
    patient_id: str
    shock_index: float
    predicted_risk: float
    risk_tier: str
    recommended_actions: List[str]
    citations: List[str]
    eligible_trials: List[str]
    human_review_required: bool = True

state = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    prep_path = "artifacts/preprocessor.joblib"
    weights_path = "artifacts/clinical_risk_net.pt"
    if os.path.exists(prep_path) and os.path.exists(weights_path):
        bundle = joblib.load(prep_path)
        state["scaler"] = bundle["scaler"]
        state["features"] = bundle["features"]
        net = ClinicalRiskNet(len(bundle["features"]))
        net.load_state_dict(torch.load(weights_path, map_location="cpu"))
        net.eval()
        state["model"] = net

    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    corpus = [f"{d['title']}: {d['text']}" for d in CLINICAL_DOCS]
    embs = embedder.encode(corpus, normalize_embeddings=True).astype("float32")
    idx = faiss.IndexFlatIP(embs.shape[1])
    idx.add(embs)
    state["embedder"] = embedder
    state["index"] = idx
    yield
    state.clear()

app = FastAPI(title="Clinical Intelligence MLOps API", version="1.0.0", lifespan=lifespan)

@app.get("/health")
def health_check():
    return {"status": "healthy", "pytorch_loaded": "model" in state, "rag_index_ready": "index" in state}

@app.post("/assess-patient", response_model=ClinicalIntelligenceOutput)
def assess_patient(payload: PatientTelemetryInput):
    shock_index = round(payload.heart_rate / payload.map_mmhg, 3)
    shock_index_6h = round(payload.hr_6h_mean / max(25.0, payload.map_6h_min), 3)

    if "model" in state and "scaler" in state:
        row = np.array([[
            payload.heart_rate, payload.map_mmhg, payload.lactate_mmol, shock_index,
            payload.hr_6h_mean, payload.hr_6h_max, payload.map_6h_min,
            payload.lactate_6h_mean, shock_index_6h,
            payload.lactate_1h_delta, payload.hr_1h_delta
        ]], dtype=np.float32)
        scaled = state["scaler"].transform(row)
        with torch.no_grad():
            prob = float(torch.sigmoid(state["model"](torch.tensor(scaled, dtype=torch.float32))).item())
    else:
        z = -3.0 + 0.9 * payload.lactate_mmol + 1.5 * max(0.0, shock_index - 0.8)
        prob = float(1.0 / (1.0 + np.exp(-z)))

    risk_tier = "HIGH_RISK" if prob >= 0.70 else ("MODERATE_RISK" if prob >= 0.40 else "LOW_RISK")

    query = f"Sepsis protocol and trial eligibility for lactate {payload.lactate_mmol}, MAP {payload.map_mmhg}, Shock Index {shock_index}"
    q_emb = state["embedder"].encode([query], normalize_embeddings=True).astype("float32")
    _, indices = state["index"].search(q_emb, 3)

    actions, citations, trials = [], [], []
    for idx in indices[0]:
        doc = CLINICAL_DOCS[int(idx)]
        if doc["doc_id"] == "SOP-SEPSIS-01" and (payload.lactate_mmol > 2.0 or prob >= 0.70):
            actions.append(f"Measure serum lactate, draw blood cultures before antibiotics, and prepare 30 mL/kg IV crystalloid [{doc['doc_id']}].")
            citations.append(doc["doc_id"])
        elif doc["doc_id"] == "SOP-HEMO-02" and (payload.map_mmhg < 65.0 or shock_index > 1.0):
            actions.append(f"Initiate norepinephrine to maintain MAP >= 65 mmHg and monitor Shock Index hourly [{doc['doc_id']}].")
            citations.append(doc["doc_id"])
        elif doc["doc_id"] == "TRIAL-ICU-104" and (prob >= 0.70 and 2.0 <= payload.lactate_mmol <= 6.0 and shock_index > 0.90):
            trials.append(f"Eligible for NCT0599104 (Phase III Sepsis Early-Intervention Trial) [{doc['doc_id']}]")
            citations.append(doc["doc_id"])

    if not actions:
        actions.append("Continue standard hourly ICU telemetry monitoring; no acute protocol escalation triggered.")

    return ClinicalIntelligenceOutput(
        patient_id=payload.patient_id,
        shock_index=shock_index,
        predicted_risk=round(prob, 3),
        risk_tier=risk_tier,
        recommended_actions=actions,
        citations=sorted(set(citations)),
        eligible_trials=trials,
        human_review_required=True,
    )
