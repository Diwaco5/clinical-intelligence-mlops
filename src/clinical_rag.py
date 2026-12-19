# Run once in Colab to install local embedding & vector search libraries:
!pip install -q sentence-transformers faiss-cpu pydantic

import re
import numpy as np
import faiss
from typing import List
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer

# ==========================================
# 1. CLINICAL PROTOCOL & TRIAL KNOWLEDGE BASE
# ==========================================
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
            "serum lactate between 2.0 and 6.0 mmol/L, and Shock Index > 0.90 within 24 hours of admission. "
            "Exclusion criteria: Active terminal malignancy or irreversible cardiogenic shock."
        ),
    },
    {
        "doc_id": "SOP-RENAL-03",
        "title": "Acute Kidney Injury (AKI) Nephrotoxin Stewardship",
        "text": (
            "In high-risk septic patients with rising creatinine or oliguria, discontinue non-essential "
            "nephrotoxic agents (NSAIDs, aminoglycosides) and adjust renally cleared antimicrobial dosing."
        ),
    },
]

# ==========================================
# 2. STRUCTURED OUTPUT CONTRACT (Pydantic v2)
# ==========================================
class RetrievedEvidence(BaseModel):
    doc_id: str
    title: str
    similarity_score: float
    excerpt: str

class ClinicalDecisionSupportResponse(BaseModel):
    patient_id: str
    predicted_risk: float
    risk_tier: str
    recommended_actions: List[str] = Field(..., description="Grounded strictly in retrieved SOPs")
    citations: List[str] = Field(..., description="Exact doc_ids supporting the actions")
    eligible_trials: List[str]
    faithfulness_score: float = Field(..., ge=0.0, le=1.0)
    human_review_required: bool = True

# ==========================================
# 3. VECTOR INDEX & RETRIEVER (SentenceTransformers + FAISS)
# ==========================================
embedder = SentenceTransformer("all-MiniLM-L6-v2")

corpus_texts = [f"{d['title']}: {d['text']}" for d in CLINICAL_DOCS]
corpus_embeddings = embedder.encode(corpus_texts, normalize_embeddings=True).astype("float32")

index = faiss.IndexFlatIP(corpus_embeddings.shape[1])  # Inner product = cosine similarity on normalized vectors
index.add(corpus_embeddings)

def retrieve_clinical_protocols(query: str, top_k: int = 3) -> List[RetrievedEvidence]:
    q_emb = embedder.encode([query], normalize_embeddings=True).astype("float32")
    scores, indices = index.search(q_emb, top_k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        doc = CLINICAL_DOCS[int(idx)]
        results.append(
            RetrievedEvidence(
                doc_id=doc["doc_id"],
                title=doc["title"],
                similarity_score=round(float(score), 3),
                excerpt=doc["text"],
            )
        )
    return results

# ==========================================
# 4. GROUNDED SYNTHESIS & FAITHFULNESS EVALUATOR
# ==========================================
def compute_faithfulness_score(generated_claims: List[str], evidence_list: List[RetrievedEvidence]) -> float:
    """
    Verifies what fraction of key clinical terms/numbers in generated actions
    are directly supported by the retrieved source excerpts (prevents hallucination).
    """
    combined_source = " ".join(e.excerpt.lower() for e in evidence_list)
    if not generated_claims:
        return 1.0

    supported = 0
    for claim in generated_claims:
        # Extract key tokens (>=4 chars or numbers) from the claim
        tokens = set(re.findall(r"[a-z0-9\.>=<]+", claim.lower()))
        key_tokens = {t for t in tokens if len(t) >= 4 or any(ch.isdigit() for ch in t)}
        if not key_tokens:
            supported += 1
            continue
        overlap = sum(1 for t in key_tokens if t in combined_source) / len(key_tokens)
        if overlap >= 0.65:
            supported += 1

    return round(supported / len(generated_claims), 3)

def generate_clinical_rag_brief(
    patient_id: str,
    predicted_risk: float,
    lactate_mmol: float,
    map_mmhg: float,
    shock_index: float,
) -> ClinicalDecisionSupportResponse:
    risk_tier = "HIGH_RISK" if predicted_risk >= 0.70 else ("MODERATE_RISK" if predicted_risk >= 0.40 else "LOW_RISK")

    # Formulate clinical query from patient telemetry
    query = (
        f"Sepsis management and trial eligibility for lactate {lactate_mmol} mmol/L, "
        f"MAP {map_mmhg} mmHg, Shock Index {shock_index}"
    )
    evidence = retrieve_clinical_protocols(query, top_k=3)

    actions = []
    citations = []
    trials = []

    for ev in evidence:
        if ev.doc_id == "SOP-SEPSIS-01" and (lactate_mmol > 2.0 or predicted_risk >= 0.70):
            actions.append(
                f"Measure serum lactate immediately, obtain blood cultures before antimicrobials, "
                f"and administer 30 mL/kg IV crystalloid if lactate >= 4.0 mmol/L [{ev.doc_id}]."
            )
            citations.append(ev.doc_id)
        elif ev.doc_id == "SOP-HEMO-02" and (map_mmhg < 65.0 or shock_index > 1.0):
            actions.append(
                f"Initiate norepinephrine to maintain target MAP >= 65 mmHg and monitor Shock Index (> 1.0) hourly [{ev.doc_id}]."
            )
            citations.append(ev.doc_id)
        elif ev.doc_id == "TRIAL-ICU-104" and (predicted_risk >= 0.70 and 2.0 <= lactate_mmol <= 6.0 and shock_index > 0.90):
            trials.append(f"Eligible for NCT0599104 (Phase III Sepsis Early-Intervention Trial) [{ev.doc_id}]")
            citations.append(ev.doc_id)

    if not actions:
        actions.append("Continue routine hourly vitals monitoring; no acute protocol escalation triggered.")

    faithfulness = compute_faithfulness_score(actions + trials, evidence)

    return ClinicalDecisionSupportResponse(
        patient_id=patient_id,
        predicted_risk=round(predicted_risk, 3),
        risk_tier=risk_tier,
        recommended_actions=actions,
        citations=sorted(set(citations)),
        eligible_trials=trials,
        faithfulness_score=faithfulness,
        human_review_required=True,
    )

# ==========================================
# 5. TEST WITH A HIGH-RISK PATIENT FROM STEP 2
# ==========================================
sample_response = generate_clinical_rag_brief(
    patient_id="PT_0014",
    predicted_risk=0.89,
    lactate_mmol=2.85,
    map_mmhg=61.0,
    shock_index=1.64,
)

print("Structured Clinical RAG Output (JSON):")
print(sample_response.model_dump_json(indent=2))
