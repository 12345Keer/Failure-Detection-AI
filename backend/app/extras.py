"""AI agent chat and Random Forest failure prediction."""
from functools import lru_cache
import json
import os

import numpy as np
from fastapi import APIRouter, Depends, HTTPException
from google.genai import types
from pydantic import BaseModel
from sklearn.ensemble import RandomForestClassifier
from sqlalchemy.orm import Session

from . import models, schemas
from .database import get_db
from .llm import get_client
from .services.risk_engine import calculate_risk

router = APIRouter(prefix="/api", tags=["Agents & Early Warning"])
LABELS = ["Safe", "Low Risk", "Moderate", "High", "Critical"]


def label_for(score: float) -> str:
    return LABELS[min(int(score // 20), 4)]


@lru_cache
def model():
    # Trained on SYNTHETIC data labelled by the project's own risk formula.
    rng = np.random.default_rng(42)
    X = rng.integers(1, 6, size=(3000, 7))
    names = list(schemas.RiskInput.model_fields)[:7]
    y = []
    for row in X:
        data = schemas.RiskInput(**dict(zip(names, map(int, row))))
        score = calculate_risk(data)["overall_risk_score"] + rng.normal(0, 5)
        y.append(label_for(max(score, 0)))
    return RandomForestClassifier(n_estimators=100, random_state=42).fit(X, y), names


@router.post("/predict")
def predict(data: schemas.RiskInput):
    score = calculate_risk(data)["overall_risk_score"]
    forest, names = model()
    d = data.model_dump()
    probs = forest.predict_proba([[d[n] for n in names]])[0]
    by_label = {k: round(float(v) * 100, 1) for k, v in zip(forest.classes_, probs)}
    best = max(by_label, key=by_label.get)
    return {"score": score, "level": label_for(score), "ml_level": best,
            "confidence": by_label[best],
            "probabilities": {k: by_label.get(k, 0) for k in LABELS}}


class ChatIn(BaseModel):
    agent: str
    message: str
    history: list[dict] = []


@router.post("/projects/{project_id}/chat")
def chat(project_id: int, body: ChatIn, db: Session = Depends(get_db)):
    project = db.get(models.Project, project_id)
    if not project:
        raise HTTPException(404, "Project not found")
    context = schemas.ProjectOut.model_validate(project).model_dump(
        mode="json", exclude={"risk_mitigation"})
    roles = {
        "research": ("You are a market research agent. Search the web and name sources.",
                     [types.Tool(google_search=types.GoogleSearch())]),
        "math": ("You are a finance maths agent. Calculate runway and ROI with code.",
                 [types.Tool(code_execution=types.ToolCodeExecution())]),
        "code": ("You are a code review agent.", None),
    }
    role, tools = roles.get(body.agent, roles["code"])
    prompt = (f"Project data: {json.dumps(context)}\n"
              f"Conversation: {json.dumps(body.history[-8:])}\nUser: {body.message}")
    try:
        res = get_client().models.generate_content(
            model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"), contents=prompt,
            config=types.GenerateContentConfig(system_instruction=role, tools=tools))
    except Exception as e:
        raise HTTPException(502, f"Agent failed: {e}")
    return {"reply": res.text or "No answer returned."}
