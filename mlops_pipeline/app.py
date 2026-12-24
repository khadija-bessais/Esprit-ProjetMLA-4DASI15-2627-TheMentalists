"""API de prédiction. Lancement : uvicorn app:app --port 8000"""
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, Request
from pydantic import ConfigDict, Field, create_model

from model_pipeline import ARTIFACTS_DIR, load_model

MEASURES = ["radius", "texture", "perimeter", "area", "smoothness", "compactness",
            "concavity", "concave_points", "symmetry", "fractal_dimension"]
FEATURES = [f"{measure}{group}" for group in (1, 2, 3) for measure in MEASURES]
# Premier patient du jeu WDBC (diagnostic : malin), proposé dans /docs
EXAMPLE = dict(zip(FEATURES, [
    17.99, 10.38, 122.8, 1001.0, 0.1184, 0.2776, 0.3001, 0.1471, 0.2419, 0.07871,
    1.095, 0.9053, 8.589, 153.4, 0.006399, 0.04904, 0.05373, 0.01587, 0.03003, 0.006193,
    25.38, 17.33, 184.6, 2019.0, 0.1622, 0.6656, 0.7119, 0.2654, 0.4601, 0.1189]))

Patient = create_model(
    "Patient",
    __config__=ConfigDict(extra="forbid", json_schema_extra={"example": EXAMPLE}),
    **{name: (float, Field(ge=0, allow_inf_nan=False)) for name in FEATURES},
)


def create_app(artifacts_dir=ARTIFACTS_DIR):
    @asynccontextmanager
    async def lifespan(api):
        api.state.model, api.state.metadata = load_model(artifacts_dir)
        yield

    api = FastAPI(title="Breast Cancer WDBC", lifespan=lifespan,
                  description="Outil pédagogique : ne remplace pas un diagnostic médical.")

    @api.get("/health")
    def health(request: Request):
        return {"status": "ok", "model_version": request.app.state.metadata["model_sha256"][:12]}

    @api.post("/predict")
    def predict(patient: Patient, request: Request):
        metadata = request.app.state.metadata
        row = pd.DataFrame([patient.model_dump()])[metadata["features"]]
        probability = float(request.app.state.model.predict_proba(row)[0, 1])
        low, high = metadata["thresholds"]["low"], metadata["thresholds"]["high"]
        zone = "benign" if probability < low else "malignant" if probability >= high else "uncertain"
        return {"probability_malignant": round(probability, 4), "zone": zone,
                "model_version": metadata["model_sha256"][:12]}

    return api


app = create_app()
