from pathlib import Path
import json
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
import uvicorn

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model" / "placement_model.joblib"
app = FastAPI(title="EduPredict", version="1.1.0")

class StudentInput(BaseModel):
    ssc_p: float = Field(ge=0, le=100)
    hsc_p: float = Field(ge=0, le=100)
    degree_p: float = Field(ge=0, le=100)
    workex: str
    etest_p: float = Field(ge=0, le=100)
    specialisation: str
    mba_p: float = Field(ge=0, le=100)
    degree_t: str
    hsc_s: str

@app.get("/", response_class=HTMLResponse)
def home():
    return (ROOT / "static" / "index.html").read_text(encoding="utf-8")

@app.get("/api/metrics")
def metrics():
    p = ROOT / "model" / "metrics.json"
    if not p.exists():
        return {"ready": False, "message": "Model belum dilatih"}
    return {"ready": True, **json.loads(p.read_text(encoding="utf-8"))}

@app.post("/api/predict")
def predict(data: StudentInput):
    if not MODEL_PATH.exists():
        raise HTTPException(503, "Model belum dilatih. Jalankan python train_model.py.")
    bundle = joblib.load(MODEL_PATH)
    row = pd.DataFrame([{
        "ssc_p": data.ssc_p, "hsc_p": data.hsc_p,
        "degree_p": data.degree_p, "workex": data.workex,
        "etest_p": data.etest_p, "specialisation": data.specialisation,
        "mba_p": data.mba_p, "degree_t": data.degree_t, "hsc_s": data.hsc_s
    }])
    probability = float(bundle["pipeline"].predict_proba(row)[0][1])
    pct = round(probability * 100)
    category = "Peluang relatif tinggi" if pct >= 70 else ("Peluang sedang" if pct >= 40 else "Perlu pengembangan")
    tips = []
    if data.degree_p < 70: tips.append("Perkuat nilai akademik pada jenjang sarjana.")
    if data.workex.lower() != "yes": tips.append("Cari pengalaman kerja atau magang yang relevan.")
    if data.etest_p < 70: tips.append("Latih kemampuan aptitude dan tes tertulis.")
    if data.mba_p < 70: tips.append("Tingkatkan kompetensi manajemen dan komunikasi bisnis.")
    if not tips: tips.append("Pertahankan capaian akademik dan persiapkan diri untuk wawancara.")
    return {"probability": pct, "category": category, "tips": tips}

if __name__ == "__main__":
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
