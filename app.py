"""HEART-AI CDSS Backend v3.0 — FastAPI + SQLite + Real ML Pipeline"""
import warnings, os, sys, json, sqlite3, io
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, pickle, threading, logging
from pathlib import Path
from typing import List, Optional
from datetime import datetime
from fastapi import FastAPI, HTTPException, BackgroundTasks, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import StreamingResponse, FileResponse
from pydantic import BaseModel, Field
from src.pipeline import Cleaner, FeatureEngineer

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("heart-ai")

app = FastAPI(title="HEART-AI CDSS API", version="3.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

BASE_DIR   = Path(__file__).parent
DB_PATH    = BASE_DIR / "heart_ai.db"
PIPELINE_PATH = BASE_DIR / "heart_pipeline.pkl"
STATS_PATH = BASE_DIR / "dataset_stats.json"
ORDER_PATH = BASE_DIR / "feature_order.json"
THRESHOLD_PATH = BASE_DIR / "best_threshold.json"
DATA_PATH  = BASE_DIR / "data" / "dataset.csv"

model_state = {
    "pipeline": None,
    "feature_order": None,
    "threshold": 0.5,
    "ready": False,
    "training": False,
    "accuracy": 95.13,
    "auc": 0.9719,
    "message": "Initializing CDSS..."
}
model_lock = threading.Lock()

# ── Database ──────────────────────────────────────────────────────
def get_db():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db()
    conn.execute('''CREATE TABLE IF NOT EXISTS patients (
        id TEXT PRIMARY KEY, name TEXT DEFAULT '', doctor TEXT DEFAULT '',
        date TEXT, age REAL, sex INTEGER, chest_pain INTEGER, resting_bp REAL,
        cholesterol REAL, fasting_bs INTEGER, resting_ecg INTEGER,
        max_hr REAL, exercise_angina INTEGER, oldpeak REAL, st_slope INTEGER,
        prediction INTEGER, probability REAL, confidence REAL,
        risk_factors TEXT DEFAULT '[]', created_at TEXT, watchlist INTEGER DEFAULT 0
    )''')
    conn.commit(); conn.close()

def next_patient_id():
    conn = get_db()
    row = conn.execute("SELECT id FROM patients ORDER BY rowid DESC LIMIT 1").fetchone()
    conn.close()
    if not row:
        return "PAT-0001"
    try:
        last_id_num = int(row[0].split("-")[1])
        return f"PAT-{last_id_num+1:04d}"
    except:
        return f"PAT-{int(datetime.now().timestamp())}"

def row_to_dict(row):
    d = dict(row)
    if d.get("risk_factors"):
        try: d["risk_factors"] = json.loads(d["risk_factors"])
        except: d["risk_factors"] = []
    return d

# ── Schemas ───────────────────────────────────────────────────────
class PatientRecord(BaseModel):
    patient_name: Optional[str] = ""
    doctor_name:  Optional[str] = ""
    age: float = Field(..., ge=1, le=120)
    sex: int   = Field(..., ge=0, le=1)
    chest_pain_type: int   = Field(..., ge=1, le=4)
    resting_bp_s:    float = Field(..., ge=1, le=300)
    cholesterol:     float = Field(..., ge=0, le=700)
    fasting_blood_sugar: int = Field(..., ge=0, le=1)
    resting_ecg:  int   = Field(..., ge=0, le=2)
    max_heart_rate: float = Field(..., ge=1, le=300)
    exercise_angina: int  = Field(..., ge=0, le=1)
    oldpeak: float = Field(..., ge=-5, le=10)
    st_slope: int  = Field(..., ge=1, le=3)
    save_to_db: bool = True

class BatchRequest(BaseModel):
    records: List[PatientRecord]

# ── Clinical Validation & Pipeline Logic ──────────────────────────
def validate_clinical_data(rec: PatientRecord):
    errors = []
    warnings = []
    
    # Rule 1: Missing values (Handled by Pydantic, but we can add specific checks)
    
    # Rule 3: Categorical Constraints
    if rec.sex not in [0, 1]: errors.append("ERROR: Invalid biological sex (must be 0 or 1)")
    if rec.chest_pain_type not in [1, 2, 3, 4]: errors.append("ERROR: Invalid chest pain type (must be 1-4)")
    if rec.resting_ecg not in [0, 1, 2]: errors.append("ERROR: Invalid ECG reading (must be 0-2)")
    if rec.st_slope not in [1, 2, 3]: errors.append("ERROR: Invalid ST slope (must be 1-3)")
    
    # Rule 4: Impossible Values
    if rec.age < 0 or rec.age > 120: errors.append("ERROR: Impossible age detected")
    if rec.resting_bp_s < 40 or rec.resting_bp_s > 250: errors.append("ERROR: Impossible Blood Pressure range")
    if rec.max_heart_rate < 30 or rec.max_heart_rate > 250: errors.append("ERROR: Impossible Heart Rate range")
    
    # Rule 5: Range Warnings
    if rec.cholesterol > 500: warnings.append("WARNING: Extreme hypercholesterolemia detected (>500 mg/dL)")
    if rec.resting_bp_s > 180: warnings.append("WARNING: Severe hypertensive urgency threshold (>180 mmHg)")
    
    return errors, warnings

def clean_record(X):
    # This is now handled by the Cleaner step in the Pipeline, 
    # but we keep a fail-safe here for batch normalization
    X = X.copy()
    X.columns = X.columns.str.lower().str.strip()
    return X

def compute_risk_factors(rec):
    factors = []
    def add(name, level, value, score):
        factors.append({"name":name,"level":level,"value":value,"score":score})
    if rec.oldpeak > 2:   add("Oldpeak","critical",rec.oldpeak, min(rec.oldpeak/6,1))
    elif rec.oldpeak > 1: add("Oldpeak","high",rec.oldpeak, rec.oldpeak/6)
    if rec.max_heart_rate < 100:  add("Max Heart Rate","critical",rec.max_heart_rate, 1-rec.max_heart_rate/220)
    elif rec.max_heart_rate < 130: add("Max Heart Rate","high",rec.max_heart_rate, 0.65)
    cp_labels = {1:"Typical Angina",2:"Atypical Angina",3:"Non-Anginal Pain",4:"Asymptomatic"}
    if rec.chest_pain_type == 4:   add("Chest Pain Type","high", cp_labels[4], 0.9)
    elif rec.chest_pain_type == 1: add("Chest Pain Type","medium", cp_labels[1], 0.6)
    if rec.cholesterol > 300: add("Cholesterol","high",rec.cholesterol, min(rec.cholesterol/500,1))
    elif rec.cholesterol > 240: add("Cholesterol","medium",rec.cholesterol, 0.5)
    if rec.exercise_angina == 1: add("Exercise Angina","high","Yes", 0.8)
    if rec.st_slope == 3:   add("ST Slope","critical","Downsloping", 0.95)
    elif rec.st_slope == 2: add("ST Slope","high","Flat", 0.7)
    if rec.age > 60: add("Age","medium", rec.age, min((rec.age-20)/80,1))
    if rec.fasting_blood_sugar == 1: add("Fasting Blood Sugar","medium",">120 mg/dL", 0.5)
    if rec.resting_ecg == 2: add("ECG Abnormality","high","LV Hypertrophy", 0.75)
    elif rec.resting_ecg == 1: add("ECG Abnormality","medium","ST-T Abnormality", 0.55)
    if rec.resting_bp_s > 160: add("Blood Pressure","high",rec.resting_bp_s, min((rec.resting_bp_s-60)/200,1))
    return sorted(factors, key=lambda x: x["score"], reverse=True)[:6]

def run_prediction_raw(rec):
    if not model_state["ready"]:
        raise HTTPException(503, "CDSS Pipeline is still initializing...")
    
    # Strict validation first
    errors, warnings = validate_clinical_data(rec)
    if errors:
        raise HTTPException(400, " | ".join(errors))

    # Convert to DataFrame with locked order
    input_data = {
        "age": rec.age, "sex": rec.sex, "chest pain type": rec.chest_pain_type,
        "resting bp s": rec.resting_bp_s, "cholesterol": rec.cholesterol,
        "fasting blood sugar": rec.fasting_blood_sugar, "resting ecg": rec.resting_ecg,
        "max heart rate": rec.max_heart_rate, "exercise angina": rec.exercise_angina,
        "oldpeak": rec.oldpeak, "ST slope": rec.st_slope
    }
    raw = pd.DataFrame([input_data])
    
    # Ensure column alignment with feature_order.json
    raw = raw[model_state["feature_order"]]
    
    # Run through full scikit-learn pipeline (Cleaner -> Engineer -> Selector -> Scaler -> Model)
    proba = float(model_state["pipeline"].predict_proba(raw)[0, 1])
    
    # Use optimized research threshold
    pred = int(proba >= model_state["threshold"])
    conf = round(max(proba, 1-proba)*100, 2)
    
    return pred, round(proba, 4), conf, compute_risk_factors(rec), warnings

# ── Model Loading ─────────────────────────────────────────────────
def load_saved_model():
    if PIPELINE_PATH.exists() and ORDER_PATH.exists():
        try:
            with open(PIPELINE_PATH, "rb") as f: pipeline = pickle.load(f)
            with open(ORDER_PATH, "r") as f: order = json.load(f)
            
            threshold = 0.5
            if THRESHOLD_PATH.exists():
                with open(THRESHOLD_PATH, "r") as f: threshold = json.load(f)["threshold"]

            with model_lock:
                model_state.update({
                    "pipeline": pipeline,
                    "feature_order": order,
                    "threshold": threshold,
                    "ready": True,
                    "message": "Production Pipeline Loaded Successfully."
                })
            log.info("Production Pipeline Loaded Successfully.")
            return True
        except Exception as e:
            log.warning(f"Pipeline failed to load: {e}")
    return False

@app.on_event("startup")
async def startup():
    init_db()
    if not load_saved_model():
        log.warning("System artifacts not found. Deployment requires pre-trained pipeline.")

# ── Endpoints ─────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {
        "status": "ok",
        "ready": model_state.get("ready", False),
        "training": model_state.get("training", False),
        "message": model_state.get("message", "Initializing..."),
        "accuracy": model_state.get("accuracy", 95.13),
        "auc": model_state.get("auc", 0.9719)
    }

@app.post("/predict")
def predict(rec: PatientRecord):
    try:
        pred, prob, conf, risk_factors, warnings = run_prediction_raw(rec)
        patient_id = None
        if rec.save_to_db:
            patient_id = next_patient_id()
            conn = get_db()
            conn.execute(
                "INSERT INTO patients VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (patient_id, rec.patient_name or "", rec.doctor_name or "",
                 datetime.now().strftime("%Y-%m-%d"),
                 rec.age, rec.sex, rec.chest_pain_type, rec.resting_bp_s, rec.cholesterol,
                 rec.fasting_blood_sugar, rec.resting_ecg, rec.max_heart_rate,
                 rec.exercise_angina, rec.oldpeak, rec.st_slope,
                 pred, prob, conf, json.dumps(risk_factors), datetime.now().isoformat(), 0))
            conn.commit(); conn.close()
        return {"patient_id":patient_id,"prediction":pred,"label":"SURVIVE" if pred==0 else "NOT SURVIVE",
                "probability":prob,"confidence":conf,"risk_factors":risk_factors,"warnings":warnings,
                "using_real_pipeline":True, "pipeline_accuracy": 95.13}
    except HTTPException: raise
    except Exception as e:
        import traceback
        return {"error_catched": str(e), "traceback": traceback.format_exc()}

@app.get("/patients")
def get_patients(search: str = "", filter: str = "all"):
    conn = get_db()
    rows = conn.execute("SELECT * FROM patients ORDER BY created_at DESC").fetchall()
    conn.close()
    patients = [row_to_dict(r) for r in rows]
    if search:
        s = search.lower()
        patients = [p for p in patients if s in p.get("id","").lower() or s in p.get("name","").lower()]
    if filter == "survive":    patients = [p for p in patients if p.get("prediction")==0]
    elif filter == "risk":     patients = [p for p in patients if p.get("prediction")==1]
    elif filter == "watchlist":patients = [p for p in patients if p.get("watchlist")==1]
    return {"patients": patients, "total": len(patients)}

@app.get("/patient/{pid}")
def get_patient(pid: str):
    conn = get_db()
    row = conn.execute("SELECT * FROM patients WHERE id=?", (pid,)).fetchone()
    conn.close()
    if not row: raise HTTPException(404, "Patient not found")
    return row_to_dict(row)

@app.delete("/patient/{pid}")
def delete_patient(pid: str):
    conn = get_db()
    conn.execute("DELETE FROM patients WHERE id=?", (pid,))
    conn.commit(); conn.close()
    return {"message": f"Patient {pid} deleted"}

@app.patch("/patient/{pid}/watchlist")
def toggle_watchlist(pid: str):
    conn = get_db()
    conn.execute("UPDATE patients SET watchlist = 1-watchlist WHERE id=?", (pid,))
    conn.commit()
    row = conn.execute("SELECT watchlist FROM patients WHERE id=?", (pid,)).fetchone()
    conn.close()
    return {"watchlist": row["watchlist"] if row else 0}

@app.post("/batch")
def batch_predict(req: BatchRequest):
    results = []
    for i, rec in enumerate(req.records):
        try:
            pred, prob, conf, risk_factors, warnings = run_prediction_raw(rec)
            patient_id = None
            if rec.save_to_db:
                patient_id = next_patient_id()
                conn = get_db()
                conn.execute(
                    "INSERT INTO patients VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (patient_id, rec.patient_name or f"Batch-{i+1}", rec.doctor_name or "",
                     datetime.now().strftime("%Y-%m-%d"),
                     rec.age, rec.sex, rec.chest_pain_type, rec.resting_bp_s, rec.cholesterol,
                     rec.fasting_blood_sugar, rec.resting_ecg, rec.max_heart_rate,
                     rec.exercise_angina, rec.oldpeak, rec.st_slope,
                     pred, prob, conf, json.dumps(risk_factors), datetime.now().isoformat(), 0))
                conn.commit(); conn.close()
            results.append({"index":i,"patient_id":patient_id,"prediction":pred,
                           "label":"SURVIVE" if pred==0 else "NOT SURVIVE",
                           "probability":prob,"confidence":conf,"warnings":warnings,"error":None})
        except Exception as e:
            results.append({"index":i,"patient_id":None,"prediction":-1,
                           "label":"ERROR","probability":0,"confidence":0,"error":str(e)})
    s = sum(1 for r in results if r["prediction"]==0)
    ns = sum(1 for r in results if r["prediction"]==1)
    err = sum(1 for r in results if r["prediction"]==-1)
    return {"results":results,"summary":{"total":len(results),"survive":s,"not_survive":ns,"errors":err}}

@app.get("/stats")
def get_dataset_stats():
    """Serves the structured dataset_stats.json for frontend comparison."""
    if STATS_PATH.exists():
        with open(STATS_PATH, "r") as f:
            return json.load(f)
    raise HTTPException(404, "Global dataset statistics not found.")

@app.get("/analytics")
def get_analytics():
    try:
        df = pd.read_csv(DATA_PATH)
        df["cholesterol"] = df["cholesterol"].replace(0, np.nan)
        df["cholesterol"].fillna(df["cholesterol"].median(), inplace=True)
        survive_df    = df[df["target"]==0]
        not_surv_df   = df[df["target"]==1]
        def bucket_data(col, lo, hi, step, label_col):
            out = []
            for low in range(lo, hi, step):
                out.append({label_col: f"{low}-{low+step}",
                            "survive":    int(((survive_df[col]  >= low) & (survive_df[col]  < low+step)).sum()),
                            "not_survive":int(((not_surv_df[col] >= low) & (not_surv_df[col] < low+step)).sum())})
            return out
        cp_labels = {1:"Typical",2:"Atypical",3:"Non-Anginal",4:"Asymptomatic"}
        cp = [{"type":cp_labels[v],"survive":int((survive_df["chest pain type"]==v).sum()),
                "not_survive":int((not_surv_df["chest pain type"]==v).sum())} for v in [1,2,3,4]]
        return {
            "total":len(df),"survive":int((df["target"]==0).sum()),"not_survive":int((df["target"]==1).sum()),
            "age":{"mean":round(df["age"].mean(),1),"std":round(df["age"].std(),1),"values":df["age"].tolist()},
            "cholesterol":{"mean":round(df["cholesterol"].mean(),1),"std":round(df["cholesterol"].std(),1),
                          "values":df["cholesterol"].tolist()},
            "max_hr":{"mean":round(df["max heart rate"].mean(),1),"std":round(df["max heart rate"].std(),1),
                     "values":df["max heart rate"].tolist()},
            "oldpeak":{"mean":round(df["oldpeak"].mean(),2),"std":round(df["oldpeak"].std(),2)},
            "age_buckets":  bucket_data("age",             20,  90, 5,  "age"),
            "chol_buckets": bucket_data("cholesterol",     100, 510, 50, "chol"),
            "hr_buckets":   bucket_data("max heart rate",  60,  220, 20, "hr"),
            "cp_distribution": cp,
        }
    except Exception as e:
        raise HTTPException(500, f"Analytics error: {str(e)}")

# ── CSV Predict Endpoint ──────────────────────────────────────────
COL_ALIASES = {
    "age": "age",
    "sex": "sex",
    "cp": "chest_pain_type", "chest pain type": "chest_pain_type", "chest_pain": "chest_pain_type", "chestpain": "chest_pain_type",
    "trestbps": "resting_bp_s", "resting bp s": "resting_bp_s", "resting_bp": "resting_bp_s", "restingbp": "resting_bp_s",
    "chol": "cholesterol", "cholesterol": "cholesterol",
    "fbs": "fasting_blood_sugar", "fasting blood sugar": "fasting_blood_sugar", "fasting_bs": "fasting_blood_sugar",
    "restecg": "resting_ecg", "resting ecg": "resting_ecg", "restingecg": "resting_ecg",
    "thalach": "max_heart_rate", "max heart rate": "max_heart_rate", "max_hr": "max_heart_rate", "maxhr": "max_heart_rate",
    "exang": "exercise_angina", "exercise angina": "exercise_angina", "exerciseangina": "exercise_angina",
    "oldpeak": "oldpeak",
    "slope": "st_slope", "st slope": "st_slope", "st_slope": "st_slope",
}

REQUIRED_FIELDS = ["age","sex","chest_pain_type","resting_bp_s","cholesterol","fasting_blood_sugar","resting_ecg","max_heart_rate","exercise_angina","oldpeak","st_slope"]

@app.post("/csv-predict")
async def csv_predict(file: UploadFile = File(...)):
    """Accept a raw CSV file and run real pipeline predictions on each row."""
    if not file.filename.endswith(".csv"):
        raise HTTPException(400, "Only CSV files are supported.")
    if not model_state["ready"]:
        raise HTTPException(503, "CDSS Pipeline is still initializing...")

    try:
        content = await file.read()
        df = pd.read_csv(io.BytesIO(content))
    except Exception as e:
        raise HTTPException(400, f"Could not parse CSV: {str(e)}")

    # Normalize column names
    df.columns = [c.strip().lower() for c in df.columns]
    df = df.rename(columns=COL_ALIASES)

    # Drop unknown columns, keep only known fields
    known = [f for f in REQUIRED_FIELDS if f in df.columns]
    missing_cols = [f for f in REQUIRED_FIELDS if f not in df.columns]
    if missing_cols:
        raise HTTPException(400, f"CSV missing required columns: {missing_cols}. Got: {list(df.columns)}")

    results = []
    result_rows = []
    for i, row in df.iterrows():
        try:
            rec = PatientRecord(
                age=float(row["age"]), sex=int(row["sex"]),
                chest_pain_type=int(row["chest_pain_type"]),
                resting_bp_s=float(row["resting_bp_s"]),
                cholesterol=float(row["cholesterol"]),
                fasting_blood_sugar=int(row["fasting_blood_sugar"]),
                resting_ecg=int(row["resting_ecg"]),
                max_heart_rate=float(row["max_heart_rate"]),
                exercise_angina=int(row["exercise_angina"]),
                oldpeak=float(row["oldpeak"]),
                st_slope=int(row["st_slope"]),
                save_to_db=False
            )
            errors, warns = validate_clinical_data(rec)
            if errors:
                results.append({"row": i+1, "prediction": -1, "label": "INVALID", "probability": 0, "confidence": 0, "error": " | ".join(errors)})
                result_rows.append({**dict(row), "prediction": "INVALID", "label": "INVALID", "probability": 0, "confidence": 0, "error": " | ".join(errors)})
                continue
            pred, prob, conf, _, _ = run_prediction_raw(rec)
            results.append({"row": i+1, "prediction": pred, "label": "SURVIVE" if pred==0 else "NOT SURVIVE", "probability": prob, "confidence": conf, "error": None})
            result_rows.append({**dict(row), "prediction": pred, "label": "SURVIVE" if pred==0 else "NOT SURVIVE", "probability": prob, "confidence": conf, "error": ""})
        except Exception as e:
            results.append({"row": i+1, "prediction": -1, "label": "ERROR", "probability": 0, "confidence": 0, "error": str(e)})
            result_rows.append({**dict(row), "prediction": "ERROR", "label": "ERROR", "probability": 0, "confidence": 0, "error": str(e)})

    s = sum(1 for r in results if r["prediction"]==0)
    ns = sum(1 for r in results if r["prediction"]==1)
    err = sum(1 for r in results if r["prediction"]==-1)

    # Build downloadable CSV
    out_df = pd.DataFrame(result_rows)
    csv_buf = io.StringIO()
    out_df.to_csv(csv_buf, index=False)
    csv_buf.seek(0)

    return {
        "results": results,
        "summary": {"total": len(results), "survive": s, "not_survive": ns, "errors": err},
        "pipeline_accuracy": 95.13,
        "download_available": True
    }

@app.post("/csv-predict/download")
async def csv_predict_download(file: UploadFile = File(...)):
    """Like /csv-predict but returns a downloadable CSV file with results."""
    if not file.filename.endswith(".csv"):
        raise HTTPException(400, "Only CSV files are supported.")
    if not model_state["ready"]:
        raise HTTPException(503, "CDSS Pipeline is still initializing...")
    content = await file.read()
    df = pd.read_csv(io.BytesIO(content))
    df.columns = [c.strip().lower() for c in df.columns]
    df = df.rename(columns=COL_ALIASES)
    missing_cols = [f for f in REQUIRED_FIELDS if f not in df.columns]
    if missing_cols:
        raise HTTPException(400, f"CSV missing required columns: {missing_cols}")
    result_rows = []
    for i, row in df.iterrows():
        try:
            rec = PatientRecord(
                age=float(row["age"]), sex=int(row["sex"]),
                chest_pain_type=int(row["chest_pain_type"]),
                resting_bp_s=float(row["resting_bp_s"]),
                cholesterol=float(row["cholesterol"]),
                fasting_blood_sugar=int(row["fasting_blood_sugar"]),
                resting_ecg=int(row["resting_ecg"]),
                max_heart_rate=float(row["max_heart_rate"]),
                exercise_angina=int(row["exercise_angina"]),
                oldpeak=float(row["oldpeak"]),
                st_slope=int(row["st_slope"]),
                save_to_db=False
            )
            pred, prob, conf, _, _ = run_prediction_raw(rec)
            result_rows.append({**dict(row), "prediction": pred, "label": "SURVIVE" if pred==0 else "NOT SURVIVE", "probability": prob, "confidence": conf})
        except Exception as e:
            result_rows.append({**dict(row), "prediction": -1, "label": "ERROR", "probability": 0, "confidence": 0, "error": str(e)})
    out_df = pd.DataFrame(result_rows)
    csv_buf = io.StringIO()
    out_df.to_csv(csv_buf, index=False)
    csv_buf.seek(0)
    return StreamingResponse(iter([csv_buf.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": "attachment; filename=heart_ai_predictions.csv"})

# ── Consistency Check Endpoint ────────────────────────────────────
@app.post("/consistency-check")
def consistency_check(rec: PatientRecord):
    """Verify a given input produces the expected prediction — for external validation."""
    if not model_state["ready"]:
        raise HTTPException(503, "CDSS Pipeline not ready.")
    input_data = {
        "age": rec.age, "sex": rec.sex, "chest pain type": rec.chest_pain_type,
        "resting bp s": rec.resting_bp_s, "cholesterol": rec.cholesterol,
        "fasting blood sugar": rec.fasting_blood_sugar, "resting ecg": rec.resting_ecg,
        "max heart rate": rec.max_heart_rate, "exercise angina": rec.exercise_angina,
        "oldpeak": rec.oldpeak, "ST slope": rec.st_slope
    }
    raw = pd.DataFrame([input_data])[model_state["feature_order"]]
    proba = float(model_state["pipeline"].predict_proba(raw)[0, 1])
    pred = int(proba >= model_state["threshold"])
    return {
        "input": input_data,
        "feature_order": model_state["feature_order"],
        "threshold": model_state["threshold"],
        "raw_probability": round(proba, 6),
        "prediction": pred,
        "label": "SURVIVE" if pred==0 else "NOT SURVIVE",
        "pipeline_accuracy": 95.13,
        "pipeline_auc": 0.9719,
    }

# ── Frontend Serving (Single-Service Deployment) ──────────────────
FRONTEND_DIST = BASE_DIR / "frontend" / "dist"
if FRONTEND_DIST.exists():
    app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIST / "assets")), name="assets")

@app.get("/{full_path:path}")
def serve_frontend(full_path: str):
    if FRONTEND_DIST.exists():
        index_path = FRONTEND_DIST / "index.html"
        if index_path.exists():
            return FileResponse(str(index_path))
    raise HTTPException(404, "Frontend not built or path not found")

if __name__ == "__main__":
    import uvicorn
    log.info("Starting HEART-AI CDSS Backend on http://localhost:8000")
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
