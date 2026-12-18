import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional

# 1. Initialize the FastAPI app and load the trained pipeline once at startup
app = FastAPI(title="Public Grievance Priority API", version="1.0")
model_pipeline = joblib.load("grievance_priority_pipeline.joblib")

# 2. Define the expected JSON input schema (allows None/null for missing values)
class GrievanceRequest(BaseModel):
    Department_ID: int
    Text_Length: int
    Urgency_Keyword_Score: Optional[float] = None
    Citizen_Prior_Filings: int
    Days_Pending: Optional[float] = None

# 3. Health check endpoint
@app.get("/")
def health_check():
    return {"status": "online", "model": "grievance_priority_pipeline.joblib"}

# 4. Prediction endpoint
@app.post("/predict")
def predict_priority(ticket: GrievanceRequest):
    # Convert incoming JSON into a single-row DataFrame matching training columns
    input_df = pd.DataFrame([ticket.model_dump()])
    
    # Run inference through the saved preprocessing + model pipeline
    prob = float(model_pipeline.predict_proba(input_df)[0, 1])
    pred = int(model_pipeline.predict(input_df)[0])
    
    return {
        "escalation_probability": round(prob, 4),
        "predicted_priority": pred,
        "priority_label": "High Priority (Ministerial Escalation)" if pred == 1 else "Routine"
    }