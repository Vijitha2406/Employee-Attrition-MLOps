
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="Employee Attrition Prediction API")

model = joblib.load("models/logistic_regression.joblib")


class Employee(BaseModel):
    age: int
    monthly_salary: float
    years_at_company: float
    overtime: str
    job_satisfaction: int
    commute_distance_km: float
    department: str


@app.get("/")
def home():
    return {"message": "Employee Attrition Prediction API is running"}


@app.post("/predict")
def predict(employee: Employee):

    data = pd.DataFrame([employee.dict()])

    prediction = model.predict(data)[0]

    return {
        "attrition_prediction": prediction,
        "message": "Employee may leave" if prediction == "yes"
        else "Employee is likely to stay"
    }
