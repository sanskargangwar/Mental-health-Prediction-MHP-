import os
import joblib
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
import pandas as pd
from pathlib import Path
from typing import Literal
from fastapi.middleware.cors import CORSMiddleware

BASE_DIR = Path(__file__).parent
model = joblib.load(BASE_DIR / 'Mental_health_Model.pkl')
top_countries = ['Other','India','USA','Canada', 'Australia', 'UK', 'Germany', 'Mexico', 'Turkey', 'France']
app = FastAPI()

# The UI is served from the same origin, so CORS only matters for other front-ends.
# In production set ALLOWED_ORIGINS="https://your-domain.com" (comma separated).
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("ALLOWED_ORIGINS", "*").split(","),
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"]
)

class InputData(BaseModel):
    # Define the expected input features here
    Age: int = Field(..., ge=0, le=120, description="Age must be between 0 and 120")
    Gender: Literal['Male', 'Female', 'Other']
    Country: str
    Academic_Level: Literal['High School', 'Graduate','Undergraduate']
    Most_Used_Platform: Literal[ 'Facebook',  'LinkedIn', 'Instagram',  'Snapchat',   'Twitter',   'YouTube',
    'TikTok','LINE', 'KakaoTalk', 'VKontakte',  'WhatsApp',    'WeChat']
    Purpose_Of_Use: Literal ['Networking', 'Education', 'Entertainment', 'News']
    Avg_Daily_Usage_Hours: float = Field(..., ge=0, le=24, description="Average daily usage hours must be between 0 and 24")
    Daily_Unlocks: int = Field(..., ge=0)
    Study_Hours: float = Field(..., ge=0, le=24, description="Study hours must be between 0 and 24")
    Physical_Activity_Hours: float = Field(..., ge=0, le=24, description="Physical activity hours must be between 0 and 24")
    Sleep_Hours_Per_Night: float = Field(..., ge=0, le=24, description="Sleep hours per night must be between 0 and 24")
    Stress_Level: Literal['Low', 'Medium', 'High','Very High']
@app.get("/")
def home():
    return FileResponse(BASE_DIR / "index.html")

@app.get("/health")
def health():
    return {"status": "ok"}

# Describe what we send back
class PredictionResponse(BaseModel):
    predicted_mental_health_score: float

@app.post("/predict", response_model=PredictionResponse)
def predict(data: InputData): # when the send the data to the API, it will be validated against the InputData model that will will correct or not
    country_group = data.Country if data.Country in top_countries else 'Other'
    input_row = pd.DataFrame([{
        'Age': data.Age,
        'Gender': data.Gender,
        'Country': data.Country,
        'Academic_Level': data.Academic_Level,
        'Most_Used_Platform': data.Most_Used_Platform,
        'Purpose_Of_Use': data.Purpose_Of_Use,
        'Avg_Daily_Usage_Hours': data.Avg_Daily_Usage_Hours,
        'Daily_Unlocks': data.Daily_Unlocks,
        'Study_Hours': data.Study_Hours,
        'Physical_Activity_Hours': data.Physical_Activity_Hours,
        'Sleep_Hours_Per_Night': data.Sleep_Hours_Per_Night,
        'Stress_Level': data.Stress_Level,
        'Grouped_country': country_group  # must match the training column name (lowercase c)
    }])

    prediction = float(model.predict(input_row)[0])
    return PredictionResponse(predicted_mental_health_score=round(prediction, 2))