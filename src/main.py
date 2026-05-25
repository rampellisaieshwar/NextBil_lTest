from contextlib import asynccontextmanager
import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Dict
from src.model import InvoiceClassifier

# Path to the serialized model file
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "invoice_classifier.joblib")

# Global model instance
classifier = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global classifier
    # Load the model on startup
    if not os.path.exists(MODEL_PATH):
        data_path = os.path.join(BASE_DIR, "data", "sample_data.csv")
        if os.path.exists(data_path):
            print(f"Model file not found at {MODEL_PATH}. Training automatically from {data_path}...")
            import pandas as pd
            df = pd.read_csv(data_path)
            classifier = InvoiceClassifier()
            classifier.train(df['text'].tolist(), df['category'].tolist())
            classifier.save(MODEL_PATH)
            print("Model trained and saved successfully.")
        else:
            raise RuntimeError(
                f"Model file not found at {MODEL_PATH} and sample data not found at {data_path}. "
                "Please run scripts/train.py first."
            )
    else:
        print(f"Loading pre-trained model from {MODEL_PATH}...")
        classifier = InvoiceClassifier.load(MODEL_PATH)
    yield
    # Clean up on shutdown
    classifier = None

app = FastAPI(
    title="NextBill - Invoice Expense Classification API",
    description="An API to classify raw invoice/billing line item text into expense categories.",
    version="1.0.0",
    lifespan=lifespan
)

class PredictionRequest(BaseModel):
    text: str = Field(
        ..., 
        json_schema_extra={"example": "Blue Dart courier charges for warehouse delivery"}, 
        description="The raw description or line item text from the invoice."
    )

class PredictionResponse(BaseModel):
    category: str = Field(
        ..., 
        json_schema_extra={"example": "Logistics"}, 
        description="The predicted expense category."
    )
    confidence: float = Field(
        ..., 
        json_schema_extra={"example": 0.925}, 
        description="The model's confidence score for the prediction (0.0 to 1.0)."
    )
    all_confidences: Dict[str, float] = Field(
        ..., 
        description="Confidence scores for all supported categories."
    )

@app.get("/")
def read_root():
    """
    Health check endpoint to verify server status and model loading.
    """
    return {
        "status": "healthy",
        "message": "NextBill Invoice Expense Classification API is running.",
        "model_loaded": classifier is not None
    }

@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    """
    Predicts the expense category of the provided invoice text.
    """
    if classifier is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")
    
    text = request.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Input text cannot be empty.")
        
    try:
        # Predict the category
        predicted_category = classifier.predict([text])[0]
        
        # Get probability distributions for confidence score
        probs = classifier.predict_proba([text])[0]
        confidence = probs.get(predicted_category, 0.0)
        
        return PredictionResponse(
            category=predicted_category,
            confidence=confidence,
            all_confidences=probs
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")
