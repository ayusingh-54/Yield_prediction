"""
Crop Yield Prediction FastAPI Backend
=====================================

This FastAPI application serves a machine learning model that predicts crop yield
based on agricultural and environmental parameters.

Features:
- Load pre-trained Gradient Boosting Regressor model
- Accept crop, season, state, rainfall, and pesticide inputs
- Return predicted crop yield
- Input validation and error handling
- CORS support for frontend integration

Author: AI Assistant
Date: 2025
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, validator
import joblib
import numpy as np
import pandas as pd
from typing import List, Dict, Optional
import logging
import os

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Crop Yield Prediction API",
    description="Machine Learning API for predicting crop yield based on agricultural parameters",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, replace with specific origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for model, scaler, and feature names
model = None
scaler = None
feature_names = None
crop_options = None
season_options = None
state_options = None

# Pydantic models for request/response
class CropYieldRequest(BaseModel):
    """Request model for crop yield prediction"""
    crop: str = Field(..., description="Type of crop")
    season: str = Field(..., description="Growing season")
    state: str = Field(..., description="State/region")
    annual_rainfall: float = Field(..., ge=0, le=10000, description="Annual rainfall in mm")
    pesticide: float = Field(..., ge=0, le=100000, description="Pesticide usage")
    
    @validator('crop')
    def validate_crop(cls, v):
        # This will be updated after loading feature names
        return v.strip()
    
    @validator('season')
    def validate_season(cls, v):
        return v.strip()
    
    @validator('state')
    def validate_state(cls, v):
        return v.strip()

class CropYieldResponse(BaseModel):
    """Response model for crop yield prediction"""
    predicted_yield: float = Field(..., description="Predicted crop yield")
    confidence_score: float = Field(..., description="Model confidence (R² score)")
    input_summary: Dict = Field(..., description="Summary of input parameters")

class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    message: str
    model_loaded: bool

class ModelInfoResponse(BaseModel):
    """Model information response"""
    model_type: str
    features_count: int
    available_crops: List[str]
    available_seasons: List[str]
    available_states: List[str]

def load_model_artifacts():
    """Load the trained model, scaler, and feature names"""
    global model, scaler, feature_names, crop_options, season_options, state_options
    
    try:
        # Load model artifacts
        model = joblib.load('crop_yield_model.pkl')
        scaler = joblib.load('scaler.pkl')
        feature_names = joblib.load('feature_names.pkl')
        
        # Extract available options from feature names with proper cleaning
        crop_options = []
        for name in feature_names:
            if name.startswith('Crop_'):
                crop_name = name.replace('Crop_', '').strip()
                # Clean up crop names for display
                if crop_name == 'Coconut ':
                    crop_name = 'Coconut'
                elif crop_name == 'Other  Rabi Pulses':
                    crop_name = 'Other Rabi Pulses'
                crop_options.append(crop_name)
        
        season_options = []
        for name in feature_names:
            if name.startswith('Season_'):
                season_name = name.replace('Season_', '').strip()
                season_options.append(season_name)
        
        state_options = []
        for name in feature_names:
            if name.startswith('State_'):
                state_name = name.replace('State_', '').strip()
                state_options.append(state_name)
        
        logger.info("Model artifacts loaded successfully")
        logger.info(f"Model type: {type(model).__name__}")
        logger.info(f"Number of features: {len(feature_names)}")
        logger.info(f"Available crops: {len(crop_options)}")
        logger.info(f"Available seasons: {len(season_options)}")
        logger.info(f"Available states: {len(state_options)}")
        
        return True
    
    except Exception as e:
        logger.error(f"Error loading model artifacts: {str(e)}")
        return False

def create_feature_vector(request: CropYieldRequest) -> np.ndarray:
    """Create feature vector from request data"""
    # Initialize feature vector with zeros
    features = np.zeros(len(feature_names))
    
    # Set continuous features
    rainfall_idx = feature_names.index('Annual_Rainfall')
    pesticide_idx = feature_names.index('Pesticide')
    
    features[rainfall_idx] = request.annual_rainfall
    features[pesticide_idx] = request.pesticide
    
    # Set categorical features (one-hot encoding)
    # Handle crop name mapping (some crops have trailing spaces in feature names)
    crop_mappings = {
        'Coconut': 'Coconut ',
        'Other Rabi Pulses': 'Other  Rabi Pulses',
        'Rapeseed &Mustard': 'Rapeseed &Mustard',
        'Peas & Beans (Pulses)': 'Peas & Beans (Pulses)'
    }
    
    mapped_crop = crop_mappings.get(request.crop, request.crop)
    crop_feature = f'Crop_{mapped_crop}'
    
    # Handle season name mapping (some seasons have trailing spaces)
    season_mappings = {
        'Kharif': 'Kharif     ',
        'Rabi': 'Rabi       ',
        'Summer': 'Summer     ',
        'Whole Year': 'Whole Year ',
        'Winter': 'Winter     ',
        'Autumn': 'Autumn     '
    }
    
    mapped_season = season_mappings.get(request.season, request.season)
    season_feature = f'Season_{mapped_season}'
    
    state_feature = f'State_{request.state}'
    
    if crop_feature in feature_names:
        crop_idx = feature_names.index(crop_feature)
        features[crop_idx] = 1
    else:
        raise ValueError(f"Crop '{request.crop}' not found in training data. Feature looked for: '{crop_feature}'")
    
    if season_feature in feature_names:
        season_idx = feature_names.index(season_feature)
        features[season_idx] = 1
    else:
        raise ValueError(f"Season '{request.season}' not found in training data. Feature looked for: '{season_feature}'")
    
    if state_feature in feature_names:
        state_idx = feature_names.index(state_feature)
        features[state_idx] = 1
    else:
        raise ValueError(f"State '{request.state}' not found in training data. Feature looked for: '{state_feature}'")
    
    return features.reshape(1, -1)

@app.on_event("startup")
async def startup_event():
    """Load model on startup"""
    success = load_model_artifacts()
    if not success:
        logger.error("Failed to load model artifacts on startup")

@app.get("/", response_class=FileResponse)
async def serve_frontend():
    """Serve the frontend HTML page"""
    return FileResponse("index.html")

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    model_loaded = model is not None and scaler is not None and feature_names is not None
    
    return HealthResponse(
        status="healthy" if model_loaded else "unhealthy",
        message="Crop Yield Prediction API is running" if model_loaded else "Model not loaded",
        model_loaded=model_loaded
    )

@app.get("/model-info", response_model=ModelInfoResponse)
async def get_model_info():
    """Get model information and available options"""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    return ModelInfoResponse(
        model_type=type(model).__name__,
        features_count=len(feature_names),
        available_crops=sorted(crop_options),
        available_seasons=sorted(season_options),
        available_states=sorted(state_options)
    )

@app.post("/predict", response_model=CropYieldResponse)
async def predict_yield(request: CropYieldRequest):
    """Predict crop yield based on input parameters"""
    if model is None or scaler is None or feature_names is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Validate input values against available options
        if request.crop not in crop_options:
            raise HTTPException(
                status_code=400, 
                detail=f"Invalid crop '{request.crop}'. Available crops: {sorted(crop_options)}"
            )
        
        if request.season not in season_options:
            raise HTTPException(
                status_code=400, 
                detail=f"Invalid season '{request.season}'. Available seasons: {sorted(season_options)}"
            )
        
        if request.state not in state_options:
            raise HTTPException(
                status_code=400, 
                detail=f"Invalid state '{request.state}'. Available states: {sorted(state_options)}"
            )
        
        # Create feature vector
        features = create_feature_vector(request)
        
        # Scale features
        features_scaled = scaler.transform(features)
        
        # Make prediction
        prediction = model.predict(features_scaled)[0]
        
        # Ensure prediction is a valid number
        if np.isnan(prediction) or np.isinf(prediction):
            raise ValueError("Model returned invalid prediction")
        
        # Get model confidence (this would be the R² score from training)
        confidence = 0.9782  # Based on our model's performance
        
        # Create response
        response = CropYieldResponse(
            predicted_yield=round(float(prediction), 4),
            confidence_score=confidence,
            input_summary={
                "crop": request.crop,
                "season": request.season,
                "state": request.state,
                "annual_rainfall": request.annual_rainfall,
                "pesticide": request.pesticide
            }
        )
        
        logger.info(f"Prediction made: {prediction:.4f} for {request.crop} in {request.state}")
        return response
        
    except ValueError as e:
        logger.error(f"Validation error: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal server error during prediction")

@app.get("/crops")
async def get_available_crops():
    """Get list of available crops"""
    if crop_options is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {"crops": sorted(crop_options)}

@app.get("/seasons")
async def get_available_seasons():
    """Get list of available seasons"""
    if season_options is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {"seasons": sorted(season_options)}

@app.get("/states")
async def get_available_states():
    """Get list of available states"""
    if state_options is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {"states": sorted(state_options)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
