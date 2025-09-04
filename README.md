# 🌾 Crop Yield Prediction System

A complete machine learning solution for predicting crop yields based on agricultural and environmental parameters. This system achieves **97.82% accuracy** using a Gradient Boosting Regressor model.

## 🚀 Features

- **Advanced ML Model**: Gradient Boosting Regressor with 97.82% R² score
- **FastAPI Backend**: RESTful API with automatic documentation
- **Interactive Frontend**: Clean, responsive web interface
- **Real-time Predictions**: Instant yield predictions based on input parameters
- **Input Validation**: Comprehensive validation for all agricultural parameters
- **CORS Support**: Ready for production deployment

## 📊 Model Performance

| Metric     | Value                                                |
| ---------- | ---------------------------------------------------- |
| R² Score   | 97.82%                                               |
| RMSE       | 122.74                                               |
| Model Type | Gradient Boosting Regressor                          |
| Features   | 90 (including one-hot encoded categorical variables) |

## 🛠️ System Requirements

- Python 3.8 or higher
- 4GB RAM minimum
- 1GB free disk space

## 📦 Installation

### 1. Clone or Download the Project

```bash
# If using git
git clone <repository-url>
cd crop-yield-prediction

# Or download and extract the project files
```

### 2. Set Up Python Environment

```bash
# Create virtual environment (recommended)
python -m venv .venv

# Activate virtual environment
# On Windows:
.venv\Scripts\activate
# On macOS/Linux:
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Verify Model Files

Ensure these files are present in the project directory:

- `crop_yield_model.pkl` - Trained model
- `scaler.pkl` - Feature scaler
- `feature_names.pkl` - Feature names for reference

## 🚀 Quick Start

### Option 1: Using the Startup Script (Recommended)

```bash
python run_server.py
```

### Option 2: Manual Startup

```bash
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

### 3. Access the Application

- **Web Interface**: http://localhost:8000
- **API Documentation**: http://localhost:8000/docs
- **API Redoc**: http://localhost:8000/redoc

## 🌐 API Endpoints

### Core Endpoints

#### `POST /predict`

Predict crop yield based on input parameters.

**Request Body:**

```json
{
  "crop": "Rice",
  "season": "Kharif",
  "state": "Punjab",
  "annual_rainfall": 1200.5,
  "pesticide": 5000.0
}
```

**Response:**

```json
{
  "predicted_yield": 2.5543,
  "confidence_score": 0.9782,
  "input_summary": {
    "crop": "Rice",
    "season": "Kharif",
    "state": "Punjab",
    "annual_rainfall": 1200.5,
    "pesticide": 5000.0
  }
}
```

#### `GET /model-info`

Get information about the model and available options.

#### `GET /health`

Health check endpoint.

### Utility Endpoints

- `GET /crops` - Get available crop types
- `GET /seasons` - Get available seasons
- `GET /states` - Get available states/regions

## 📱 Using the Web Interface

1. **Select Parameters**: Choose crop type, season, and state from dropdowns
2. **Enter Values**: Input annual rainfall (mm) and pesticide usage
3. **Get Prediction**: Click "Predict Crop Yield" to get instant results
4. **View Results**: See predicted yield, confidence score, and input summary

## 🧪 Model Training

The model was trained using comprehensive agricultural data with the following features:

### Input Features (90 total)

- **Continuous Variables**: Annual rainfall, pesticide usage
- **Categorical Variables**:
  - Crop types (56 varieties)
  - Seasons (5 types)
  - States (29 regions)

### Training Process

1. **Data Preprocessing**: Cleaning, encoding, normalization
2. **Feature Engineering**: One-hot encoding for categorical variables
3. **Model Selection**: Tested 15+ algorithms
4. **Hyperparameter Tuning**: Optimized for best performance
5. **Validation**: Cross-validation and hold-out testing

## 📁 Project Structure

```
crop-yield-prediction/
├── app.py                          # FastAPI backend application
├── index.html                      # Frontend web interface
├── run_server.py                   # Server startup script
├── requirements.txt                # Python dependencies
├── crop_yield_model.pkl           # Trained ML model
├── scaler.pkl                     # Feature scaler
├── feature_names.pkl              # Feature names reference
├── crop-yield-prediction-97-accuracy.ipynb  # Training notebook
├── crop_yield.csv                 # Training dataset
└── README.md                      # This file
```

## 🔧 Configuration

### Environment Variables

You can configure the application using environment variables:

```bash
# Server configuration
HOST=0.0.0.0
PORT=8000
RELOAD=True

# CORS settings (for production)
ALLOWED_ORIGINS=["https://yourdomain.com"]
```

### Production Deployment

For production deployment, consider:

1. **Security**: Update CORS origins, add authentication
2. **Performance**: Use production ASGI server (e.g., Gunicorn + Uvicorn)
3. **Monitoring**: Add logging, health checks, metrics
4. **Scaling**: Use load balancers, container orchestration

## 🧪 Testing the API

### Using curl

```bash
# Health check
curl http://localhost:8000/health

# Get available crops
curl http://localhost:8000/crops

# Make prediction
curl -X POST "http://localhost:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{
       "crop": "Rice",
       "season": "Kharif",
       "state": "Punjab",
       "annual_rainfall": 1200,
       "pesticide": 5000
     }'
```

### Using Python requests

```python
import requests

# Make prediction
response = requests.post('http://localhost:8000/predict', json={
    'crop': 'Rice',
    'season': 'Kharif',
    'state': 'Punjab',
    'annual_rainfall': 1200,
    'pesticide': 5000
})

result = response.json()
print(f"Predicted yield: {result['predicted_yield']}")
```

## 🔍 Available Options

### Crop Types (56 varieties)

Rice, Wheat, Maize, Sugarcane, Cotton(Lint), Groundnut, Jowar, Bajra, Arhar/Tur, Gram, Ragi, and many more...

### Seasons (5 types)

- Kharif (Monsoon season)
- Rabi (Winter season)
- Summer
- Whole Year
- Winter
- Autumn

### States/Regions (29 locations)

All major Indian states including Punjab, Haryana, Uttar Pradesh, Maharashtra, Karnataka, Tamil Nadu, and others...

## 🚨 Troubleshooting

### Common Issues

**1. ModuleNotFoundError**

```bash
# Install missing dependencies
pip install -r requirements.txt
```

**2. Model files not found**

```bash
# Ensure model files are in the correct directory
ls -la *.pkl
```

**3. Port already in use**

```bash
# Use a different port
uvicorn app:app --port 8001
```

**4. CORS errors in browser**

- Check that the API server is running
- Verify the API URL in the frontend JavaScript

### Getting Help

1. Check the logs for detailed error messages
2. Verify all dependencies are installed
3. Ensure model files are present and not corrupted
4. Check that the port is not blocked by firewall

## 📈 Performance Optimization

### For Better Response Times

1. **Model Loading**: Models are loaded once at startup
2. **Caching**: Consider adding Redis for frequently requested predictions
3. **Async Processing**: FastAPI uses async/await for better concurrency

### For Production Scale

1. **Load Balancing**: Use multiple server instances
2. **Database**: Store predictions for analytics
3. **Monitoring**: Add APM tools like New Relic or DataDog

## 🔮 Future Enhancements

- [ ] **Batch Predictions**: Support for predicting multiple crops at once
- [ ] **Historical Analysis**: Compare predictions with actual yields
- [ ] **Weather Integration**: Real-time weather data integration
- [ ] **Mobile App**: React Native or Flutter mobile application
- [ ] **Advanced Models**: Deep learning models for even better accuracy
- [ ] **Regional Models**: Specialized models for different geographical regions

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

## 👥 Contributing

Contributions are welcome! Please feel free to submit pull requests or open issues for bugs and feature requests.

## 📞 Support

For technical support or questions:

- Open an issue in the project repository
- Check the troubleshooting section above
- Review the API documentation at `/docs`

---

**Happy Farming! 🌾**

_Empowering agriculture with artificial intelligence_
