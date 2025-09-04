#!/usr/bin/env python3
"""
Crop Yield Prediction Server Startup Script
===========================================

This script starts the FastAPI server for the crop yield prediction system.
It includes error handling and ensures all required model files are present.

Usage:
    python run_server.py

The server will start on http://localhost:8000
- API documentation: http://localhost:8000/docs
- Frontend interface: http://localhost:8000
"""

import os
import sys
import subprocess
import logging
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def check_required_files():
    """Check if all required model files exist"""
    required_files = [
        'crop_yield_model.pkl',
        'scaler.pkl', 
        'feature_names.pkl',
        'app.py',
        'index.html'
    ]
    
    missing_files = []
    for file in required_files:
        if not os.path.exists(file):
            missing_files.append(file)
    
    if missing_files:
        logger.error(f"Missing required files: {missing_files}")
        logger.error("Please ensure the model has been trained and saved properly.")
        return False
    
    logger.info("All required files found.")
    return True

def check_dependencies():
    """Check if required Python packages are installed"""
    required_packages = ['fastapi', 'uvicorn', 'joblib', 'scikit-learn', 'numpy', 'pandas']
    
    missing_packages = []
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        logger.error(f"Missing required packages: {missing_packages}")
        logger.error("Please install them using: pip install -r requirements.txt")
        return False
    
    logger.info("All required packages are installed.")
    return True

def start_server():
    """Start the FastAPI server"""
    logger.info("Starting Crop Yield Prediction API server...")
    logger.info("Server will be available at: http://localhost:8000")
    logger.info("API documentation at: http://localhost:8000/docs")
    logger.info("Press Ctrl+C to stop the server")
    
    try:
        subprocess.run([
            sys.executable, '-m', 'uvicorn', 
            'app:app', 
            '--host', '0.0.0.0', 
            '--port', '8000', 
            '--reload'
        ])
    except KeyboardInterrupt:
        logger.info("Server stopped by user.")
    except Exception as e:
        logger.error(f"Error starting server: {e}")

if __name__ == "__main__":
    print("=" * 60)
    print("🌾 Crop Yield Prediction System")
    print("=" * 60)
    
    # Check if we're in the right directory
    if not os.path.exists('app.py'):
        logger.error("app.py not found. Please run this script from the project directory.")
        sys.exit(1)
    
    # Check all requirements
    if not check_required_files():
        sys.exit(1)
    
    if not check_dependencies():
        sys.exit(1)
    
    # Start the server
    start_server()
