#!/usr/bin/env python3
"""
Simple server startup script for the crop yield prediction API
"""
import uvicorn

if __name__ == "__main__":
    print("Starting Crop Yield Prediction API server...")
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
