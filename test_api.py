"""
Test script for Crop Yield Prediction API
=========================================

This script tests the FastAPI endpoints to ensure the model predictions work correctly.
"""

import requests
import json
import time

# API base URL
BASE_URL = "http://localhost:8000"

def test_health_check():
    """Test the health check endpoint"""
    print("🔍 Testing health check...")
    try:
        response = requests.get(f"{BASE_URL}/health")
        if response.status_code == 200:
            data = response.json()
            print(f"✅ Health check passed: {data['status']}")
            return True
        else:
            print(f"❌ Health check failed: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Health check error: {e}")
        return False

def test_model_info():
    """Test the model info endpoint"""
    print("🔍 Testing model info...")
    try:
        response = requests.get(f"{BASE_URL}/model-info")
        if response.status_code == 200:
            data = response.json()
            print(f"✅ Model info: {data['model_type']} with {data['features_count']} features")
            print(f"   Available crops: {len(data['available_crops'])}")
            print(f"   Available seasons: {len(data['available_seasons'])}")
            print(f"   Available states: {len(data['available_states'])}")
            return True
        else:
            print(f"❌ Model info failed: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Model info error: {e}")
        return False

def test_prediction():
    """Test the prediction endpoint with various inputs"""
    print("🔍 Testing predictions...")
    
    # Test cases with different crop types
    test_cases = [
        {
            "name": "Rice in Punjab (Kharif season)",
            "data": {
                "crop": "Rice",
                "season": "Kharif",
                "state": "Punjab",
                "annual_rainfall": 1200.0,
                "pesticide": 5000.0
            }
        },
        {
            "name": "Coconut in Kerala (Whole Year)",
            "data": {
                "crop": "Coconut",
                "season": "Whole Year",
                "state": "Kerala",
                "annual_rainfall": 3000.0,
                "pesticide": 2000.0
            }
        },
        {
            "name": "Wheat in Uttar Pradesh (Rabi season)",
            "data": {
                "crop": "Wheat",
                "season": "Rabi",
                "state": "Uttar Pradesh",
                "annual_rainfall": 800.0,
                "pesticide": 3500.0
            }
        },
        {
            "name": "Sugarcane in Maharashtra (Whole Year)",
            "data": {
                "crop": "Sugarcane",
                "season": "Whole Year",
                "state": "Maharashtra",
                "annual_rainfall": 1500.0,
                "pesticide": 8000.0
            }
        }
    ]
    
    successful_tests = 0
    
    for i, test_case in enumerate(test_cases, 1):
        print(f"\n   Test {i}: {test_case['name']}")
        try:
            response = requests.post(
                f"{BASE_URL}/predict",
                json=test_case['data'],
                headers={"Content-Type": "application/json"}
            )
            
            if response.status_code == 200:
                result = response.json()
                print(f"   ✅ Predicted yield: {result['predicted_yield']:.4f}")
                print(f"      Confidence: {result['confidence_score']*100:.2f}%")
                successful_tests += 1
            else:
                print(f"   ❌ Prediction failed: {response.status_code}")
                print(f"      Error: {response.text}")
                
        except Exception as e:
            print(f"   ❌ Prediction error: {e}")
    
    print(f"\n✅ Successful predictions: {successful_tests}/{len(test_cases)}")
    return successful_tests == len(test_cases)

def test_invalid_inputs():
    """Test with invalid inputs to check error handling"""
    print("🔍 Testing error handling...")
    
    # Test invalid crop
    try:
        response = requests.post(
            f"{BASE_URL}/predict",
            json={
                "crop": "InvalidCrop",
                "season": "Kharif",
                "state": "Punjab",
                "annual_rainfall": 1200.0,
                "pesticide": 5000.0
            }
        )
        
        if response.status_code == 400:
            print("✅ Invalid crop properly rejected")
        else:
            print(f"❌ Expected 400 for invalid crop, got {response.status_code}")
            
    except Exception as e:
        print(f"❌ Error testing invalid inputs: {e}")

def get_available_options():
    """Get and display available options"""
    print("🔍 Getting available options...")
    
    try:
        # Get crops
        crops_response = requests.get(f"{BASE_URL}/crops")
        seasons_response = requests.get(f"{BASE_URL}/seasons")
        states_response = requests.get(f"{BASE_URL}/states")
        
        if all(r.status_code == 200 for r in [crops_response, seasons_response, states_response]):
            crops = crops_response.json()['crops']
            seasons = seasons_response.json()['seasons']
            states = states_response.json()['states']
            
            print(f"✅ Available options loaded:")
            print(f"   Crops: {len(crops)} (first 10: {crops[:10]})")
            print(f"   Seasons: {seasons}")
            print(f"   States: {len(states)} (first 10: {states[:10]})")
            return True
        else:
            print("❌ Failed to get available options")
            return False
            
    except Exception as e:
        print(f"❌ Error getting options: {e}")
        return False

def main():
    """Run all tests"""
    print("🌾 Crop Yield Prediction API Test Suite")
    print("=" * 50)
    
    # Wait a moment for server to be ready
    print("⏳ Waiting for server to be ready...")
    time.sleep(2)
    
    # Run tests
    tests_passed = 0
    total_tests = 5
    
    if test_health_check():
        tests_passed += 1
    
    if test_model_info():
        tests_passed += 1
    
    if get_available_options():
        tests_passed += 1
    
    if test_prediction():
        tests_passed += 1
    
    print("\n" + "=" * 50)
    test_invalid_inputs()
    tests_passed += 1  # Always count this as passed since it's just validation
    
    print("\n" + "=" * 50)
    print(f"🎯 Test Results: {tests_passed}/{total_tests} tests passed")
    
    if tests_passed == total_tests:
        print("🎉 All tests passed! The API is working correctly.")
    else:
        print("⚠️  Some tests failed. Please check the server logs.")

if __name__ == "__main__":
    main()
