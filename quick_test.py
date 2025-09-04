import requests
import json
import time

# Give the server a moment to start
time.sleep(3)

print("=== Crop Yield Prediction API Test ===\n")

base_url = "http://localhost:8000"

try:
    # Test 1: Health check
    print("1. Testing health endpoint...")
    response = requests.get(f"{base_url}/health")
    print(f"   Status: {response.status_code}")
    print(f"   Response: {response.json()}\n")
    
    # Test 2: Get crops
    print("2. Testing crops endpoint...")
    response = requests.get(f"{base_url}/crops")
    crops = response.json()
    print(f"   Status: {response.status_code}")
    print(f"   Found {len(crops)} crops: {crops[:5]}...\n")
    
    # Test 3: Coconut prediction (was failing before)
    print("3. Testing Coconut prediction...")
    test_data = {
        "crop": "Coconut",
        "season": "Whole Year",
        "state": "Kerala",
        "annual_rainfall": 3000.0,
        "pesticide": 2000.0
    }
    
    response = requests.post(f"{base_url}/predict", json=test_data)
    print(f"   Status: {response.status_code}")
    if response.status_code == 200:
        result = response.json()
        print(f"   Prediction: {result['prediction']:.2f} tons/hectare")
        print(f"   Success! ✅")
    else:
        print(f"   Error: {response.text}")
    
except Exception as e:
    print(f"❌ Error: {e}")
    
print("\n=== Test Complete ===")
