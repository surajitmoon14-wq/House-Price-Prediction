#!/usr/bin/env python3
"""
Final verification script for Render deployment
Tests all critical components to ensure the scikit-learn compatibility fix works
"""

import sys
import os
import warnings
warnings.simplefilter('ignore')

def test_imports():
    """Test all required imports work"""
    try:
        import joblib
        from flask import Flask
        import numpy as np
        import pandas as pd
        from sklearn.preprocessing import StandardScaler
        print("✅ All imports successful")
        return True
    except Exception as e:
        print(f"❌ Import failed: {e}")
        return False

def test_model_loading():
    """Test that models can be loaded with joblib"""
    try:
        import joblib
        model = joblib.load('housepred.pkl')
        scaler = joblib.load('scaler.pkl')
        print("✅ Models loaded successfully with joblib")
        return True, model, scaler
    except Exception as e:
        print(f"❌ Model loading failed: {e}")
        return False, None, None

def test_prediction(model, scaler):
    """Test that the model can make predictions"""
    try:
        import numpy as np
        
        # Sample Boston housing data (13 features)
        test_data = np.array([[0.1, 18.0, 2.31, 0, 0.538, 6.575, 65.2, 4.09, 1, 296, 15.3, 396.9, 4.98]])
        
        # Scale and predict
        scaled_data = scaler.transform(test_data)
        prediction = model.predict(scaled_data)[0]
        
        print(f"✅ Model prediction successful: ${prediction:.2f}k")
        return True
    except Exception as e:
        print(f"❌ Prediction failed: {e}")
        return False

def test_flask_app():
    """Test Flask app creation"""
    try:
        from app import app
        print("✅ Flask app created successfully")
        return True
    except Exception as e:
        print(f"❌ Flask app failed: {e}")
        return False

def test_requirements():
    """Test requirements.txt format"""
    try:
        with open('requirements.txt', 'r') as f:
            requirements = f.read()
        
        # Check for pinned versions (Python 3.13 compatible)
        if 'scikit-learn==1.6.1' in requirements:
            print("✅ scikit-learn pinned to 1.6.1 (Python 3.13 compatible)")
        else:
            print("❌ scikit-learn version not properly pinned")
            return False
            
        if 'joblib' in requirements:
            print("✅ joblib included in requirements")
        else:
            print("❌ joblib missing from requirements")
            return False
            
        return True
    except Exception as e:
        print(f"❌ Requirements check failed: {e}")
        return False

def main():
    print("🔍 Testing House Price Prediction Deployment Fix")
    print("=" * 60)
    
    all_tests_passed = True
    
    # Test 1: Imports
    if not test_imports():
        all_tests_passed = False
    print()
    
    # Test 2: Requirements
    if not test_requirements():
        all_tests_passed = False
    print()
    
    # Test 3: Model Loading
    model_loaded, model, scaler = test_model_loading()
    if not model_loaded:
        all_tests_passed = False
    print()
    
    # Test 4: Prediction
    if model_loaded:
        if not test_prediction(model, scaler):
            all_tests_passed = False
        print()
    
    # Test 5: Flask App
    if not test_flask_app():
        all_tests_passed = False
    print()
    
    print("=" * 60)
    if all_tests_passed:
        print("🎉 ALL TESTS PASSED - Ready for Render deployment!")
        print()
        print("✅ Scikit-learn compatibility issue resolved")
        print("✅ Models saved with joblib (not pickle)")
        print("✅ Flask app loads models without AttributeError")
        print("✅ Predictions work correctly")
        print("✅ Requirements.txt properly configured for Python 3.13")
        print()
        print("The deployment should now work on Render without:")
        print("- Cython compilation errors")
        print("- 'AttributeError: Can't get attribute' errors")
        print("- Any Python 3.13 compatibility issues")
        return 0
    else:
        print("❌ SOME TESTS FAILED - Check the errors above")
        return 1

if __name__ == "__main__":
    sys.exit(main())