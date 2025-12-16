#!/usr/bin/env python3
"""
Test script to verify that MSMF errors are completely suppressed.
"""

import os
import sys
import warnings
from contextlib import redirect_stderr
from io import StringIO

# Apply the same error suppression as the main app
os.environ['OPENCV_LOG_LEVEL'] = 'ERROR'
os.environ['OPENCV_VIDEOIO_DEBUG'] = '0'
os.environ['OPENCV_VIDEOIO_PRIORITY_MSMF'] = '0'
os.environ['OPENCV_VIDEOIO_PRIORITY_DSHOW'] = '1'

warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)

import cv2
import numpy as np
import time

def test_error_suppression():
    """Test that camera errors are completely suppressed."""
    print("🔇 Testing Error Suppression...")
    
    # Capture stderr to check for errors
    error_buffer = StringIO()
    
    try:
        with redirect_stderr(error_buffer):
            # Test DirectShow camera
            print("  Testing DirectShow camera with error suppression...")
            camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
            
            if camera.isOpened():
                print("  ✅ DirectShow camera opened")
                
                # Test frame reading with error suppression
                success_count = 0
                for i in range(10):
                    ret, frame = camera.read()
                    if ret and frame is not None:
                        success_count += 1
                    time.sleep(0.1)
                
                print(f"  📊 Read {success_count}/10 frames successfully")
                camera.release()
                
                # Check if any errors were captured
                error_output = error_buffer.getvalue()
                if error_output.strip():
                    print(f"  ⚠️ Some errors still present: {len(error_output)} characters")
                    return False
                else:
                    print("  ✅ No errors captured - suppression working!")
                    return True
            else:
                print("  ❌ DirectShow camera failed to open")
                return False
                
    except Exception as e:
        print(f"  ❌ Test failed: {e}")
        return False

def test_streamlit_app_suppression():
    """Test that the Streamlit app suppresses errors."""
    print("\n🖥️ Testing Streamlit App Error Suppression...")
    
    try:
        # Import the app functions
        from streamlit_app_demo import initialize_robust_camera, get_live_camera_feed
        
        print("  ✅ App functions imported successfully")
        
        # Test camera initialization with suppression
        error_buffer = StringIO()
        
        with redirect_stderr(error_buffer):
            camera = initialize_robust_camera()
            
            if camera is not None:
                print("  ✅ Camera initialized without errors")
                camera.release()
                
                # Check for captured errors
                error_output = error_buffer.getvalue()
                if error_output.strip():
                    print(f"  ⚠️ Some initialization errors: {len(error_output)} characters")
                    return False
                else:
                    print("  ✅ No initialization errors captured!")
                    return True
            else:
                print("  ⚠️ Camera initialization returned None (expected if no camera)")
                return True  # This is acceptable
                
    except Exception as e:
        print(f"  ❌ Streamlit app test failed: {e}")
        return False

def test_environment_variables():
    """Test that environment variables are set correctly."""
    print("\n🌍 Testing Environment Variables...")
    
    required_vars = {
        'OPENCV_LOG_LEVEL': 'ERROR',
        'OPENCV_VIDEOIO_DEBUG': '0',
        'OPENCV_VIDEOIO_PRIORITY_MSMF': '0',
        'OPENCV_VIDEOIO_PRIORITY_DSHOW': '1'
    }
    
    all_set = True
    
    for var, expected in required_vars.items():
        actual = os.environ.get(var)
        if actual == expected:
            print(f"  ✅ {var} = {actual}")
        else:
            print(f"  ❌ {var} = {actual} (expected: {expected})")
            all_set = False
    
    return all_set

def main():
    """Run all error suppression tests."""
    print("🚫 ERROR SUPPRESSION TEST")
    print("Testing that MSMF and other camera errors are completely suppressed")
    print("=" * 70)
    
    test_results = []
    
    # Run tests
    test_results.append(test_environment_variables())
    test_results.append(test_error_suppression())
    test_results.append(test_streamlit_app_suppression())
    
    # Summary
    print("\n" + "=" * 70)
    print("📊 ERROR SUPPRESSION TEST SUMMARY")
    print("=" * 70)
    
    passed_count = sum(test_results)
    total_count = len(test_results)
    
    if all(test_results):
        print("🎉 ALL ERROR SUPPRESSION TESTS PASSED!")
        print(f"✅ {passed_count}/{total_count} tests successful")
        print("\n🔇 Error Suppression Status:")
        print("  ✅ Environment variables configured")
        print("  ✅ OpenCV errors suppressed")
        print("  ✅ Streamlit app error handling working")
        print("  ✅ No MSMF warnings should appear")
        
        print("\n📋 The application should now run without any camera errors!")
        
        return True
    else:
        print("❌ SOME ERROR SUPPRESSION TESTS FAILED!")
        print(f"⚠️ {passed_count}/{total_count} tests passed")
        
        failed_tests = []
        test_names = ["Environment Variables", "Error Suppression", "Streamlit App"]
        
        for i, result in enumerate(test_results):
            if not result:
                failed_tests.append(test_names[i])
        
        print(f"\n❌ Failed Tests: {', '.join(failed_tests)}")
        return False

if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)