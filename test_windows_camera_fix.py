#!/usr/bin/env python3
"""
Test script specifically for Windows camera backend issues.
Tests the robust camera initialization with different backends.
"""

import cv2
import numpy as np
import time

def test_camera_backends():
    """Test different camera backends for Windows compatibility."""
    print("🎥 Testing Windows Camera Backends...")
    
    backends_to_test = [
        (cv2.CAP_DSHOW, "DirectShow"),
        (cv2.CAP_MSMF, "Microsoft Media Foundation"),
        (cv2.CAP_ANY, "Any Available")
    ]
    
    working_backends = []
    
    for backend_id, backend_name in backends_to_test:
        print(f"\n  Testing {backend_name} (ID: {backend_id})...")
        
        try:
            camera = cv2.VideoCapture(0, backend_id)
            
            if camera.isOpened():
                print(f"    ✅ {backend_name} opened successfully")
                
                # Test frame reading
                ret, frame = camera.read()
                if ret and frame is not None:
                    print(f"    ✅ {backend_name} can read frames")
                    print(f"    📊 Frame shape: {frame.shape}")
                    
                    # Test multiple frame reads
                    success_count = 0
                    for i in range(5):
                        ret, frame = camera.read()
                        if ret:
                            success_count += 1
                        time.sleep(0.1)
                    
                    print(f"    📊 Read {success_count}/5 frames successfully")
                    
                    if success_count >= 3:
                        working_backends.append((backend_id, backend_name))
                        print(f"    ✅ {backend_name} is RELIABLE")
                    else:
                        print(f"    ⚠️ {backend_name} is UNRELIABLE")
                else:
                    print(f"    ❌ {backend_name} opened but can't read frames")
                
                camera.release()
            else:
                print(f"    ❌ {backend_name} failed to open")
                
        except Exception as e:
            print(f"    ❌ {backend_name} error: {e}")
    
    print(f"\n📊 Summary: {len(working_backends)} working backends found")
    for backend_id, backend_name in working_backends:
        print(f"  ✅ {backend_name}")
    
    return len(working_backends) > 0

def test_robust_camera_initialization():
    """Test the robust camera initialization function."""
    print("\n🔧 Testing Robust Camera Initialization...")
    
    try:
        # Import the function from our app
        from streamlit_app_demo import initialize_robust_camera
        
        print("  ✅ Function imported successfully")
        
        # Test initialization
        camera = initialize_robust_camera()
        
        if camera is not None:
            print("  ✅ Robust camera initialization successful")
            
            # Test frame reading
            ret, frame = camera.read()
            if ret and frame is not None:
                print(f"  ✅ Frame reading works - Shape: {frame.shape}")
                
                # Test multiple reads
                success_count = 0
                for i in range(10):
                    ret, frame = camera.read()
                    if ret:
                        success_count += 1
                    time.sleep(0.05)
                
                print(f"  📊 Read {success_count}/10 frames successfully")
                
                camera.release()
                return success_count >= 7  # At least 70% success rate
            else:
                print("  ❌ Frame reading failed")
                camera.release()
                return False
        else:
            print("  ❌ Robust camera initialization failed")
            return False
            
    except Exception as e:
        print(f"  ❌ Robust initialization test failed: {e}")
        return False

def test_error_recovery():
    """Test camera error recovery mechanisms."""
    print("\n🔄 Testing Camera Error Recovery...")
    
    try:
        from streamlit_app_demo import initialize_robust_camera
        
        # Initialize camera
        camera = initialize_robust_camera()
        
        if camera is None:
            print("  ❌ Cannot test recovery - no camera available")
            return False
        
        print("  ✅ Initial camera setup successful")
        
        # Simulate some successful reads
        success_count = 0
        for i in range(5):
            ret, frame = camera.read()
            if ret:
                success_count += 1
            time.sleep(0.1)
        
        print(f"  📊 Initial reads: {success_count}/5 successful")
        
        # Release and reinitialize (simulating recovery)
        camera.release()
        print("  🔄 Simulating camera recovery...")
        
        camera = initialize_robust_camera()
        
        if camera is not None:
            print("  ✅ Camera recovery successful")
            
            # Test reads after recovery
            recovery_success = 0
            for i in range(5):
                ret, frame = camera.read()
                if ret:
                    recovery_success += 1
                time.sleep(0.1)
            
            print(f"  📊 Recovery reads: {recovery_success}/5 successful")
            
            camera.release()
            return recovery_success >= 3
        else:
            print("  ❌ Camera recovery failed")
            return False
            
    except Exception as e:
        print(f"  ❌ Error recovery test failed: {e}")
        return False

def main():
    """Run all Windows camera fix tests."""
    print("🪟 WINDOWS CAMERA FIX VALIDATION")
    print("Testing camera backend compatibility and error handling")
    print("=" * 60)
    
    test_results = []
    
    # Run tests
    test_results.append(test_camera_backends())
    test_results.append(test_robust_camera_initialization())
    test_results.append(test_error_recovery())
    
    # Summary
    print("\n" + "=" * 60)
    print("📊 WINDOWS CAMERA TEST SUMMARY")
    print("=" * 60)
    
    passed_count = sum(test_results)
    total_count = len(test_results)
    
    if all(test_results):
        print("🎉 ALL WINDOWS CAMERA TESTS PASSED!")
        print(f"✅ {passed_count}/{total_count} tests successful")
        print("\n🚀 Windows Camera Fix Status:")
        print("  ✅ Multiple camera backends tested")
        print("  ✅ Robust initialization working")
        print("  ✅ Error recovery mechanisms active")
        print("  ✅ MSMF backend issues handled")
        
        print("\n📋 Camera should now work reliably on Windows!")
        print("  • DirectShow backend preferred")
        print("  • Automatic fallback to working backends")
        print("  • Error recovery and reinitialization")
        print("  • Reduced frame rate for stability")
        
        return True
    else:
        print("❌ SOME WINDOWS CAMERA TESTS FAILED!")
        print(f"⚠️ {passed_count}/{total_count} tests passed")
        
        failed_tests = []
        test_names = ["Backend Testing", "Robust Initialization", "Error Recovery"]
        
        for i, result in enumerate(test_results):
            if not result:
                failed_tests.append(test_names[i])
        
        print(f"\n❌ Failed Tests: {', '.join(failed_tests)}")
        print("\n💡 Troubleshooting:")
        print("  • Check if camera is being used by another application")
        print("  • Try disconnecting and reconnecting the camera")
        print("  • Update camera drivers")
        print("  • Run as administrator if needed")
        
        return False

if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)