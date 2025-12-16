#!/usr/bin/env python3
"""
Test script to verify camera functionality is working properly.
"""

import cv2
import numpy as np
import time

def test_camera_basic():
    """Test basic camera functionality."""
    print("🎥 Testing Basic Camera Functionality...")
    
    try:
        # Test camera initialization
        camera = cv2.VideoCapture(0)
        
        if not camera.isOpened():
            print("  ❌ Camera could not be opened")
            return False
        
        print("  ✅ Camera opened successfully")
        
        # Set camera properties
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        camera.set(cv2.CAP_PROP_FPS, 30)
        camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        
        print("  ✅ Camera properties set")
        
        # Test frame reading
        frames_read = 0
        start_time = time.time()
        
        for i in range(10):
            ret, frame = camera.read()
            if ret:
                frames_read += 1
            time.sleep(0.1)
        
        elapsed_time = time.time() - start_time
        fps = frames_read / elapsed_time
        
        print(f"  ✅ Read {frames_read}/10 frames successfully")
        print(f"  📊 Effective FPS: {fps:.1f}")
        
        # Test frame processing
        ret, frame = camera.read()
        if ret:
            # Flip frame
            flipped = cv2.flip(frame, 1)
            
            # Add text overlay
            cv2.putText(flipped, "TEST", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            print(f"  ✅ Frame processing working - Frame size: {flipped.shape}")
        else:
            print("  ❌ Frame processing failed")
            camera.release()
            return False
        
        camera.release()
        print("  ✅ Camera released properly")
        
        return True
        
    except Exception as e:
        print(f"  ❌ Camera test failed: {e}")
        return False

def test_motion_detection():
    """Test simple motion detection for trajectory tracking."""
    print("\n🎯 Testing Motion Detection...")
    
    try:
        camera = cv2.VideoCapture(0)
        
        if not camera.isOpened():
            print("  ❌ Camera not available for motion test")
            return False
        
        # Read first frame
        ret, frame1 = camera.read()
        if not ret:
            print("  ❌ Could not read first frame")
            camera.release()
            return False
        
        gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        
        # Read second frame after a delay
        time.sleep(0.5)
        ret, frame2 = camera.read()
        if not ret:
            print("  ❌ Could not read second frame")
            camera.release()
            return False
        
        gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
        
        # Calculate difference
        diff = cv2.absdiff(gray1, gray2)
        _, thresh = cv2.threshold(diff, 30, 255, cv2.THRESH_BINARY)
        
        # Find contours
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        print(f"  ✅ Motion detection working - Found {len(contours)} contours")
        
        if contours:
            largest = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(largest)
            print(f"  📊 Largest motion area: {area} pixels")
        
        camera.release()
        return True
        
    except Exception as e:
        print(f"  ❌ Motion detection test failed: {e}")
        return False

def test_streamlit_integration():
    """Test that the Streamlit app functions work."""
    print("\n🖥️ Testing Streamlit Integration...")
    
    try:
        # Import the functions
        from streamlit_app_demo import get_live_camera_feed, add_status_overlay
        
        print("  ✅ Streamlit functions imported successfully")
        
        # Test with a dummy frame
        test_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Test status overlay
        overlay_frame = add_status_overlay(test_frame)
        
        if overlay_frame is not None and overlay_frame.shape == test_frame.shape:
            print("  ✅ Status overlay function working")
        else:
            print("  ❌ Status overlay function failed")
            return False
        
        return True
        
    except Exception as e:
        print(f"  ❌ Streamlit integration test failed: {e}")
        return False

def main():
    """Run all camera tests."""
    print("🔧 CAMERA FIX VALIDATION")
    print("Testing camera functionality and fixes")
    print("=" * 50)
    
    test_results = []
    
    # Run tests
    test_results.append(test_camera_basic())
    test_results.append(test_motion_detection())
    test_results.append(test_streamlit_integration())
    
    # Summary
    print("\n" + "=" * 50)
    print("📊 CAMERA TEST SUMMARY")
    print("=" * 50)
    
    passed_count = sum(test_results)
    total_count = len(test_results)
    
    if all(test_results):
        print("🎉 ALL CAMERA TESTS PASSED!")
        print(f"✅ {passed_count}/{total_count} tests successful")
        print("\n🚀 Camera Fix Status:")
        print("  ✅ Basic camera functionality working")
        print("  ✅ Motion detection for trajectory tracking")
        print("  ✅ Streamlit integration functions ready")
        print("  ✅ Camera should now update properly")
        
        print("\n📋 Usage Instructions:")
        print("  1. Run: streamlit run streamlit_app_demo.py")
        print("  2. Click 'Start Camera' to activate camera")
        print("  3. Use 'Refresh Feed' button to update the display")
        print("  4. Enable 'Auto Refresh' for continuous updates")
        print("  5. Click 'Start Writing' to begin trajectory recording")
        
        return True
    else:
        print("❌ SOME CAMERA TESTS FAILED!")
        print(f"⚠️ {passed_count}/{total_count} tests passed")
        
        failed_tests = []
        test_names = ["Basic Camera", "Motion Detection", "Streamlit Integration"]
        
        for i, result in enumerate(test_results):
            if not result:
                failed_tests.append(test_names[i])
        
        print(f"\n❌ Failed Tests: {', '.join(failed_tests)}")
        return False

if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)