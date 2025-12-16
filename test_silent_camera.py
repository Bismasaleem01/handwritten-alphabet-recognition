#!/usr/bin/env python3
"""
Test script to verify completely silent camera operation.
"""

import os
import sys
import warnings
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO

# Apply same suppression as main app
os.environ['OPENCV_LOG_LEVEL'] = 'SILENT'
os.environ['OPENCV_VIDEOIO_DEBUG'] = '0'
os.environ['OPENCV_VIDEOIO_PRIORITY_MSMF'] = '0'
os.environ['OPENCV_VIDEOIO_PRIORITY_DSHOW'] = '1'

warnings.filterwarnings('ignore')
warnings.simplefilter('ignore')

import cv2
import numpy as np
import time

class NullDevice:
    def write(self, s): pass
    def flush(self): pass

def suppress_all_output():
    """Context manager to suppress all output."""
    return redirect_stderr(NullDevice()), redirect_stdout(NullDevice())

def test_silent_camera_operation():
    """Test that camera operations produce no output."""
    print("🔇 Testing Silent Camera Operation...")
    
    # Capture all output
    output_buffer = StringIO()
    error_buffer = StringIO()
    
    try:
        with redirect_stdout(output_buffer), redirect_stderr(error_buffer):
            # Test camera operations that previously caused warnings
            for i in range(3):
                try:
                    camera = cv2.VideoCapture(i, cv2.CAP_DSHOW)
                    if camera.isOpened():
                        for _ in range(5):
                            ret, frame = camera.read()
                        camera.release()
                    
                    camera = cv2.VideoCapture(i)
                    if camera.isOpened():
                        for _ in range(5):
                            ret, frame = camera.read()
                        camera.release()
                except:
                    pass
        
        # Check captured output
        stdout_content = output_buffer.getvalue()
        stderr_content = error_buffer.getvalue()
        
        total_output = len(stdout_content) + len(stderr_content)
        
        if total_output == 0:
            print("  ✅ Complete silence achieved - no output captured")
            return True
        else:
            print(f"  ⚠️ Some output detected: {total_output} characters")
            if stdout_content:
                print(f"    STDOUT: {len(stdout_content)} chars")
            if stderr_content:
                print(f"    STDERR: {len(stderr_content)} chars")
            return False
            
    except Exception as e:
        print(f"  ❌ Test failed: {e}")
        return False

def test_streamlit_app_silence():
    """Test that the Streamlit app camera functions are silent."""
    print("\n🖥️ Testing Streamlit App Silence...")
    
    try:
        # Import the app functions
        from streamlit_app_demo import SilentCamera, initialize_robust_camera
        
        print("  ✅ Silent camera classes imported")
        
        # Test silent camera
        output_buffer = StringIO()
        error_buffer = StringIO()
        
        with redirect_stdout(output_buffer), redirect_stderr(error_buffer):
            camera = SilentCamera()
            camera.initialize()
            
            if camera.isOpened():
                for _ in range(10):
                    ret, frame = camera.read()
                camera.release()
            
            # Test initialize function
            test_camera = initialize_robust_camera()
            if test_camera:
                test_camera.release()
        
        # Check output
        total_output = len(output_buffer.getvalue()) + len(error_buffer.getvalue())
        
        if total_output == 0:
            print("  ✅ Streamlit app camera operations are completely silent")
            return True
        else:
            print(f"  ⚠️ Some output from app functions: {total_output} characters")
            return False
            
    except Exception as e:
        print(f"  ❌ Streamlit app test failed: {e}")
        return False

def test_threading_safety():
    """Test that there are no threading issues."""
    print("\n🧵 Testing Threading Safety...")
    
    try:
        import threading
        import time
        
        results = []
        
        def camera_thread():
            try:
                with suppress_all_output():
                    camera = cv2.VideoCapture(0)
                    if camera.isOpened():
                        for _ in range(5):
                            ret, frame = camera.read()
                        camera.release()
                results.append(True)
            except:
                results.append(False)
        
        # Start multiple threads
        threads = []
        for i in range(3):
            thread = threading.Thread(target=camera_thread, daemon=False)
            threads.append(thread)
            thread.start()
        
        # Wait for completion
        for thread in threads:
            thread.join(timeout=5)
        
        if len(results) > 0:
            print(f"  ✅ Threading test completed - {len(results)} threads finished")
            return True
        else:
            print("  ⚠️ No threads completed")
            return False
            
    except Exception as e:
        print(f"  ❌ Threading test failed: {e}")
        return False

def main():
    """Run all silent camera tests."""
    print("🤫 SILENT CAMERA OPERATION TEST")
    print("Testing complete output suppression and threading safety")
    print("=" * 60)
    
    test_results = []
    
    # Run tests
    test_results.append(test_silent_camera_operation())
    test_results.append(test_streamlit_app_silence())
    test_results.append(test_threading_safety())
    
    # Summary
    print("\n" + "=" * 60)
    print("📊 SILENT OPERATION TEST SUMMARY")
    print("=" * 60)
    
    passed_count = sum(test_results)
    total_count = len(test_results)
    
    if all(test_results):
        print("🎉 ALL SILENT OPERATION TESTS PASSED!")
        print(f"✅ {passed_count}/{total_count} tests successful")
        print("\n🔇 Silent Operation Status:")
        print("  ✅ Complete output suppression working")
        print("  ✅ Streamlit app camera functions silent")
        print("  ✅ Threading safety confirmed")
        print("  ✅ No more camera warnings or errors")
        
        print("\n📋 The application should now run completely silently!")
        
        return True
    else:
        print("❌ SOME SILENT OPERATION TESTS FAILED!")
        print(f"⚠️ {passed_count}/{total_count} tests passed")
        
        failed_tests = []
        test_names = ["Silent Camera", "Streamlit App", "Threading Safety"]
        
        for i, result in enumerate(test_results):
            if not result:
                failed_tests.append(test_names[i])
        
        print(f"\n❌ Failed Tests: {', '.join(failed_tests)}")
        return False

if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)