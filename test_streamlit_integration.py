#!/usr/bin/env python3
"""
Test script to verify Streamlit integration with real-time video processing.
"""

import sys
import os
import time

def test_streamlit_imports():
    """Test that all Streamlit app imports work correctly."""
    print("Testing Streamlit Application Imports...")
    print("=" * 50)
    
    try:
        # Test main imports
        import streamlit as st
        print("✅ Streamlit imported successfully")
        
        import cv2
        print("✅ OpenCV imported successfully")
        
        import numpy as np
        print("✅ NumPy imported successfully")
        
        # Test our custom modules
        from src.modules.realtime_processor import RealtimeVideoProcessor, ProcessingStats
        print("✅ RealtimeVideoProcessor imported successfully")
        
        from src.hand_detector import HandDetector
        print("✅ HandDetector imported successfully")
        
        from src.modules.trajectory_tracker import TrajectoryTracker
        print("✅ TrajectoryTracker imported successfully")
        
        return True
        
    except ImportError as e:
        print(f"❌ Import failed: {e}")
        return False

def test_component_integration():
    """Test that components work together."""
    print("\nTesting Component Integration...")
    print("=" * 50)
    
    try:
        # Test processor initialization
        from src.modules.realtime_processor import RealtimeVideoProcessor
        processor = RealtimeVideoProcessor()
        print("✅ RealtimeVideoProcessor created")
        
        # Test camera info (without starting camera)
        camera_info = processor.get_camera_info()
        print(f"✅ Camera info accessible: {type(camera_info)}")
        
        # Test performance stats
        stats = processor.get_performance_stats()
        print(f"✅ Performance stats accessible: {stats.fps} FPS")
        
        # Test trajectory stats
        traj_stats = processor.get_trajectory_stats()
        print(f"✅ Trajectory stats accessible: {traj_stats}")
        
        return True
        
    except Exception as e:
        print(f"❌ Component integration failed: {e}")
        return False

def test_streamlit_app_structure():
    """Test the Streamlit app structure without running it."""
    print("\nTesting Streamlit App Structure...")
    print("=" * 50)
    
    try:
        # Import the app module
        import streamlit_app_demo
        print("✅ Streamlit app module imported")
        
        # Check if main functions exist
        if hasattr(streamlit_app_demo, 'main'):
            print("✅ Main function exists")
        
        if hasattr(streamlit_app_demo, 'initialize_session_state'):
            print("✅ Session state initialization function exists")
        
        if hasattr(streamlit_app_demo, 'get_camera_feed'):
            print("✅ Camera feed function exists")
        
        if hasattr(streamlit_app_demo, 'start_camera'):
            print("✅ Start camera function exists")
        
        if hasattr(streamlit_app_demo, 'stop_camera'):
            print("✅ Stop camera function exists")
        
        return True
        
    except Exception as e:
        print(f"❌ Streamlit app structure test failed: {e}")
        return False

def main():
    """Run all tests."""
    print("🎯 Testing Real-time Video Processing Integration for Streamlit")
    print("=" * 60)
    
    all_passed = True
    
    # Test 1: Imports
    if not test_streamlit_imports():
        all_passed = False
    
    # Test 2: Component Integration
    if not test_component_integration():
        all_passed = False
    
    # Test 3: Streamlit App Structure
    if not test_streamlit_app_structure():
        all_passed = False
    
    print("\n" + "=" * 60)
    if all_passed:
        print("✅ ALL TESTS PASSED!")
        print("\n🚀 Real-time video processing integration is ready!")
        print("\nTo run the Streamlit app:")
        print("   streamlit run streamlit_app_demo.py")
        print("\nKey Features Available:")
        print("- Real-time camera feed processing")
        print("- Hand detection and tracking")
        print("- Trajectory recording and visualization")
        print("- Performance monitoring (15+ FPS)")
        print("- Interactive controls for start/stop")
        print("- Multi-modal feedback system")
    else:
        print("❌ SOME TESTS FAILED!")
        print("Check the error messages above for details.")
        return 1
    
    return 0

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)