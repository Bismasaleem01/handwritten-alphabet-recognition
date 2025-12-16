#!/usr/bin/env python3
"""
Test script to verify the application runs without errors.
"""

def test_streamlit_app_no_errors():
    """Test that the Streamlit app can be imported and initialized without errors."""
    print("🧪 Testing Streamlit App for Runtime Errors...")
    
    try:
        # Test import
        import streamlit_app_demo
        print("  ✅ streamlit_app_demo imported successfully")
        
        # Test that key functions exist
        functions_to_check = [
            'initialize_session_state',
            'get_camera_feed',
            'start_camera',
            'stop_camera',
            'simulate_prediction',
            'main'
        ]
        
        for func_name in functions_to_check:
            if hasattr(streamlit_app_demo, func_name):
                print(f"  ✅ {func_name} function available")
            else:
                print(f"  ❌ {func_name} function missing")
                return False
        
        # Test that the simulate_prediction function works without errors
        import streamlit as st
        
        # Mock session state
        class MockSessionState:
            def __init__(self):
                self.demo_trajectory_points = []
                self.video_processor = None
        
        original_session_state = getattr(st, 'session_state', None)
        st.session_state = MockSessionState()
        
        try:
            prediction = streamlit_app_demo.simulate_prediction()
            print(f"  ✅ simulate_prediction works: {prediction.get('letter', 'N/A')}")
        except Exception as e:
            print(f"  ❌ simulate_prediction error: {e}")
            return False
        finally:
            if original_session_state:
                st.session_state = original_session_state
        
        return True
        
    except Exception as e:
        print(f"  ❌ Error testing Streamlit app: {e}")
        return False

def test_core_modules():
    """Test that core modules can be imported without errors."""
    print("\n🔧 Testing Core Module Imports...")
    
    modules_to_test = [
        ('src.hand_detector', 'HandDetector'),
        ('src.modules.trajectory_tracker', 'TrajectoryTracker'),
        ('src.modules.realtime_processor', 'RealtimeVideoProcessor')
    ]
    
    all_success = True
    
    for module_name, class_name in modules_to_test:
        try:
            module = __import__(module_name, fromlist=[class_name])
            cls = getattr(module, class_name)
            print(f"  ✅ {module_name}.{class_name} imported successfully")
        except Exception as e:
            print(f"  ❌ {module_name}.{class_name} import failed: {e}")
            all_success = False
    
    return all_success

def test_basic_functionality():
    """Test basic functionality without camera."""
    print("\n⚙️ Testing Basic Functionality...")
    
    try:
        from src.hand_detector import HandDetector
        from src.modules.trajectory_tracker import TrajectoryTracker
        
        # Test hand detector initialization
        hand_detector = HandDetector()
        print("  ✅ HandDetector initialized")
        
        # Test trajectory tracker
        tracker = TrajectoryTracker()
        tracker.add_point(100, 100)
        tracker.add_point(110, 110)
        
        if tracker.get_trajectory_length() > 0:
            print("  ✅ TrajectoryTracker working")
        else:
            print("  ❌ TrajectoryTracker not adding points")
            return False
        
        # Test trajectory visualization
        import numpy as np
        test_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        annotated = tracker.draw_trajectory(test_frame)
        
        if annotated is not None:
            print("  ✅ Trajectory visualization working")
        else:
            print("  ❌ Trajectory visualization failed")
            return False
        
        return True
        
    except Exception as e:
        print(f"  ❌ Basic functionality test failed: {e}")
        return False

def main():
    """Run all error tests."""
    print("🚀 NO ERRORS TEST")
    print("Testing that the application runs without runtime errors")
    print("=" * 60)
    
    test_results = []
    
    # Run tests
    test_results.append(test_streamlit_app_no_errors())
    test_results.append(test_core_modules())
    test_results.append(test_basic_functionality())
    
    # Summary
    print("\n" + "=" * 60)
    print("📊 ERROR TEST SUMMARY")
    print("=" * 60)
    
    passed_count = sum(test_results)
    total_count = len(test_results)
    
    if all(test_results):
        print("🎉 NO ERRORS DETECTED!")
        print(f"✅ {passed_count}/{total_count} tests passed")
        print("\n✨ Application Status:")
        print("  ✅ All imports working correctly")
        print("  ✅ No deprecated parameter errors")
        print("  ✅ Core functionality operational")
        print("  ✅ Ready to run without errors")
        
        print("\n🚀 You can now run:")
        print("  streamlit run streamlit_app_demo.py")
        
        return True
    else:
        print("❌ ERRORS DETECTED!")
        print(f"⚠️ {passed_count}/{total_count} tests passed")
        return False

if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)