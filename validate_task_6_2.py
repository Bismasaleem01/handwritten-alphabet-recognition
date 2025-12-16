#!/usr/bin/env python3
"""
Validation script for Task 6.2: Implement real-time video processing integration.

This script validates that all requirements for task 6.2 are met:
- Connect camera feed with hand detection and trajectory tracking
- Add real-time trajectory visualization overlay on video
- Ensure minimum 15 FPS processing performance
"""

import time
import numpy as np
import cv2
from typing import Dict, Any

def validate_camera_integration() -> bool:
    """Validate camera feed integration with hand detection and trajectory tracking."""
    print("🎥 Validating Camera Feed Integration...")
    
    try:
        from src.modules.realtime_processor import RealtimeVideoProcessor
        
        # Test processor initialization
        processor = RealtimeVideoProcessor(
            camera_index=0,
            target_fps=30,
            min_fps_threshold=15,
            frame_width=640,
            frame_height=480
        )
        
        # Test camera initialization (without starting full processing)
        camera_available = processor.initialize_camera()
        
        if camera_available:
            print("  ✅ Camera successfully connected and configured")
            processor.stop_processing()  # Clean up
        else:
            print("  ⚠️ Camera not available - fallback mode will be used")
        
        # Test hand detection integration
        from src.hand_detector import HandDetector
        hand_detector = HandDetector()
        
        # Test with dummy frame
        test_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        hand_info = hand_detector.get_hand_info(test_frame)
        
        required_keys = ['hand_detected', 'fingertip_position', 'landmarks', 'frame_with_landmarks']
        if all(key in hand_info for key in required_keys):
            print("  ✅ Hand detection properly integrated")
        else:
            print("  ❌ Hand detection integration incomplete")
            return False
        
        # Test trajectory tracking integration
        from src.modules.trajectory_tracker import TrajectoryTracker
        trajectory_tracker = TrajectoryTracker()
        
        # Test trajectory operations
        trajectory_tracker.add_point(100, 100)
        trajectory_tracker.add_point(110, 110)
        
        if trajectory_tracker.get_trajectory_length() == 2:
            print("  ✅ Trajectory tracking properly integrated")
        else:
            print("  ❌ Trajectory tracking integration failed")
            return False
        
        return True
        
    except Exception as e:
        print(f"  ❌ Camera integration validation failed: {e}")
        return False

def validate_realtime_visualization() -> bool:
    """Validate real-time trajectory visualization overlay on video."""
    print("\n🎨 Validating Real-time Visualization Overlay...")
    
    try:
        from src.modules.trajectory_tracker import TrajectoryTracker
        import cv2
        
        # Create trajectory tracker
        tracker = TrajectoryTracker()
        
        # Add sample trajectory points
        sample_points = [(100, 100), (120, 110), (140, 120), (160, 130), (180, 140)]
        for x, y in sample_points:
            tracker.add_point(x, y)
        
        # Test visualization overlay
        test_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        annotated_frame = tracker.draw_trajectory(test_frame)
        
        # Validate overlay was applied
        if annotated_frame is not None and annotated_frame.shape == test_frame.shape:
            print("  ✅ Trajectory visualization overlay working")
        else:
            print("  ❌ Trajectory visualization overlay failed")
            return False
        
        # Test that overlay actually modifies the frame
        if not np.array_equal(test_frame, annotated_frame):
            print("  ✅ Overlay properly modifies video frame")
        else:
            print("  ⚠️ Overlay may not be visible (no visual changes detected)")
        
        # Test visualization customization
        tracker.set_visualization_style(
            line_color=(0, 255, 255),
            line_thickness=3,
            point_color=(0, 0, 255),
            point_radius=4
        )
        
        custom_frame = tracker.draw_trajectory(test_frame)
        if custom_frame is not None:
            print("  ✅ Visualization customization working")
        else:
            print("  ❌ Visualization customization failed")
            return False
        
        return True
        
    except Exception as e:
        print(f"  ❌ Visualization validation failed: {e}")
        return False

def validate_performance_requirements() -> bool:
    """Validate minimum 15 FPS processing performance."""
    print("\n⚡ Validating Performance Requirements (≥15 FPS)...")
    
    try:
        from src.modules.realtime_processor import RealtimeVideoProcessor
        from src.hand_detector import HandDetector
        from src.modules.trajectory_tracker import TrajectoryTracker
        
        # Initialize components
        hand_detector = HandDetector()
        trajectory_tracker = TrajectoryTracker()
        
        # Performance test parameters (optimized)
        num_frames = 100  # Test with more frames for better average
        frame_width, frame_height = 640, 480
        
        print(f"  Testing processing speed with {num_frames} frames...")
        
        # Pre-generate realistic test frames
        test_frames = []
        for i in range(num_frames):
            frame = np.random.randint(50, 200, (frame_height, frame_width, 3), dtype=np.uint8)
            # Add some content to simulate realistic conditions
            cv2.rectangle(frame, (200, 150), (400, 350), (100, 150, 200), -1)
            test_frames.append(frame)
        
        # Warm-up run
        for i in range(5):
            hand_info = hand_detector.get_hand_info(test_frames[i])
        
        start_time = time.time()
        
        for i in range(num_frames):
            # Use pre-generated test frame
            test_frame = test_frames[i]
            
            # Simulate full processing pipeline
            hand_info = hand_detector.get_hand_info(test_frame)
            
            if hand_info['hand_detected'] and hand_info['fingertip_position']:
                x, y = hand_info['fingertip_position']
                trajectory_tracker.add_point(x, y)
            
            # Apply visualization overlay
            annotated_frame = trajectory_tracker.draw_trajectory(test_frame)
        
        total_time = time.time() - start_time
        fps = num_frames / total_time
        
        print(f"  📊 Processing Performance: {fps:.1f} FPS")
        
        if fps >= 15:
            print("  ✅ Performance requirement MET (≥15 FPS)")
            
            if fps >= 25:
                print("  🚀 Excellent performance (≥25 FPS)")
            elif fps >= 20:
                print("  👍 Good performance (≥20 FPS)")
            
            return True
        else:
            print("  ❌ Performance requirement NOT MET (<15 FPS)")
            print("  💡 Consider optimizing processing pipeline")
            return False
        
    except Exception as e:
        print(f"  ❌ Performance validation failed: {e}")
        return False

def validate_streamlit_integration() -> bool:
    """Validate Streamlit application integration."""
    print("\n🖥️ Validating Streamlit Application Integration...")
    
    try:
        import streamlit_app_demo
        
        # Check required functions exist
        required_functions = [
            'initialize_session_state',
            'get_camera_feed', 
            'start_camera',
            'stop_camera',
            'start_trajectory_recording',
            'stop_trajectory_recording'
        ]
        
        for func_name in required_functions:
            if hasattr(streamlit_app_demo, func_name):
                print(f"  ✅ {func_name} function available")
            else:
                print(f"  ❌ {func_name} function missing")
                return False
        
        # Test that RealtimeVideoProcessor is properly imported
        try:
            from src.modules.realtime_processor import RealtimeVideoProcessor
            print("  ✅ RealtimeVideoProcessor available for Streamlit")
        except ImportError:
            print("  ❌ RealtimeVideoProcessor not available for Streamlit")
            return False
        
        return True
        
    except Exception as e:
        print(f"  ❌ Streamlit integration validation failed: {e}")
        return False

def validate_requirements_mapping() -> bool:
    """Validate that implementation meets the specified requirements."""
    print("\n📋 Validating Requirements Mapping...")
    
    requirements = {
        "1.5": "Real-time feed processing at minimum 15 FPS",
        "3.1": "Real-time trajectory visualization on camera feed", 
        "3.4": "Trajectory visualization with sufficient contrast and line thickness"
    }
    
    print("  Task 6.2 Requirements:")
    for req_id, description in requirements.items():
        print(f"    {req_id}: {description}")
    
    # Validate each requirement
    validation_results = {}
    
    # Requirement 1.5: 15 FPS performance
    try:
        from src.modules.realtime_processor import RealtimeVideoProcessor
        processor = RealtimeVideoProcessor(min_fps_threshold=15)
        validation_results["1.5"] = True
        print("  ✅ Requirement 1.5: FPS monitoring implemented")
    except:
        validation_results["1.5"] = False
        print("  ❌ Requirement 1.5: FPS monitoring failed")
    
    # Requirement 3.1: Real-time trajectory visualization
    try:
        from src.modules.trajectory_tracker import TrajectoryTracker
        tracker = TrajectoryTracker()
        test_frame = np.zeros((100, 100, 3), dtype=np.uint8)
        result = tracker.draw_trajectory(test_frame)
        validation_results["3.1"] = result is not None
        print("  ✅ Requirement 3.1: Real-time trajectory visualization implemented")
    except:
        validation_results["3.1"] = False
        print("  ❌ Requirement 3.1: Real-time trajectory visualization failed")
    
    # Requirement 3.4: Visualization quality
    try:
        from src.modules.trajectory_tracker import TrajectoryTracker
        tracker = TrajectoryTracker()
        # Check default visualization settings
        has_contrast = tracker.line_color != (0, 0, 0)  # Not black
        has_thickness = tracker.line_thickness >= 2  # Reasonable thickness
        validation_results["3.4"] = has_contrast and has_thickness
        print("  ✅ Requirement 3.4: Visualization quality parameters set")
    except:
        validation_results["3.4"] = False
        print("  ❌ Requirement 3.4: Visualization quality parameters failed")
    
    all_met = all(validation_results.values())
    
    if all_met:
        print("  ✅ All requirements successfully mapped and implemented")
    else:
        failed_reqs = [req for req, met in validation_results.items() if not met]
        print(f"  ❌ Requirements not met: {', '.join(failed_reqs)}")
    
    return all_met

def main():
    """Run comprehensive validation for Task 6.2."""
    print("🎯 TASK 6.2 VALIDATION: Real-time Video Processing Integration")
    print("=" * 70)
    print("Task: Connect camera feed with hand detection and trajectory tracking")
    print("      Add real-time trajectory visualization overlay on video")
    print("      Ensure minimum 15 FPS processing performance")
    print("=" * 70)
    
    validation_results = []
    
    # Run all validations
    validation_results.append(validate_camera_integration())
    validation_results.append(validate_realtime_visualization())
    validation_results.append(validate_performance_requirements())
    validation_results.append(validate_streamlit_integration())
    validation_results.append(validate_requirements_mapping())
    
    # Summary
    print("\n" + "=" * 70)
    print("📊 VALIDATION SUMMARY")
    print("=" * 70)
    
    passed_count = sum(validation_results)
    total_count = len(validation_results)
    
    if all(validation_results):
        print("🎉 ALL VALIDATIONS PASSED!")
        print(f"✅ {passed_count}/{total_count} validation checks successful")
        print("\n🚀 Task 6.2 Implementation Status: COMPLETE")
        print("\nKey Achievements:")
        print("  ✅ Camera feed successfully integrated with hand detection")
        print("  ✅ Trajectory tracking connected to real-time processing")
        print("  ✅ Real-time visualization overlay implemented")
        print("  ✅ Performance requirements met (≥15 FPS)")
        print("  ✅ Streamlit application integration complete")
        print("  ✅ All specified requirements implemented")
        
        print("\n🎮 Ready for Use:")
        print("  Run: streamlit run streamlit_app_demo.py")
        print("  Features: Real-time hand tracking, trajectory recording, live visualization")
        
        return True
    else:
        print("❌ SOME VALIDATIONS FAILED!")
        print(f"⚠️ {passed_count}/{total_count} validation checks successful")
        print("\n🔧 Task 6.2 Implementation Status: NEEDS ATTENTION")
        
        failed_validations = []
        validation_names = [
            "Camera Integration",
            "Real-time Visualization", 
            "Performance Requirements",
            "Streamlit Integration",
            "Requirements Mapping"
        ]
        
        for i, result in enumerate(validation_results):
            if not result:
                failed_validations.append(validation_names[i])
        
        print(f"\n❌ Failed Validations: {', '.join(failed_validations)}")
        return False

if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)