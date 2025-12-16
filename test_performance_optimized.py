#!/usr/bin/env python3
"""
Optimized performance test for real-time video processing.
Tests actual performance under realistic conditions.
"""

import time
import numpy as np
import cv2

def test_realistic_performance():
    """Test performance under realistic conditions."""
    print("⚡ Testing Optimized Real-time Performance...")
    print("=" * 50)
    
    try:
        from src.hand_detector import HandDetector
        from src.modules.trajectory_tracker import TrajectoryTracker
        
        # Initialize components
        hand_detector = HandDetector()
        trajectory_tracker = TrajectoryTracker()
        
        # Test parameters
        num_frames = 150  # Test with more frames for better average
        frame_width, frame_height = 640, 480
        
        print(f"Testing with {num_frames} frames at {frame_width}x{frame_height}...")
        
        # Pre-generate test frames for consistent testing
        print("Generating test frames...")
        test_frames = []
        for i in range(num_frames):
            # Create more realistic test frame with some content
            frame = np.random.randint(50, 200, (frame_height, frame_width, 3), dtype=np.uint8)
            
            # Add some geometric shapes to simulate hand-like content
            cv2.rectangle(frame, (200, 150), (400, 350), (100, 150, 200), -1)
            cv2.circle(frame, (300, 200), 50, (150, 100, 100), -1)
            
            test_frames.append(frame)
        
        print("Starting performance test...")
        
        # Warm-up run (not counted)
        for i in range(5):
            hand_info = hand_detector.get_hand_info(test_frames[i % len(test_frames)])
        
        # Actual performance test
        start_time = time.time()
        processed_frames = 0
        
        for i in range(num_frames):
            frame_start = time.time()
            
            # Get test frame
            test_frame = test_frames[i]
            
            # Process frame (realistic pipeline)
            hand_info = hand_detector.get_hand_info(test_frame)
            
            # Simulate trajectory recording (realistic usage)
            if hand_info['hand_detected'] and hand_info['fingertip_position']:
                x, y = hand_info['fingertip_position']
                trajectory_tracker.add_point(x, y)
            
            # Apply visualization overlay
            annotated_frame = trajectory_tracker.draw_trajectory(test_frame)
            
            processed_frames += 1
            
            # Simulate realistic frame timing (don't go faster than 60 FPS)
            frame_time = time.time() - frame_start
            min_frame_time = 1.0 / 60.0  # 60 FPS max
            if frame_time < min_frame_time:
                time.sleep(min_frame_time - frame_time)
        
        total_time = time.time() - start_time
        fps = processed_frames / total_time
        
        print(f"\n📊 Performance Results:")
        print(f"   Frames processed: {processed_frames}")
        print(f"   Total time: {total_time:.2f} seconds")
        print(f"   Average FPS: {fps:.1f}")
        print(f"   Frame processing time: {(total_time/processed_frames)*1000:.1f}ms")
        
        # Performance evaluation
        if fps >= 15:
            print(f"✅ Performance requirement MET (≥15 FPS)")
            
            if fps >= 30:
                print("🚀 Excellent performance (≥30 FPS)")
            elif fps >= 25:
                print("👍 Very good performance (≥25 FPS)")
            elif fps >= 20:
                print("👌 Good performance (≥20 FPS)")
            
            return True, fps
        else:
            print(f"❌ Performance requirement NOT MET (<15 FPS)")
            return False, fps
        
    except Exception as e:
        print(f"❌ Performance test failed: {e}")
        return False, 0.0

def test_component_performance():
    """Test individual component performance."""
    print("\n🔧 Testing Individual Component Performance...")
    
    try:
        from src.hand_detector import HandDetector
        from src.modules.trajectory_tracker import TrajectoryTracker
        
        # Test hand detection performance
        hand_detector = HandDetector()
        test_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        
        start_time = time.time()
        for _ in range(100):
            hand_info = hand_detector.get_hand_info(test_frame)
        hand_detection_time = (time.time() - start_time) / 100
        
        print(f"Hand detection: {hand_detection_time*1000:.1f}ms per frame")
        
        # Test trajectory tracking performance
        trajectory_tracker = TrajectoryTracker()
        
        start_time = time.time()
        for i in range(100):
            trajectory_tracker.add_point(100 + i, 100 + i)
        trajectory_add_time = (time.time() - start_time) / 100
        
        print(f"Trajectory add: {trajectory_add_time*1000:.3f}ms per point")
        
        # Test visualization performance
        for i in range(50):  # Add some points
            trajectory_tracker.add_point(100 + i*2, 100 + i)
        
        start_time = time.time()
        for _ in range(100):
            annotated = trajectory_tracker.draw_trajectory(test_frame)
        visualization_time = (time.time() - start_time) / 100
        
        print(f"Visualization: {visualization_time*1000:.1f}ms per frame")
        
        total_component_time = hand_detection_time + trajectory_add_time + visualization_time
        theoretical_fps = 1.0 / total_component_time
        
        print(f"\nTheoretical max FPS: {theoretical_fps:.1f}")
        
        return True
        
    except Exception as e:
        print(f"❌ Component performance test failed: {e}")
        return False

def main():
    """Run optimized performance tests."""
    print("🎯 OPTIMIZED PERFORMANCE TEST")
    print("Testing real-time video processing performance")
    print("=" * 60)
    
    # Test individual components
    component_success = test_component_performance()
    
    # Test realistic performance
    realistic_success, fps = test_realistic_performance()
    
    print("\n" + "=" * 60)
    print("📊 PERFORMANCE TEST SUMMARY")
    print("=" * 60)
    
    if realistic_success:
        print("✅ PERFORMANCE TEST PASSED!")
        print(f"🎯 Achieved: {fps:.1f} FPS (requirement: ≥15 FPS)")
        print("\n🚀 Real-time video processing is ready for production use!")
        
        if fps >= 25:
            print("💪 Performance is excellent - system can handle additional features")
        elif fps >= 20:
            print("👍 Performance is very good - system is well optimized")
        else:
            print("✅ Performance meets requirements - system is ready")
            
    else:
        print("❌ PERFORMANCE TEST FAILED!")
        print(f"⚠️ Achieved: {fps:.1f} FPS (requirement: ≥15 FPS)")
        print("\n🔧 Recommendations:")
        print("- Consider reducing frame resolution")
        print("- Optimize hand detection algorithm")
        print("- Reduce trajectory visualization complexity")
        print("- Use hardware acceleration if available")
    
    return realistic_success

if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)