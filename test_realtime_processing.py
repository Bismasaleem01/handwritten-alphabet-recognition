#!/usr/bin/env python3
"""
Test script for real-time video processing integration.

This script tests the real-time video processor to ensure it meets
the 15 FPS minimum requirement and properly integrates hand detection
with trajectory tracking.
"""

import cv2
import time
import sys
from typing import Dict, Any

try:
    from src.modules.realtime_processor import RealtimeVideoProcessor, ProcessingStats
    REALTIME_AVAILABLE = True
except ImportError as e:
    print(f"Error importing real-time processor: {e}")
    REALTIME_AVAILABLE = False
    sys.exit(1)


def test_performance_callback(stats: ProcessingStats):
    """Callback for performance updates."""
    print(f"Performance Update - FPS: {stats.fps:.1f}, "
          f"Processing: {stats.processing_time:.1f}ms, "
          f"Hand: {'Yes' if stats.hand_detected else 'No'}")


def test_trajectory_callback(fingertip_pos, trajectory):
    """Callback for trajectory updates."""
    print(f"Trajectory Update - Position: {fingertip_pos}, Points: {len(trajectory)}")


def test_frame_callback(frame, hand_info, stats):
    """Callback for frame processing."""
    # This could be used for additional frame processing
    pass


def main():
    """Main test function."""
    print("Testing Real-time Video Processing Integration")
    print("=" * 50)
    
    if not REALTIME_AVAILABLE:
        print("❌ Real-time processing not available")
        return False
    
    # Create processor instance
    processor = RealtimeVideoProcessor(
        camera_index=0,
        target_fps=30,
        min_fps_threshold=15,
        frame_width=640,
        frame_height=480
    )
    
    # Set callbacks
    processor.set_callbacks(
        on_frame_processed=test_frame_callback,
        on_trajectory_updated=test_trajectory_callback,
        on_performance_update=test_performance_callback
    )
    
    # Test camera initialization
    print("Testing camera initialization...")
    if not processor.initialize_camera():
        print("❌ Failed to initialize camera")
        return False
    
    print("✅ Camera initialized successfully")
    
    # Get camera info
    camera_info = processor.get_camera_info()
    print(f"Camera Info: {camera_info}")
    
    # Start processing
    print("\nStarting real-time processing...")
    if not processor.start_processing():
        print("❌ Failed to start processing")
        return False
    
    print("✅ Real-time processing started")
    
    try:
        # Test for 10 seconds
        test_duration = 10
        start_time = time.time()
        frame_count = 0
        fps_samples = []
        
        print(f"\nTesting for {test_duration} seconds...")
        print("Press 'q' to quit early, 's' to start recording, 'e' to stop recording")
        
        while time.time() - start_time < test_duration:
            # Get latest frame
            frame_data = processor.get_latest_frame()
            
            if frame_data:
                frame = frame_data['frame']
                stats = frame_data['stats']
                
                # Display frame
                cv2.imshow('Real-time Processing Test', frame)
                
                # Collect FPS samples
                if stats.fps > 0:
                    fps_samples.append(stats.fps)
                
                frame_count += 1
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("Quit requested by user")
                    break
                elif key == ord('s'):
                    print("Starting trajectory recording...")
                    processor.start_trajectory_recording()
                elif key == ord('e'):
                    print("Stopping trajectory recording...")
                    success, trajectory = processor.stop_trajectory_recording()
                    if success:
                        print(f"Trajectory captured: {len(trajectory)} points")
                    else:
                        print("No valid trajectory captured")
            
            time.sleep(0.01)  # Small delay to prevent excessive CPU usage
        
        # Calculate performance metrics
        elapsed_time = time.time() - start_time
        average_fps = sum(fps_samples) / len(fps_samples) if fps_samples else 0
        
        print(f"\nTest Results:")
        print(f"Duration: {elapsed_time:.1f} seconds")
        print(f"Frames processed: {frame_count}")
        print(f"Average FPS: {average_fps:.1f}")
        print(f"Min FPS requirement: 15.0")
        
        # Check performance requirement
        if average_fps >= 15.0:
            print("✅ Performance requirement met (≥15 FPS)")
            performance_passed = True
        else:
            print("❌ Performance requirement not met (<15 FPS)")
            performance_passed = False
        
        # Test trajectory functionality
        print("\nTesting trajectory recording...")
        processor.start_trajectory_recording()
        time.sleep(2)  # Record for 2 seconds
        success, trajectory = processor.stop_trajectory_recording()
        
        if success and trajectory:
            print(f"✅ Trajectory recording successful: {len(trajectory)} points")
            trajectory_passed = True
        else:
            print("❌ Trajectory recording failed or insufficient points")
            trajectory_passed = False
        
        # Final performance stats
        final_stats = processor.get_performance_stats()
        print(f"\nFinal Statistics:")
        print(f"Total frames: {final_stats.frame_count}")
        print(f"Final FPS: {final_stats.fps:.1f}")
        print(f"Last processing time: {final_stats.processing_time:.1f}ms")
        
        # Overall test result
        overall_passed = performance_passed and trajectory_passed
        
        if overall_passed:
            print("\n🎉 All tests passed! Real-time integration working correctly.")
        else:
            print("\n❌ Some tests failed. Check the issues above.")
        
        return overall_passed
        
    except KeyboardInterrupt:
        print("\nTest interrupted by user")
        return False
        
    except Exception as e:
        print(f"\nError during testing: {e}")
        return False
        
    finally:
        # Cleanup
        print("\nCleaning up...")
        processor.stop_processing()
        cv2.destroyAllWindows()
        print("Cleanup complete")


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)