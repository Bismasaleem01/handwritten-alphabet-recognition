"""
Demo script showing TrajectoryTracker integration with HandDetector.
This demonstrates real-time fingertip trajectory tracking and visualization.
"""

import sys
import os
import cv2
import time

# Add src directory to Python path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from hand_detector import HandDetector
from modules.trajectory_tracker import TrajectoryTracker


def main():
    """Main demo function for trajectory tracking."""
    print("Starting TrajectoryTracker Demo...")
    print("Instructions:")
    print("- Show your hand to the camera")
    print("- Move your index finger to draw in the air")
    print("- Press 'c' to clear trajectory")
    print("- Press 's' to apply smoothing")
    print("- Press 'q' to quit")
    
    # Initialize components
    hand_detector = HandDetector(
        min_detection_confidence=0.7,
        min_tracking_confidence=0.5
    )
    
    trajectory_tracker = TrajectoryTracker(
        max_points=500,
        min_distance_threshold=3.0
    )
    
    # Initialize camera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open camera")
        return
    
    # Set camera properties
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    print("Demo started! Press 'q' to quit.")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read frame")
            break
        
        # Flip frame horizontally for mirror effect
        frame = cv2.flip(frame, 1)
        
        # Get hand detection info
        hand_info = hand_detector.get_hand_info(frame)
        
        # Draw hand landmarks
        display_frame = hand_info['frame_with_landmarks']
        
        # Add fingertip to trajectory if hand is detected
        if hand_info['hand_detected'] and hand_info['fingertip_position']:
            x, y = hand_info['fingertip_position']
            trajectory_tracker.add_point(x, y)
        
        # Draw trajectory on frame
        display_frame = trajectory_tracker.draw_trajectory(display_frame)
        
        # Add status information
        stats = trajectory_tracker.get_trajectory_statistics()
        
        # Display trajectory statistics
        cv2.putText(display_frame, f"Points: {stats['point_count']}", 
                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        if stats['duration'] > 0:
            cv2.putText(display_frame, f"Duration: {stats['duration']:.1f}s", 
                       (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(display_frame, f"Distance: {stats['total_distance']:.1f}px", 
                       (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Display hand detection status
        status_color = (0, 255, 0) if hand_info['hand_detected'] else (0, 0, 255)
        status_text = "Hand Detected" if hand_info['hand_detected'] else "No Hand"
        cv2.putText(display_frame, status_text, 
                   (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)
        
        # Display controls
        cv2.putText(display_frame, "Controls: 'c'=clear, 's'=smooth, 'q'=quit", 
                   (10, display_frame.shape[0] - 20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        # Show frame
        cv2.imshow('TrajectoryTracker Demo', display_frame)
        
        # Handle key presses
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            break
        elif key == ord('c'):
            trajectory_tracker.clear_trajectory()
            print("Trajectory cleared")
        elif key == ord('s'):
            if not trajectory_tracker.is_empty():
                trajectory_tracker.apply_trajectory_smoothing()
                print("Trajectory smoothed")
            else:
                print("No trajectory to smooth")
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print("Demo ended.")


if __name__ == "__main__":
    main()