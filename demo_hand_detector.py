"""
Demo script showing how to use the HandDetector class.
This script demonstrates the basic usage pattern for real-time hand detection.
"""

import sys
import os

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

try:
    import cv2
    import numpy as np
    from hand_detector import HandDetector
    
    def demo_hand_detection():
        """Demonstrate HandDetector usage with camera feed."""
        print("Starting HandDetector demo...")
        print("Note: This demo requires a camera and MediaPipe installation.")
        
        # Initialize the hand detector
        detector = HandDetector(
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        
        # Initialize camera
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("Error: Could not open camera")
            return
        
        print("Camera opened successfully. Press 'q' to quit.")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame")
                break
            
            # Get hand detection information
            hand_info = detector.get_hand_info(frame)
            
            # Display results
            display_frame = hand_info['frame_with_landmarks']
            
            if hand_info['hand_detected']:
                fingertip_pos = hand_info['fingertip_position']
                cv2.putText(display_frame, f"Fingertip: {fingertip_pos}", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(display_frame, "Hand Detected", 
                           (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            else:
                cv2.putText(display_frame, "No Hand Detected", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            # Show the frame
            cv2.imshow('Hand Detection Demo', display_frame)
            
            # Break on 'q' key press
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        # Clean up
        cap.release()
        cv2.destroyAllWindows()
        print("Demo completed.")
    
    if __name__ == "__main__":
        demo_hand_detection()
        
except ImportError as e:
    print(f"Dependencies not available: {e}")
    print("\nTo run this demo, install the required dependencies:")
    print("pip install mediapipe opencv-python")
    print("\nThe HandDetector class has been implemented with the following features:")
    print("- Real-time hand landmark detection using MediaPipe Hands")
    print("- Index fingertip position extraction")
    print("- Hand presence validation")
    print("- Landmark visualization")
    print("- Comprehensive hand information retrieval")
    print("\nClass methods available:")
    print("- detect_hands(frame): Detect hand landmarks in frame")
    print("- get_fingertip_position(landmarks, frame_shape): Extract fingertip coordinates")
    print("- is_hand_present(landmarks): Validate hand presence")
    print("- draw_landmarks(frame, landmarks): Visualize hand landmarks")
    print("- get_hand_info(frame): Get comprehensive detection information")