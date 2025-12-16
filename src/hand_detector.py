"""
HandDetector module for real-time hand landmark detection using MediaPipe Hands.
Implements fingertip position extraction and hand presence validation.
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional

try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True
    print(f"✅ MediaPipe {mp.__version__} available")
except ImportError:
    MEDIAPIPE_AVAILABLE = False
    print("⚠️ MediaPipe not available, using fallback hand detection")


class HandDetector:
    """
    Real-time hand detection and tracking using MediaPipe Hands.
    
    This class provides functionality to detect hand landmarks, extract fingertip
    positions, and validate hand presence in video frames.
    """
    
    def __init__(self, 
                 max_num_hands: int = 1,
                 min_detection_confidence: float = 0.7,
                 min_tracking_confidence: float = 0.5):
        """
        Initialize the HandDetector with MediaPipe Hands.
        
        Args:
            max_num_hands: Maximum number of hands to detect
            min_detection_confidence: Minimum confidence for hand detection
            min_tracking_confidence: Minimum confidence for hand tracking
        """
        self.max_num_hands = max_num_hands
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence
        
        # Index fingertip landmark ID in MediaPipe hand model
        self.INDEX_FINGER_TIP = 8
        
        if MEDIAPIPE_AVAILABLE:
            try:
                # Try to use MediaPipe - handle different API versions gracefully
                if hasattr(mp, 'solutions') and hasattr(mp.solutions, 'hands'):
                    # Legacy solutions API
                    self.mp_hands = mp.solutions.hands
                    self.mp_drawing = mp.solutions.drawing_utils
                    
                    self.hands = self.mp_hands.Hands(
                        static_image_mode=False,
                        max_num_hands=max_num_hands,
                        min_detection_confidence=min_detection_confidence,
                        min_tracking_confidence=min_tracking_confidence
                    )
                    self.mediapipe_mode = 'solutions'
                    print("✅ MediaPipe Hands (Solutions API) initialized successfully")
                elif hasattr(mp, 'tasks'):
                    # New tasks API - use simplified approach for now
                    print("⚠️ MediaPipe Tasks API detected but not fully implemented")
                    print("   Using fallback detection for compatibility")
                    self._init_fallback()
                else:
                    # Fallback to simplified detection if API not available
                    raise ImportError("No compatible MediaPipe API found")
                    
            except Exception as e:
                print(f"⚠️ MediaPipe initialization failed: {e}")
                print("   Falling back to simplified hand detection")
                self._init_fallback()
        else:
            self._init_fallback()
    
    def _init_fallback(self):
        """Initialize fallback hand detection."""
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(detectShadows=True)
        self.prev_frame = None
        self.mediapipe_mode = 'fallback'
        print("⚠️ Using simplified hand detection (fallback mode)")
        
    def detect_hands(self, frame: np.ndarray) -> Optional[List]:
        """
        Detect hand landmarks in the given frame using MediaPipe Hands.
        
        Args:
            frame: Input video frame as numpy array
            
        Returns:
            List of hand landmarks if detected, None otherwise
        """
        if frame is None:
            return None
        
        if MEDIAPIPE_AVAILABLE and hasattr(self, 'mediapipe_mode') and self.mediapipe_mode == 'solutions':
            try:
                # Convert BGR to RGB for MediaPipe
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # Process the frame with MediaPipe Hands
                results = self.hands.process(rgb_frame)
                
                if results.multi_hand_landmarks:
                    return results.multi_hand_landmarks
                else:
                    return None
            except Exception as e:
                print(f"MediaPipe processing error: {e}")
                return self._detect_hands_fallback(frame)
        else:
            # Fallback to simplified detection
            return self._detect_hands_fallback(frame)
    
    def _detect_hands_fallback(self, frame: np.ndarray) -> Optional[List]:
        """
        Fallback hand detection using motion and contours.
        Optimized for better performance and reduced false positives.
        
        Args:
            frame: Input video frame
            
        Returns:
            List of simulated hand landmarks if motion detected, None otherwise
        """
        # Resize frame for faster processing
        height, width = frame.shape[:2]
        small_frame = cv2.resize(frame, (width//2, height//2))
        gray = cv2.cvtColor(small_frame, cv2.COLOR_BGR2GRAY)
        
        # Apply background subtraction with reduced learning rate for stability
        if not hasattr(self, 'bg_subtractor'):
            self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
                detectShadows=False, 
                varThreshold=50,
                history=100
            )
        
        fg_mask = self.bg_subtractor.apply(gray, learningRate=0.01)
        
        # Morphological operations to reduce noise
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)
        
        # Find contours with stricter criteria
        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return None
        
        # More strict area and shape filtering
        valid_contours = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area >= 500:  # Minimum area for hand (in small frame)
                # Check aspect ratio to filter out non-hand shapes
                x, y, w, h = cv2.boundingRect(contour)
                aspect_ratio = w / h if h > 0 else 0
                if 0.3 <= aspect_ratio <= 3.0:  # Reasonable aspect ratio for hand
                    valid_contours.append(contour)
        
        if not valid_contours:
            return None
        
        # Find the largest valid contour
        largest_contour = max(valid_contours, key=cv2.contourArea)
        
        # Scale back to original frame coordinates
        largest_contour = largest_contour * 2
        
        # Create simplified hand landmarks
        # Get bounding box of the contour
        x, y, w, h = cv2.boundingRect(largest_contour)
        
        # Additional validation - check if the detected region looks like a hand
        if w < 30 or h < 30:  # Too small to be a hand
            return None
        
        if w > width * 0.8 or h > height * 0.8:  # Too large, likely noise
            return None
        
        # Create simulated hand landmarks (21 points)
        landmarks = []
        height, width = frame.shape[:2]
        
        # Pre-calculate common values
        center_x = x + w // 2
        center_y = y + h // 2
        
        # Create only essential landmarks for better performance
        essential_landmarks = [0, 4, 8, 12, 16, 20]  # Key landmarks including fingertip
        
        for i in essential_landmarks:
            if i == self.INDEX_FINGER_TIP:  # Index fingertip
                # Place fingertip at the highest point of the contour
                norm_x = center_x / width
                norm_y = y / height  # Top of bounding box
            else:
                # Simplified positioning for other landmarks
                offset_x = (i % 3 - 1) * w // 8
                offset_y = (i // 3 - 1) * h // 8
                norm_x = (center_x + offset_x) / width
                norm_y = (center_y + offset_y) / height
            
            # Clamp to valid range
            norm_x = max(0, min(1, norm_x))
            norm_y = max(0, min(1, norm_y))
            
            # Create landmark-like object
            landmark = type('Landmark', (), {
                'x': norm_x,
                'y': norm_y,
                'z': 0.0
            })()
            landmarks.append(landmark)
        
        # Pad to 21 landmarks for compatibility
        while len(landmarks) < 21:
            landmarks.append(landmarks[-1])  # Duplicate last landmark
        
        return [landmarks] if landmarks else None
    
    def get_fingertip_position(self, landmarks, frame_shape: Tuple[int, int]) -> Optional[Tuple[int, int]]:
        """
        Extract index fingertip position from hand landmarks.
        
        Args:
            landmarks: Hand landmarks from MediaPipe detection
            frame_shape: Shape of the frame (height, width)
            
        Returns:
            Tuple of (x, y) coordinates of index fingertip, None if not available
        """
        if landmarks is None or len(landmarks) == 0:
            return None
            
        height, width = frame_shape[:2]
        
        # Get the first hand's landmarks
        first_hand = landmarks[0]
        
        if (MEDIAPIPE_AVAILABLE and hasattr(self, 'mediapipe_mode') and 
            self.mediapipe_mode == 'solutions' and hasattr(first_hand, 'landmark')):
            # MediaPipe landmarks are accessed differently
            if len(first_hand.landmark) <= self.INDEX_FINGER_TIP:
                return None
            
            # Get index fingertip landmark
            fingertip_landmark = first_hand.landmark[self.INDEX_FINGER_TIP]
            
            # Convert normalized coordinates to pixel coordinates
            x = int(fingertip_landmark.x * width)
            y = int(fingertip_landmark.y * height)
            
            return (x, y)
        else:
            # Fallback implementation
            if len(first_hand) <= self.INDEX_FINGER_TIP:
                return None
            
            # Get index fingertip landmark
            fingertip_landmark = first_hand[self.INDEX_FINGER_TIP]
            
            # Convert normalized coordinates to pixel coordinates
            x = int(fingertip_landmark.x * width)
            y = int(fingertip_landmark.y * height)
            
            return (x, y)
    
    def is_hand_present(self, landmarks) -> bool:
        """
        Validate if a hand is present and properly detected.
        
        Args:
            landmarks: Hand landmarks from detection
            
        Returns:
            True if hand is present and valid, False otherwise
        """
        if landmarks is None or len(landmarks) == 0:
            return False
            
        # Get the first hand
        first_hand = landmarks[0]
        
        if (MEDIAPIPE_AVAILABLE and hasattr(self, 'mediapipe_mode') and 
            self.mediapipe_mode == 'solutions' and hasattr(first_hand, 'landmark')):
            # MediaPipe landmarks structure
            if not hasattr(first_hand, 'landmark') or len(first_hand.landmark) < 21:
                return False
                
            # Additional validation: check if fingertip landmark exists and has valid coordinates
            if len(first_hand.landmark) <= self.INDEX_FINGER_TIP:
                return False
                
            fingertip = first_hand.landmark[self.INDEX_FINGER_TIP]
            
            # Ensure coordinates are within valid range [0, 1] for normalized coordinates
            if (hasattr(fingertip, 'x') and hasattr(fingertip, 'y') and
                0 <= fingertip.x <= 1 and 0 <= fingertip.y <= 1):
                return True
        else:
            # Fallback implementation
            if not isinstance(first_hand, list) or len(first_hand) < 21:
                return False
                
            # Additional validation: check if fingertip landmark exists and has valid coordinates
            if len(first_hand) <= self.INDEX_FINGER_TIP:
                return False
                
            fingertip = first_hand[self.INDEX_FINGER_TIP]
            
            # Ensure coordinates are within valid range [0, 1] for normalized coordinates
            if (hasattr(fingertip, 'x') and hasattr(fingertip, 'y') and
                0 <= fingertip.x <= 1 and 0 <= fingertip.y <= 1):
                return True
            
        return False
    
    def draw_landmarks(self, frame: np.ndarray, landmarks) -> np.ndarray:
        """
        Draw hand landmarks on the frame for visualization.
        
        Args:
            frame: Input video frame
            landmarks: Hand landmarks to draw
            
        Returns:
            Frame with drawn landmarks
        """
        if landmarks is None or len(landmarks) == 0:
            return frame
            
        annotated_frame = frame.copy()
        height, width = frame.shape[:2]
        
        if (MEDIAPIPE_AVAILABLE and hasattr(self, 'mediapipe_mode') and 
            self.mediapipe_mode == 'solutions' and hasattr(self, 'mp_drawing')):
            # Use MediaPipe drawing utilities for proper landmark visualization
            for hand_landmarks in landmarks:
                # Draw hand landmarks and connections
                self.mp_drawing.draw_landmarks(
                    annotated_frame, 
                    hand_landmarks, 
                    self.mp_hands.HAND_CONNECTIONS,
                    self.mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2, circle_radius=2),
                    self.mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2)
                )
                
                # Highlight index fingertip
                if len(hand_landmarks.landmark) > self.INDEX_FINGER_TIP:
                    fingertip = hand_landmarks.landmark[self.INDEX_FINGER_TIP]
                    x = int(fingertip.x * width)
                    y = int(fingertip.y * height)
                    
                    # Draw larger circle for fingertip
                    cv2.circle(annotated_frame, (x, y), 8, (255, 0, 0), -1)
                    cv2.circle(annotated_frame, (x, y), 12, (255, 0, 0), 2)
                
                # Add text indicator
                cv2.putText(annotated_frame, "HAND DETECTED", (10, 90), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        else:
            # Fallback drawing for simplified detection
            for hand_landmarks in landmarks:
                # Convert normalized landmarks to pixel coordinates
                landmark_points = []
                for landmark in hand_landmarks:
                    x = int(landmark.x * width)
                    y = int(landmark.y * height)
                    landmark_points.append((x, y))
                
                # Draw simplified hand representation
                if len(landmark_points) > self.INDEX_FINGER_TIP:
                    # Draw a simple hand outline
                    center = landmark_points[0] if landmark_points else (width//2, height//2)
                    
                    # Draw palm area
                    cv2.circle(annotated_frame, center, 50, (0, 255, 0), 2)
                    
                    # Highlight index fingertip
                    fingertip_pos = landmark_points[self.INDEX_FINGER_TIP]
                    cv2.circle(annotated_frame, fingertip_pos, 8, (0, 255, 0), -1)
                    cv2.circle(annotated_frame, fingertip_pos, 12, (0, 255, 0), 2)
                    
                    # Draw line from palm to fingertip
                    cv2.line(annotated_frame, center, fingertip_pos, (0, 255, 0), 2)
                    
                    # Add text indicator
                    cv2.putText(annotated_frame, "HAND DETECTED (FALLBACK)", (10, 90), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        return annotated_frame
    
    def get_hand_info(self, frame: np.ndarray) -> dict:
        """
        Get comprehensive hand detection information from a frame.
        
        Args:
            frame: Input video frame
            
        Returns:
            Dictionary containing detection results and fingertip position
        """
        landmarks = self.detect_hands(frame)
        
        result = {
            'hand_detected': False,
            'fingertip_position': None,
            'landmarks': None,
            'frame_with_landmarks': frame
        }
        
        if landmarks and len(landmarks) > 0:
            if self.is_hand_present(landmarks):
                result['hand_detected'] = True
                result['landmarks'] = landmarks[0]  # Use first detected hand
                result['fingertip_position'] = self.get_fingertip_position(
                    landmarks, frame.shape
                )
                result['frame_with_landmarks'] = self.draw_landmarks(frame, landmarks)
        
        return result
    
    def __del__(self):
        """Clean up MediaPipe resources."""
        if (MEDIAPIPE_AVAILABLE and hasattr(self, 'hands') and 
            hasattr(self, 'mediapipe_mode') and self.mediapipe_mode == 'solutions'):
            try:
                self.hands.close()
            except:
                pass