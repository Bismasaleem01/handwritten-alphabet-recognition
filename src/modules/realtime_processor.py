"""
Real-time Video Processing Integration Module

This module integrates camera feed with hand detection and trajectory tracking
to provide real-time video processing with trajectory visualization overlay.
Ensures minimum 15 FPS processing performance as per requirements.
"""

import cv2
import numpy as np
import time
import threading
from typing import Optional, Tuple, Callable, Dict, Any
from dataclasses import dataclass
import queue

# Import our custom modules
from src.hand_detector import HandDetector
from src.modules.trajectory_tracker import TrajectoryTracker


@dataclass
class ProcessingStats:
    """Statistics for real-time processing performance."""
    fps: float = 0.0
    frame_count: int = 0
    processing_time: float = 0.0
    hand_detected: bool = False
    trajectory_points: int = 0
    last_update: float = 0.0


class RealtimeVideoProcessor:
    """
    Real-time video processing integration for air alphabet recognition.
    
    Connects camera feed with hand detection and trajectory tracking,
    provides real-time visualization overlay, and maintains 15+ FPS performance.
    """
    
    def __init__(self, 
                 camera_index: int = 0,
                 target_fps: int = 30,
                 min_fps_threshold: int = 15,
                 frame_width: int = 640,
                 frame_height: int = 480):
        """
        Initialize the real-time video processor.
        
        Args:
            camera_index: Camera device index (0 for default camera)
            target_fps: Target frames per second for processing
            min_fps_threshold: Minimum acceptable FPS (requirement: 15)
            frame_width: Camera frame width
            frame_height: Camera frame height
        """
        self.camera_index = camera_index
        self.target_fps = target_fps
        self.min_fps_threshold = min_fps_threshold
        self.frame_width = frame_width
        self.frame_height = frame_height
        
        # Initialize components with optimized settings
        self.hand_detector = HandDetector(
            max_num_hands=1,
            min_detection_confidence=0.6,  # Lower for better performance
            min_tracking_confidence=0.4    # Lower for better performance
        )
        
        self.trajectory_tracker = TrajectoryTracker(
            max_points=1000,
            smoothing_window=5,
            min_distance_threshold=3.0
        )
        
        # Camera and processing state
        self.camera = None
        self.is_running = False
        self.is_recording = False
        
        # Performance monitoring
        self.stats = ProcessingStats()
        self.frame_times = []
        self.max_frame_time_samples = 30
        
        # Threading for performance
        self.frame_queue = queue.Queue(maxsize=2)
        self.result_queue = queue.Queue(maxsize=2)
        self.processing_thread = None
        
        # Callbacks for external integration
        self.on_frame_processed: Optional[Callable] = None
        self.on_trajectory_updated: Optional[Callable] = None
        self.on_performance_update: Optional[Callable] = None
        
        # Visualization settings
        self.show_fps = True
        self.show_hand_landmarks = True
        self.show_trajectory = True
        self.show_stats = True
        
    def initialize_camera(self) -> bool:
        """
        Initialize camera with optimal settings for real-time processing.
        
        Returns:
            True if camera initialized successfully, False otherwise
        """
        try:
            self.camera = cv2.VideoCapture(self.camera_index)
            
            if not self.camera.isOpened():
                print(f"Error: Could not open camera {self.camera_index}")
                return False
            
            # Set camera properties for optimal performance
            self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_width)
            self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)
            self.camera.set(cv2.CAP_PROP_FPS, self.target_fps)
            
            # Optimize for performance
            self.camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce buffer for lower latency
            self.camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'))  # Use MJPEG for better performance
            
            # Disable auto-exposure and auto-focus for consistent performance
            self.camera.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)  # Manual exposure
            self.camera.set(cv2.CAP_PROP_AUTOFOCUS, 0)  # Disable autofocus
            
            # Test camera by reading a frame
            ret, frame = self.camera.read()
            if not ret:
                print("Error: Could not read frame from camera")
                self.camera.release()
                return False
            
            print(f"Camera initialized: {frame.shape[1]}x{frame.shape[0]} @ {self.target_fps} FPS")
            return True
            
        except Exception as e:
            print(f"Error initializing camera: {e}")
            return False
    
    def start_processing(self) -> bool:
        """
        Start real-time video processing.
        
        Returns:
            True if processing started successfully, False otherwise
        """
        if self.is_running:
            print("Processing already running")
            return True
        
        if not self.initialize_camera():
            return False
        
        self.is_running = True
        self.stats = ProcessingStats()
        self.stats.last_update = time.time()
        
        # Start processing thread for better performance
        self.processing_thread = threading.Thread(target=self._processing_loop, daemon=True)
        self.processing_thread.start()
        
        print("Real-time video processing started")
        return True
    
    def stop_processing(self) -> None:
        """Stop real-time video processing and cleanup resources."""
        self.is_running = False
        
        if self.processing_thread and self.processing_thread.is_alive():
            self.processing_thread.join(timeout=2.0)
        
        if self.camera:
            self.camera.release()
            self.camera = None
        
        # Clear queues
        while not self.frame_queue.empty():
            try:
                self.frame_queue.get_nowait()
            except queue.Empty:
                break
        
        while not self.result_queue.empty():
            try:
                self.result_queue.get_nowait()
            except queue.Empty:
                break
        
        print("Real-time video processing stopped")
    
    def _processing_loop(self) -> None:
        """Main processing loop running in separate thread."""
        frame_time_target = 1.0 / self.target_fps
        
        while self.is_running:
            start_time = time.time()
            
            # Read frame from camera
            if self.camera is None:
                break
            
            ret, frame = self.camera.read()
            if not ret:
                print("Warning: Failed to read frame from camera")
                continue
            
            # Process frame
            processed_frame = self._process_frame(frame)
            
            # Update performance statistics
            processing_time = time.time() - start_time
            self._update_performance_stats(processing_time)
            
            # Put result in queue for main thread
            try:
                self.result_queue.put_nowait({
                    'frame': processed_frame,
                    'stats': self.stats,
                    'timestamp': time.time()
                })
            except queue.Full:
                # Skip frame if queue is full (maintain real-time performance)
                pass
            
            # Maintain target FPS
            elapsed = time.time() - start_time
            sleep_time = max(0, frame_time_target - elapsed)
            if sleep_time > 0:
                time.sleep(sleep_time)
    
    def _process_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Process a single frame with hand detection and trajectory tracking.
        
        Args:
            frame: Input camera frame
            
        Returns:
            Processed frame with overlays
        """
        # Flip frame horizontally for mirror effect
        frame = cv2.flip(frame, 1)
        
        # Detect hands
        hand_info = self.hand_detector.get_hand_info(frame)
        
        # Update statistics
        self.stats.hand_detected = hand_info['hand_detected']
        
        # Process trajectory if hand is detected and recording
        if hand_info['hand_detected'] and self.is_recording:
            fingertip_pos = hand_info['fingertip_position']
            if fingertip_pos:
                # Add point to trajectory
                point_added = self.trajectory_tracker.add_point(fingertip_pos[0], fingertip_pos[1])
                
                # Update trajectory statistics
                self.stats.trajectory_points = self.trajectory_tracker.get_trajectory_length()
                
                # Call trajectory update callback
                if point_added and self.on_trajectory_updated:
                    self.on_trajectory_updated(fingertip_pos, self.trajectory_tracker.get_trajectory())
        
        # Create visualization overlay
        annotated_frame = self._create_visualization_overlay(frame, hand_info)
        
        # Call frame processed callback
        if self.on_frame_processed:
            self.on_frame_processed(annotated_frame, hand_info, self.stats)
        
        return annotated_frame
    
    def _create_visualization_overlay(self, frame: np.ndarray, hand_info: Dict[str, Any]) -> np.ndarray:
        """
        Create visualization overlay with hand landmarks and trajectory.
        
        Args:
            frame: Input frame
            hand_info: Hand detection information
            
        Returns:
            Frame with visualization overlay
        """
        overlay_frame = frame.copy()
        
        # Draw hand landmarks if enabled and detected
        if self.show_hand_landmarks and hand_info['hand_detected']:
            overlay_frame = hand_info['frame_with_landmarks']
        
        # Draw trajectory if enabled and recording
        if self.show_trajectory and not self.trajectory_tracker.is_empty():
            overlay_frame = self.trajectory_tracker.draw_trajectory(overlay_frame)
        
        # Draw recording indicator
        if self.is_recording:
            self._draw_recording_indicator(overlay_frame)
        
        # Draw performance statistics
        if self.show_stats:
            self._draw_performance_stats(overlay_frame)
        
        # Draw FPS counter
        if self.show_fps:
            self._draw_fps_counter(overlay_frame)
        
        return overlay_frame
    
    def _draw_recording_indicator(self, frame: np.ndarray) -> None:
        """Draw recording indicator on frame."""
        # Red circle for recording
        cv2.circle(frame, (30, 30), 15, (0, 0, 255), -1)
        cv2.putText(frame, "REC", (50, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        # Recording status text
        status_text = f"Recording - Points: {self.stats.trajectory_points}"
        cv2.putText(frame, status_text, (10, frame.shape[0] - 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    
    def _draw_performance_stats(self, frame: np.ndarray) -> None:
        """Draw performance statistics on frame."""
        y_offset = 70
        line_height = 25
        
        # Hand detection status
        hand_status = "HAND DETECTED" if self.stats.hand_detected else "NO HAND"
        color = (0, 255, 0) if self.stats.hand_detected else (0, 0, 255)
        cv2.putText(frame, hand_status, (10, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        # Processing time
        proc_text = f"Proc: {self.stats.processing_time:.1f}ms"
        cv2.putText(frame, proc_text, (10, y_offset + line_height), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Frame count
        frame_text = f"Frames: {self.stats.frame_count}"
        cv2.putText(frame, frame_text, (10, y_offset + 2 * line_height), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    def _draw_fps_counter(self, frame: np.ndarray) -> None:
        """Draw FPS counter on frame."""
        fps_text = f"FPS: {self.stats.fps:.1f}"
        
        # Color code FPS based on performance threshold
        if self.stats.fps >= self.min_fps_threshold:
            color = (0, 255, 0)  # Green for good performance
        elif self.stats.fps >= self.min_fps_threshold * 0.8:
            color = (0, 255, 255)  # Yellow for acceptable performance
        else:
            color = (0, 0, 255)  # Red for poor performance
        
        cv2.putText(frame, fps_text, (frame.shape[1] - 120, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    
    def _update_performance_stats(self, processing_time: float) -> None:
        """Update performance statistics."""
        current_time = time.time()
        
        # Update processing time (convert to milliseconds)
        self.stats.processing_time = processing_time * 1000
        
        # Update frame count
        self.stats.frame_count += 1
        
        # Update frame times for FPS calculation
        self.frame_times.append(current_time)
        
        # Keep only recent frame times
        if len(self.frame_times) > self.max_frame_time_samples:
            self.frame_times.pop(0)
        
        # Calculate FPS
        if len(self.frame_times) >= 2:
            time_span = self.frame_times[-1] - self.frame_times[0]
            if time_span > 0:
                self.stats.fps = (len(self.frame_times) - 1) / time_span
        
        # Call performance update callback
        if (current_time - self.stats.last_update) >= 1.0:  # Update every second
            self.stats.last_update = current_time
            if self.on_performance_update:
                self.on_performance_update(self.stats)
    
    def get_latest_frame(self) -> Optional[Dict[str, Any]]:
        """
        Get the latest processed frame from the processing thread.
        
        Returns:
            Dictionary with frame, stats, and timestamp, or None if no frame available
        """
        try:
            return self.result_queue.get_nowait()
        except queue.Empty:
            return None
    
    def start_trajectory_recording(self) -> None:
        """Start recording trajectory points."""
        self.is_recording = True
        self.trajectory_tracker.clear_trajectory()
        print("Started trajectory recording")
    
    def stop_trajectory_recording(self) -> Tuple[bool, Optional[list]]:
        """
        Stop recording trajectory and return the captured trajectory.
        
        Returns:
            Tuple of (success, trajectory_points)
        """
        self.is_recording = False
        
        trajectory = self.trajectory_tracker.get_trajectory()
        success = len(trajectory) >= 5  # Minimum points for valid trajectory
        
        print(f"Stopped trajectory recording - {len(trajectory)} points captured")
        return success, trajectory if success else None
    
    def clear_trajectory(self) -> None:
        """Clear the current trajectory."""
        self.trajectory_tracker.clear_trajectory()
        self.stats.trajectory_points = 0
    
    def is_trajectory_recording(self) -> bool:
        """Check if trajectory recording is active."""
        return self.is_recording
    
    def get_trajectory_stats(self) -> Dict[str, Any]:
        """Get current trajectory statistics."""
        return self.trajectory_tracker.get_trajectory_statistics()
    
    def get_performance_stats(self) -> ProcessingStats:
        """Get current performance statistics."""
        return self.stats
    
    def set_visualization_options(self, 
                                show_fps: bool = None,
                                show_hand_landmarks: bool = None,
                                show_trajectory: bool = None,
                                show_stats: bool = None) -> None:
        """
        Configure visualization options.
        
        Args:
            show_fps: Whether to show FPS counter
            show_hand_landmarks: Whether to show hand landmarks
            show_trajectory: Whether to show trajectory overlay
            show_stats: Whether to show performance statistics
        """
        if show_fps is not None:
            self.show_fps = show_fps
        if show_hand_landmarks is not None:
            self.show_hand_landmarks = show_hand_landmarks
        if show_trajectory is not None:
            self.show_trajectory = show_trajectory
        if show_stats is not None:
            self.show_stats = show_stats
    
    def set_callbacks(self, 
                     on_frame_processed: Callable = None,
                     on_trajectory_updated: Callable = None,
                     on_performance_update: Callable = None) -> None:
        """
        Set callback functions for external integration.
        
        Args:
            on_frame_processed: Called when each frame is processed
            on_trajectory_updated: Called when trajectory is updated
            on_performance_update: Called when performance stats are updated
        """
        if on_frame_processed is not None:
            self.on_frame_processed = on_frame_processed
        if on_trajectory_updated is not None:
            self.on_trajectory_updated = on_trajectory_updated
        if on_performance_update is not None:
            self.on_performance_update = on_performance_update
    
    def get_camera_info(self) -> Dict[str, Any]:
        """Get camera information and settings."""
        if not self.camera:
            return {}
        
        return {
            'width': int(self.camera.get(cv2.CAP_PROP_FRAME_WIDTH)),
            'height': int(self.camera.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            'fps': self.camera.get(cv2.CAP_PROP_FPS),
            'buffer_size': int(self.camera.get(cv2.CAP_PROP_BUFFERSIZE)),
            'is_opened': self.camera.isOpened()
        }
    
    def adjust_performance_settings(self, 
                                  target_fps: int = None,
                                  frame_width: int = None,
                                  frame_height: int = None) -> bool:
        """
        Adjust performance settings during runtime.
        
        Args:
            target_fps: New target FPS
            frame_width: New frame width
            frame_height: New frame height
            
        Returns:
            True if settings were applied successfully
        """
        if not self.camera:
            return False
        
        try:
            if target_fps is not None:
                self.target_fps = target_fps
                self.camera.set(cv2.CAP_PROP_FPS, target_fps)
            
            if frame_width is not None:
                self.frame_width = frame_width
                self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, frame_width)
            
            if frame_height is not None:
                self.frame_height = frame_height
                self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, frame_height)
            
            return True
            
        except Exception as e:
            print(f"Error adjusting performance settings: {e}")
            return False
    
    def __enter__(self):
        """Context manager entry."""
        self.start_processing()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.stop_processing()