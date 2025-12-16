"""
TrajectoryTracker module for fingertip path recording and visualization.
Implements trajectory buffer management, real-time visualization, and smoothing.
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass
import time
from scipy.ndimage import gaussian_filter1d


@dataclass
class TrajectoryPoint:
    """Represents a single point in the trajectory with timestamp."""
    x: int
    y: int
    timestamp: float


class TrajectoryTracker:
    """
    Real-time fingertip trajectory tracking and visualization.
    
    This class manages trajectory buffer, provides real-time visualization,
    and implements smoothing algorithms for noise reduction.
    """
    
    def __init__(self, 
                 max_points: int = 1000,
                 smoothing_window: int = 5,
                 min_distance_threshold: float = 5.0):
        """
        Initialize the TrajectoryTracker.
        
        Args:
            max_points: Maximum number of points to store in trajectory buffer
            smoothing_window: Window size for trajectory smoothing
            min_distance_threshold: Minimum distance between points to reduce noise
        """
        self.max_points = max_points
        self.smoothing_window = smoothing_window
        self.min_distance_threshold = min_distance_threshold
        
        # Trajectory buffer to store points
        self.trajectory_points: List[TrajectoryPoint] = []
        
        # Visualization settings
        self.line_color = (0, 255, 255)  # Yellow color for trajectory
        self.line_thickness = 3
        self.point_radius = 4
        self.point_color = (0, 0, 255)  # Red color for points
        
        # Smoothing parameters
        self.sigma = 1.0  # Gaussian smoothing parameter
        
    def add_point(self, x: int, y: int) -> bool:
        """
        Add a new point to the trajectory buffer with noise filtering.
        
        Args:
            x: X coordinate of the point
            y: Y coordinate of the point
            
        Returns:
            True if point was added, False if filtered out due to noise
        """
        current_time = time.time()
        
        # Validate point coordinates
        if x < 0 or y < 0 or x > 2000 or y > 2000:  # Reasonable bounds
            return False
        
        # Apply distance-based noise filtering
        if self._should_add_point(x, y):
            # Create new trajectory point
            new_point = TrajectoryPoint(x, y, current_time)
            
            # Add to trajectory buffer
            self.trajectory_points.append(new_point)
            
            # Maintain buffer size limit
            if len(self.trajectory_points) > self.max_points:
                self.trajectory_points.pop(0)
                
            return True
        
        return False
    
    def _should_add_point(self, x: int, y: int) -> bool:
        """
        Determine if a point should be added based on distance threshold.
        
        Args:
            x: X coordinate of the candidate point
            y: Y coordinate of the candidate point
            
        Returns:
            True if point should be added, False otherwise
        """
        if not self.trajectory_points:
            return True
            
        # Get the last point
        last_point = self.trajectory_points[-1]
        
        # Calculate distance from last point
        distance = np.sqrt((x - last_point.x)**2 + (y - last_point.y)**2)
        
        # Only add if distance exceeds threshold
        return distance >= self.min_distance_threshold
    
    def get_trajectory(self) -> List[Tuple[int, int]]:
        """
        Get the current trajectory as a list of coordinate tuples.
        
        Returns:
            List of (x, y) coordinate tuples
        """
        return [(point.x, point.y) for point in self.trajectory_points]
    
    def get_trajectory_points(self) -> List[TrajectoryPoint]:
        """
        Get the current trajectory points with timestamps.
        
        Returns:
            List of TrajectoryPoint objects
        """
        return self.trajectory_points.copy()
    
    def clear_trajectory(self) -> None:
        """Clear the trajectory buffer."""
        self.trajectory_points.clear()
    
    def get_trajectory_length(self) -> int:
        """
        Get the number of points in the current trajectory.
        
        Returns:
            Number of points in trajectory
        """
        return len(self.trajectory_points)
    
    def is_empty(self) -> bool:
        """
        Check if trajectory is empty.
        
        Returns:
            True if trajectory has no points, False otherwise
        """
        return len(self.trajectory_points) == 0    

    def draw_trajectory(self, frame: np.ndarray) -> np.ndarray:
        """
        Draw the trajectory on the camera feed for real-time visualization.
        Optimized for performance.
        
        Args:
            frame: Input video frame
            
        Returns:
            Frame with trajectory overlay
        """
        if len(self.trajectory_points) < 2:
            return frame
            
        # Create a copy of the frame to avoid modifying the original
        annotated_frame = frame.copy()
        
        # Get trajectory coordinates (cached for performance)
        trajectory = [(point.x, point.y) for point in self.trajectory_points]
        
        # Draw trajectory lines (optimized loop)
        if len(trajectory) > 1:
            # Use polylines for better performance with many points
            pts = np.array(trajectory, np.int32)
            cv2.polylines(annotated_frame, [pts], False, self.line_color, self.line_thickness)
        
        # Draw only key points for performance (every 3rd point)
        step = max(1, len(trajectory) // 20)  # Limit to ~20 points max
        for i in range(0, len(trajectory), step):
            point = trajectory[i]
            cv2.circle(annotated_frame, point, self.point_radius, self.point_color, -1)
        
        # Draw start and end points
        if trajectory:
            start_point = trajectory[0]
            end_point = trajectory[-1]
            
            # Start point (green)
            cv2.circle(annotated_frame, start_point, self.point_radius + 2, (0, 255, 0), -1)
            
            # End point (blue)
            cv2.circle(annotated_frame, end_point, self.point_radius + 2, (255, 0, 0), -1)
        
        # Simplified info display for performance
        if len(trajectory) > 0:
            info_text = f"{len(trajectory)}"
            cv2.putText(annotated_frame, info_text, (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        return annotated_frame
    
    def get_smoothed_trajectory(self, sigma: Optional[float] = None) -> List[Tuple[int, int]]:
        """
        Get smoothed trajectory using Gaussian filtering for noise reduction.
        
        Args:
            sigma: Gaussian smoothing parameter (uses default if None)
            
        Returns:
            List of smoothed (x, y) coordinate tuples
        """
        if len(self.trajectory_points) < 3:
            return self.get_trajectory()
        
        # Use provided sigma or default
        smoothing_sigma = sigma if sigma is not None else self.sigma
        
        # Extract x and y coordinates
        x_coords = np.array([point.x for point in self.trajectory_points], dtype=float)
        y_coords = np.array([point.y for point in self.trajectory_points], dtype=float)
        
        # Apply Gaussian smoothing
        smoothed_x = gaussian_filter1d(x_coords, sigma=smoothing_sigma)
        smoothed_y = gaussian_filter1d(y_coords, sigma=smoothing_sigma)
        
        # Convert back to integer coordinates
        smoothed_trajectory = [
            (int(x), int(y)) for x, y in zip(smoothed_x, smoothed_y)
        ]
        
        return smoothed_trajectory
    
    def apply_trajectory_smoothing(self, sigma: Optional[float] = None) -> None:
        """
        Apply smoothing to the current trajectory in-place.
        
        Args:
            sigma: Gaussian smoothing parameter (uses default if None)
        """
        if len(self.trajectory_points) < 3:
            return
        
        smoothed_coords = self.get_smoothed_trajectory(sigma)
        
        # Update trajectory points with smoothed coordinates
        for i, (x, y) in enumerate(smoothed_coords):
            self.trajectory_points[i].x = x
            self.trajectory_points[i].y = y
    
    def get_trajectory_bounds(self) -> Optional[Tuple[int, int, int, int]]:
        """
        Get bounding box of the trajectory.
        
        Returns:
            Tuple of (min_x, min_y, max_x, max_y) or None if empty
        """
        if not self.trajectory_points:
            return None
        
        x_coords = [point.x for point in self.trajectory_points]
        y_coords = [point.y for point in self.trajectory_points]
        
        return (min(x_coords), min(y_coords), max(x_coords), max(y_coords))
    
    def get_trajectory_duration(self) -> float:
        """
        Get the duration of the trajectory in seconds.
        
        Returns:
            Duration in seconds, 0.0 if less than 2 points
        """
        if len(self.trajectory_points) < 2:
            return 0.0
        
        start_time = self.trajectory_points[0].timestamp
        end_time = self.trajectory_points[-1].timestamp
        
        return end_time - start_time
    
    def remove_noise_by_velocity(self, max_velocity: float = 100.0) -> None:
        """
        Remove noise points based on velocity threshold.
        
        Args:
            max_velocity: Maximum allowed velocity in pixels per second
        """
        if len(self.trajectory_points) < 3:
            return
        
        filtered_points = [self.trajectory_points[0]]  # Keep first point
        
        for i in range(1, len(self.trajectory_points) - 1):
            current_point = self.trajectory_points[i]
            prev_point = self.trajectory_points[i - 1]
            
            # Calculate velocity
            time_diff = current_point.timestamp - prev_point.timestamp
            if time_diff > 0:
                distance = np.sqrt(
                    (current_point.x - prev_point.x)**2 + 
                    (current_point.y - prev_point.y)**2
                )
                velocity = distance / time_diff
                
                # Keep point if velocity is reasonable
                if velocity <= max_velocity:
                    filtered_points.append(current_point)
        
        # Keep last point
        if len(self.trajectory_points) > 1:
            filtered_points.append(self.trajectory_points[-1])
        
        self.trajectory_points = filtered_points
    
    def set_visualization_style(self, 
                              line_color: Tuple[int, int, int] = None,
                              line_thickness: int = None,
                              point_color: Tuple[int, int, int] = None,
                              point_radius: int = None) -> None:
        """
        Customize visualization style parameters.
        
        Args:
            line_color: RGB color tuple for trajectory lines
            line_thickness: Thickness of trajectory lines
            point_color: RGB color tuple for trajectory points
            point_radius: Radius of trajectory points
        """
        if line_color is not None:
            self.line_color = line_color
        if line_thickness is not None:
            self.line_thickness = line_thickness
        if point_color is not None:
            self.point_color = point_color
        if point_radius is not None:
            self.point_radius = point_radius
    
    def get_trajectory_statistics(self) -> dict:
        """
        Get comprehensive statistics about the current trajectory.
        
        Returns:
            Dictionary containing trajectory statistics
        """
        if not self.trajectory_points:
            return {
                'point_count': 0,
                'duration': 0.0,
                'total_distance': 0.0,
                'average_velocity': 0.0,
                'bounds': None
            }
        
        # Calculate total distance
        total_distance = 0.0
        for i in range(1, len(self.trajectory_points)):
            curr = self.trajectory_points[i]
            prev = self.trajectory_points[i-1]
            distance = np.sqrt((curr.x - prev.x)**2 + (curr.y - prev.y)**2)
            total_distance += distance
        
        duration = self.get_trajectory_duration()
        average_velocity = total_distance / duration if duration > 0 else 0.0
        
        return {
            'point_count': len(self.trajectory_points),
            'duration': duration,
            'total_distance': total_distance,
            'average_velocity': average_velocity,
            'bounds': self.get_trajectory_bounds()
        }