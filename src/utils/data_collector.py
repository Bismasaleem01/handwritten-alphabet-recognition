"""
Data collection utility for air alphabet recognition training.
Collects trajectory data and converts to CNN-ready training samples.
"""

import cv2
import numpy as np
import os
import json
import time
from typing import List, Tuple, Dict
from datetime import datetime

# Add src to path for imports
import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from hand_detector import HandDetector
from modules.trajectory_tracker import TrajectoryTracker
from modules.image_preprocessor import ImagePreprocessor


class DataCollector:
    """
    Collects air-writing trajectory data for training the CNN model.
    
    This class provides an interface to record air-written letters,
    label them, and save them in a format suitable for CNN training.
    """
    
    def __init__(self, data_dir: str = "data/training"):
        """
        Initialize the DataCollector.
        
        Args:
            data_dir: Directory to save collected training data
        """
        self.data_dir = data_dir
        self.setup_directories()
        
        # Initialize components
        self.hand_detector = HandDetector()
        self.trajectory_tracker = TrajectoryTracker(max_points=500)
        self.image_preprocessor = ImagePreprocessor(target_size=(64, 64))
        
        # Collection state
        self.current_letter = None
        self.recording = False
        self.samples_collected = {}
        
        # Load existing collection stats
        self.load_collection_stats()
    
    def setup_directories(self):
        """Create necessary directories for data collection."""
        os.makedirs(self.data_dir, exist_ok=True)
        os.makedirs(os.path.join(self.data_dir, "images"), exist_ok=True)
        os.makedirs(os.path.join(self.data_dir, "trajectories"), exist_ok=True)
        os.makedirs(os.path.join(self.data_dir, "metadata"), exist_ok=True)
    
    def load_collection_stats(self):
        """Load existing collection statistics."""
        stats_file = os.path.join(self.data_dir, "collection_stats.json")
        if os.path.exists(stats_file):
            with open(stats_file, 'r') as f:
                self.samples_collected = json.load(f)
        else:
            # Initialize with all letters
            import string
            all_letters = list(string.ascii_uppercase) + list(string.ascii_lowercase)
            self.samples_collected = {letter: 0 for letter in all_letters}
    
    def save_collection_stats(self):
        """Save collection statistics."""
        stats_file = os.path.join(self.data_dir, "collection_stats.json")
        with open(stats_file, 'w') as f:
            json.dump(self.samples_collected, f, indent=2)
    
    def get_collection_progress(self) -> Dict[str, int]:
        """
        Get current collection progress.
        
        Returns:
            Dictionary with letter counts
        """
        return self.samples_collected.copy()
    
    def get_next_letter_to_collect(self, target_per_letter: int = 1000) -> str:
        """
        Get the next letter that needs more samples.
        
        Args:
            target_per_letter: Target number of samples per letter
            
        Returns:
            Letter that needs more samples, or None if all complete
        """
        for letter, count in self.samples_collected.items():
            if count < target_per_letter:
                return letter
        return None
    
    def start_collection_session(self, letter: str):
        """
        Start collecting samples for a specific letter.
        
        Args:
            letter: The letter to collect (A-Z, a-z)
        """
        if letter not in self.samples_collected:
            raise ValueError(f"Invalid letter: {letter}")
        
        self.current_letter = letter
        print(f"Starting collection for letter '{letter}'")
        print(f"Current count: {self.samples_collected[letter]}")
        print("Instructions:")
        print("- Draw the letter in the air with your index finger")
        print("- Press SPACE to start recording")
        print("- Press SPACE again to stop and save")
        print("- Press 'n' to discard current recording")
        print("- Press 'q' to quit collection")
    
    def collect_interactive(self, target_per_letter: int = 100):
        """
        Interactive data collection with camera.
        
        Args:
            target_per_letter: Target samples per letter
        """
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Error: Could not open camera")
            return
        
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        # Get next letter to collect
        next_letter = self.get_next_letter_to_collect(target_per_letter)
        if next_letter is None:
            print("🎉 Collection complete! All letters have enough samples.")
            return
        
        self.start_collection_session(next_letter)
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Flip frame for mirror effect
            frame = cv2.flip(frame, 1)
            
            # Get hand info
            hand_info = self.hand_detector.get_hand_info(frame)
            display_frame = hand_info['frame_with_landmarks']
            
            # Add trajectory to display if recording
            if self.recording and hand_info['hand_detected']:
                fingertip_pos = hand_info['fingertip_position']
                if fingertip_pos:
                    self.trajectory_tracker.add_point(*fingertip_pos)
            
            # Draw trajectory
            display_frame = self.trajectory_tracker.draw_trajectory(display_frame)
            
            # Add UI elements
            self._add_ui_elements(display_frame)
            
            # Show frame
            cv2.imshow('Data Collection', display_frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord(' '):  # Space to start/stop recording
                if not self.recording:
                    self._start_recording()
                else:
                    self._stop_and_save_recording()
            elif key == ord('n'):  # Discard current recording
                self._discard_recording()
            elif key == ord('q'):  # Quit
                break
            elif key == ord('s'):  # Skip to next letter
                next_letter = self.get_next_letter_to_collect(target_per_letter)
                if next_letter:
                    self.start_collection_session(next_letter)
                else:
                    print("🎉 All letters complete!")
                    break
        
        cap.release()
        cv2.destroyAllWindows()
        self.save_collection_stats()
    
    def _add_ui_elements(self, frame):
        """Add UI elements to the display frame."""
        # Current letter and count
        text = f"Letter: {self.current_letter} | Count: {self.samples_collected[self.current_letter]}"
        cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Recording status
        status = "RECORDING" if self.recording else "Press SPACE to record"
        color = (0, 0, 255) if self.recording else (255, 255, 255)
        cv2.putText(frame, status, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        # Trajectory points
        points = self.trajectory_tracker.get_trajectory_length()
        cv2.putText(frame, f"Points: {points}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Controls
        controls = "SPACE: Record | N: Discard | S: Skip letter | Q: Quit"
        cv2.putText(frame, controls, (10, frame.shape[0] - 20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
    
    def _start_recording(self):
        """Start recording a trajectory."""
        self.recording = True
        self.trajectory_tracker.clear_trajectory()
        print(f"🔴 Recording letter '{self.current_letter}'...")
    
    def _stop_and_save_recording(self):
        """Stop recording and save the trajectory."""
        if not self.recording:
            return
        
        self.recording = False
        trajectory = self.trajectory_tracker.get_trajectory()
        
        if len(trajectory) < 5:
            print("❌ Trajectory too short. Try again.")
            return
        
        # Save the sample
        success = self._save_sample(trajectory, self.current_letter)
        
        if success:
            self.samples_collected[self.current_letter] += 1
            print(f"✅ Saved sample #{self.samples_collected[self.current_letter]} for '{self.current_letter}'")
        else:
            print("❌ Failed to save sample")
        
        self.trajectory_tracker.clear_trajectory()
    
    def _discard_recording(self):
        """Discard current recording."""
        if self.recording:
            self.recording = False
            self.trajectory_tracker.clear_trajectory()
            print("🗑️  Recording discarded")
    
    def _save_sample(self, trajectory: List[Tuple[int, int]], letter: str) -> bool:
        """
        Save a trajectory sample to disk.
        
        Args:
            trajectory: List of (x, y) points
            letter: The letter label
            
        Returns:
            True if saved successfully
        """
        try:
            # Generate unique filename
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            filename = f"{letter}_{timestamp}"
            
            # Convert trajectory to image
            image = self.image_preprocessor.preprocess_trajectory_enhanced(
                trajectory, apply_enhancement=True
            )
            
            if image is None:
                return False
            
            # Save image
            image_path = os.path.join(self.data_dir, "images", f"{filename}.png")
            image_uint8 = (image * 255).astype(np.uint8)
            cv2.imwrite(image_path, image_uint8)
            
            # Save trajectory data
            trajectory_path = os.path.join(self.data_dir, "trajectories", f"{filename}.json")
            trajectory_data = {
                'letter': letter,
                'trajectory': trajectory,
                'timestamp': timestamp,
                'image_path': image_path
            }
            
            with open(trajectory_path, 'w') as f:
                json.dump(trajectory_data, f, indent=2)
            
            return True
            
        except Exception as e:
            print(f"Error saving sample: {e}")
            return False
    
    def generate_training_dataset(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate training dataset from collected samples.
        
        Returns:
            Tuple of (images, labels) arrays
        """
        images = []
        labels = []
        
        # Load all image files
        images_dir = os.path.join(self.data_dir, "images")
        
        for filename in os.listdir(images_dir):
            if filename.endswith('.png'):
                # Extract letter from filename
                letter = filename.split('_')[0]
                
                # Load image
                image_path = os.path.join(images_dir, filename)
                image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
                
                if image is not None:
                    # Normalize image
                    image = image.astype(np.float32) / 255.0
                    images.append(image)
                    labels.append(letter)
        
        return np.array(images), np.array(labels)


def main():
    """Demo data collection interface."""
    print("🎯 Air Alphabet Data Collection")
    print("=" * 35)
    
    collector = DataCollector()
    
    # Show current progress
    progress = collector.get_collection_progress()
    total_samples = sum(progress.values())
    
    print(f"Current collection status:")
    print(f"Total samples collected: {total_samples}")
    
    # Show letters that need more samples
    needed = [(letter, count) for letter, count in progress.items() if count < 100]
    if needed:
        print(f"Letters needing samples: {len(needed)}")
        for letter, count in needed[:10]:  # Show first 10
            print(f"  {letter}: {count}/100")
    
    print("\nStarting interactive collection...")
    collector.collect_interactive(target_per_letter=100)


if __name__ == "__main__":
    main()