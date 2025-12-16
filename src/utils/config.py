import os
from dataclasses import dataclass
from typing import Tuple

@dataclass
class CameraConfig:
    """Camera and video processing configuration"""
    min_fps: int = 15
    resolution: Tuple[int, int] = (640, 480)
    camera_index: int = 0

@dataclass
class ModelConfig:
    """CNN model configuration"""
    image_size: Tuple[int, int] = (64, 64)
    num_classes: int = 52  # A-Z, a-z
    batch_size: int = 32
    epochs: int = 50
    learning_rate: float = 0.001
    validation_split: float = 0.2
    target_accuracy: float = 0.85

@dataclass
class TrajectoryConfig:
    """Trajectory tracking configuration"""
    max_points: int = 1000
    smoothing_factor: float = 0.1
    min_trajectory_length: int = 10

@dataclass
class AudioConfig:
    """Audio feedback configuration"""
    enabled: bool = True
    volume: float = 0.8
    speech_rate: int = 150

@dataclass
class SystemConfig:
    """Main system configuration"""
    # File paths
    model_save_path: str = "models/alphabet_classifier.h5"
    data_path: str = "data/"
    logs_path: str = "logs/"
    
    def __post_init__(self):
        self.camera = CameraConfig()
        self.model = ModelConfig()
        self.trajectory = TrajectoryConfig()
        self.audio = AudioConfig()

# Global configuration instance
config = SystemConfig()