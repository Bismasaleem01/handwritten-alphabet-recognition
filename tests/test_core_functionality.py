"""
Clean and simple unit tests for hand detection and trajectory tracking.
Tests core functionality without heavy dependencies.
"""

import sys
import os
import unittest
import time

# Add src directory to Python path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))


class TestTrajectoryTrackerCore(unittest.TestCase):
    """Test core TrajectoryTracker functionality without dependencies."""
    
    def setUp(self):
        """Set up test fixtures."""
        try:
            from modules.trajectory_tracker import TrajectoryTracker, TrajectoryPoint
            self.TrajectoryTracker = TrajectoryTracker
            self.TrajectoryPoint = TrajectoryPoint
            self.tracker = TrajectoryTracker(max_points=100, min_distance_threshold=2.0)
            self.available = True
        except ImportError:
            self.available = False
    
    def test_tracker_initialization(self):
        """Test TrajectoryTracker initialization."""
        if not self.available:
            self.skipTest("TrajectoryTracker not available")
        
        tracker = self.TrajectoryTracker(
            max_points=500,
            smoothing_window=3,
            min_distance_threshold=1.0
        )
        
        self.assertEqual(tracker.max_points, 500)
        self.assertEqual(tracker.smoothing_window, 3)
        self.assertEqual(tracker.min_distance_threshold, 1.0)
        self.assertTrue(tracker.is_empty())
    
    def test_point_addition_and_filtering(self):
        """Test adding points with distance filtering."""
        if not self.available:
            self.skipTest("TrajectoryTracker not available")
        
        # Add first point
        result = self.tracker.add_point(10, 20)
        self.assertTrue(result)
        self.assertEqual(self.tracker.get_trajectory_length(), 1)
        
        # Add point within threshold (should be filtered)
        result = self.tracker.add_point(11, 21)
        self.assertFalse(result)
        self.assertEqual(self.tracker.get_trajectory_length(), 1)
        
        # Add point beyond threshold
        result = self.tracker.add_point(15, 25)
        self.assertTrue(result)
        self.assertEqual(self.tracker.get_trajectory_length(), 2)
    
    def test_buffer_management(self):
        """Test trajectory buffer size limits."""
        if not self.available:
            self.skipTest("TrajectoryTracker not available")
        
        # Create tracker with small buffer
        small_tracker = self.TrajectoryTracker(max_points=3)
        
        # Add more points than buffer size
        for i in range(5):
            small_tracker.add_point(i * 10, i * 10)
        
        # Should only keep last 3 points
        self.assertEqual(small_tracker.get_trajectory_length(), 3)
    
    def test_trajectory_operations(self):
        """Test basic trajectory operations."""
        if not self.available:
            self.skipTest("TrajectoryTracker not available")
        
        test_points = [(10, 20), (15, 25), (20, 30), (25, 35)]
        
        # Add points
        for x, y in test_points:
            self.tracker.add_point(x, y)
        
        # Test trajectory retrieval
        trajectory = self.tracker.get_trajectory()
        self.assertEqual(len(trajectory), len(test_points))
        
        # Test bounds calculation
        bounds = self.tracker.get_trajectory_bounds()
        self.assertEqual(bounds, (10, 20, 25, 35))
        
        # Test clearing
        self.tracker.clear_trajectory()
        self.assertTrue(self.tracker.is_empty())
    
    def test_trajectory_point(self):
        """Test TrajectoryPoint functionality."""
        if not self.available:
            self.skipTest("TrajectoryPoint not available")
        
        timestamp = time.time()
        point = self.TrajectoryPoint(x=100, y=200, timestamp=timestamp)
        
        self.assertEqual(point.x, 100)
        self.assertEqual(point.y, 200)
        self.assertEqual(point.timestamp, timestamp)


class TestHandDetectorCore(unittest.TestCase):
    """Test core HandDetector functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        try:
            from hand_detector import HandDetector
            self.HandDetector = HandDetector
            self.available = True
        except ImportError:
            self.available = False
    
    def test_class_structure(self):
        """Test HandDetector class structure."""
        # Read the source file to validate structure
        try:
            with open('src/hand_detector.py', 'r') as f:
                content = f.read()
        except FileNotFoundError:
            self.skipTest("HandDetector source file not found")
        
        # Check for required class and methods
        self.assertIn('class HandDetector:', content)
        self.assertIn('def detect_hands(', content)
        self.assertIn('def get_fingertip_position(', content)
        self.assertIn('def is_hand_present(', content)
        self.assertIn('def draw_landmarks(', content)
        self.assertIn('def get_hand_info(', content)
        
        # Check for MediaPipe integration
        self.assertIn('import mediapipe as mp', content)
        self.assertIn('INDEX_FINGER_TIP = 8', content)
    
    def test_detector_initialization(self):
        """Test HandDetector can be initialized."""
        if not self.available:
            self.skipTest("HandDetector not available")
        
        try:
            detector = self.HandDetector()
            self.assertIsNotNone(detector)
            self.assertEqual(detector.INDEX_FINGER_TIP, 8)
        except Exception as e:
            # If MediaPipe not available, just check class exists
            self.assertIn("mediapipe", str(e).lower())


class TestIntegrationReadiness(unittest.TestCase):
    """Test that components are ready for integration."""
    
    def test_module_imports(self):
        """Test that all modules can be imported."""
        # Test TrajectoryTracker import
        try:
            from modules.trajectory_tracker import TrajectoryTracker, TrajectoryPoint
            trajectory_available = True
        except ImportError:
            trajectory_available = False
        
        # Test HandDetector import
        try:
            from hand_detector import HandDetector
            hand_detector_available = True
        except ImportError:
            hand_detector_available = False
        
        # At least the classes should be importable
        self.assertTrue(trajectory_available, "TrajectoryTracker should be importable")
        self.assertTrue(hand_detector_available, "HandDetector should be importable")
    
    def test_requirements_file(self):
        """Test that requirements.txt includes necessary dependencies."""
        try:
            with open('requirements.txt', 'r') as f:
                requirements = f.read()
        except FileNotFoundError:
            self.skipTest("requirements.txt not found")
        
        # Check for essential dependencies
        self.assertIn('opencv-python', requirements)
        self.assertIn('mediapipe', requirements)
        self.assertIn('numpy', requirements)
        self.assertIn('scipy', requirements)


def run_core_tests():
    """Run core functionality tests."""
    print("🧪 Running Core Functionality Tests")
    print("=" * 40)
    
    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add test classes
    suite.addTests(loader.loadTestsFromTestCase(TestTrajectoryTrackerCore))
    suite.addTests(loader.loadTestsFromTestCase(TestHandDetectorCore))
    suite.addTests(loader.loadTestsFromTestCase(TestIntegrationReadiness))
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # Print summary
    print("\n" + "=" * 40)
    if result.wasSuccessful():
        print("✅ All core tests passed!")
        print("Hand detection and trajectory tracking are ready.")
    else:
        print("⚠️  Some tests had issues.")
        print("Check dependencies: pip install -r requirements.txt")
    
    return result.wasSuccessful()


if __name__ == "__main__":
    run_core_tests()