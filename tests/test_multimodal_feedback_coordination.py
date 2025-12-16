"""
Test multi-modal feedback coordination for the Air Alphabet Recognition System.

This module tests:
- Audio-visual synchronization timing
- Fallback mechanisms for audio failures
- Requirements 5.3 and 5.4 compliance
"""

import sys
import os
import unittest
import time
import threading
from unittest.mock import Mock, patch, MagicMock
from typing import Dict, Any, Optional

# Add src directory to Python path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))


class TestMultiModalFeedbackCoordination(unittest.TestCase):
    """Test multi-modal feedback coordination functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        try:
            from feedback.feedback_system import FeedbackSystem
            from feedback.audio_feedback import AudioFeedbackSystem, SynchronizedFeedbackSystem
            
            self.FeedbackSystem = FeedbackSystem
            self.AudioFeedbackSystem = AudioFeedbackSystem
            self.SynchronizedFeedbackSystem = SynchronizedFeedbackSystem
            self.available = True
            
            # Create test instances
            self.visual_feedback = FeedbackSystem(display_duration=2.0)
            self.audio_feedback = AudioFeedbackSystem(enable_audio=True)
            self.sync_system = SynchronizedFeedbackSystem(
                visual_feedback_system=self.visual_feedback,
                audio_feedback_system=self.audio_feedback,
                sync_delay=0.1
            )
            
        except ImportError as e:
            self.available = False
            self.skipTest(f"Feedback systems not available: {e}")
    
    def test_audio_visual_synchronization_timing(self):
        """Test audio-visual synchronization timing (Requirement 5.3)."""
        if not self.available:
            self.skipTest("Feedback systems not available")
        
        # Test data
        test_letter = 'A'
        test_confidence = 0.85
        
        # Track timing
        timing_results = []
        
        def timing_callback(success: bool, delay: float):
            timing_results.append({
                'success': success,
                'delay': delay,
                'timestamp': time.time()
            })
        
        # Provide synchronized feedback
        start_time = time.time()
        
        result = self.sync_system.provide_synchronized_feedback(
            predicted_letter=test_letter,
            confidence_score=test_confidence
        )
        
        end_time = time.time()
        total_time = end_time - start_time
        
        # Verify synchronization result
        self.assertIsInstance(result, dict)
        self.assertEqual(result['letter'], test_letter)
        self.assertEqual(result['confidence'], test_confidence)
        self.assertIn('visual_success', result)
        self.assertIn('audio_queued', result)
        self.assertIn('sync_successful', result)
        
        # Visual feedback should be immediate
        self.assertTrue(result['visual_success'])
        
        # Audio should be queued (even if not processed yet)
        if self.audio_feedback.audio_available:
            self.assertTrue(result.get('audio_queued', False))
        
        # Total synchronization time should be reasonable (< 1 second)
        self.assertLess(total_time, 1.0, "Synchronization should complete quickly")
        
        # Verify sync delay is applied
        self.assertGreaterEqual(total_time, self.sync_system.sync_delay * 0.8)
    
    def test_synchronization_with_multiple_predictions(self):
        """Test synchronization with rapid multiple predictions."""
        if not self.available:
            self.skipTest("Feedback systems not available")
        
        test_letters = ['A', 'B', 'C', 'D', 'E']
        results = []
        
        # Send multiple predictions rapidly
        for letter in test_letters:
            result = self.sync_system.provide_synchronized_feedback(
                predicted_letter=letter,
                confidence_score=0.8
            )
            results.append(result)
            time.sleep(0.05)  # Small delay between predictions
        
        # Verify all predictions were processed
        self.assertEqual(len(results), len(test_letters))
        
        # Verify each result
        for i, result in enumerate(results):
            self.assertEqual(result['letter'], test_letters[i])
            self.assertTrue(result['visual_success'])
            self.assertIn('sync_successful', result)
    
    def test_audio_failure_fallback_mechanism(self):
        """Test fallback mechanisms for audio failures (Requirement 5.4)."""
        if not self.available:
            self.skipTest("Feedback systems not available")
        
        # Test 1: Audio system disabled
        self.audio_feedback.enable_audio_output(False)
        
        result = self.sync_system.provide_synchronized_feedback(
            predicted_letter='X',
            confidence_score=0.9
        )
        
        # Visual should still work
        self.assertTrue(result['visual_success'])
        
        # Audio should fail gracefully
        self.assertFalse(result.get('audio_queued', True))
        
        # System should still report success (fallback working)
        self.assertTrue(result['sync_successful'])
        
        # Re-enable audio for next tests
        self.audio_feedback.enable_audio_output(True)
    
    def test_audio_system_unavailable_fallback(self):
        """Test fallback when audio system is completely unavailable."""
        if not self.available:
            self.skipTest("Feedback systems not available")
        
        # Create sync system with mock audio that always fails
        mock_audio = Mock()
        mock_audio.enable_audio = False
        mock_audio.audio_available = False
        mock_audio.speak_prediction_result.return_value = False
        
        fallback_sync = self.SynchronizedFeedbackSystem(
            visual_feedback_system=self.visual_feedback,
            audio_feedback_system=mock_audio,
            sync_delay=0.05
        )
        
        result = fallback_sync.provide_synchronized_feedback(
            predicted_letter='Y',
            confidence_score=0.75
        )
        
        # Visual should work
        self.assertTrue(result['visual_success'])
        
        # Audio should fail but system continues
        self.assertFalse(result.get('audio_queued', True))
        
        # Fallback should be successful (visual works)
        self.assertTrue(result['sync_successful'])
    
    def test_visual_system_failure_handling(self):
        """Test handling when visual system fails."""
        if not self.available:
            self.skipTest("Feedback systems not available")
        
        # Create mock visual system that fails
        mock_visual = Mock()
        mock_visual.display_prediction_result.side_effect = Exception("Visual system error")
        
        error_sync = self.SynchronizedFeedbackSystem(
            visual_feedback_system=mock_visual,
            audio_feedback_system=self.audio_feedback,
            sync_delay=0.05
        )
        
        result = error_sync.provide_synchronized_feedback(
            predicted_letter='Z',
            confidence_score=0.6
        )
        
        # Visual should fail
        self.assertFalse(result['visual_success'])
        self.assertIn('visual_error', result)
        
        # Audio might still work
        if self.audio_feedback.audio_available:
            self.assertTrue(result.get('audio_queued', False))
        
        # Overall sync should fail if visual fails
        self.assertFalse(result['sync_successful'])
    
    def test_synchronization_timing_precision(self):
        """Test precision of synchronization timing."""
        if not self.available:
            self.skipTest("Feedback systems not available")
        
        # Test with different sync delays
        test_delays = [0.0, 0.05, 0.1, 0.2]
        timing_results = []
        
        for delay in test_delays:
            sync_system = self.SynchronizedFeedbackSystem(
                visual_feedback_system=self.visual_feedback,
                audio_feedback_system=self.audio_feedback,
                sync_delay=delay
            )
            
            start_time = time.time()
            
            result = sync_system.provide_synchronized_feedback(
                predicted_letter='T',
                confidence_score=0.8
            )
            
            end_time = time.time()
            actual_delay = end_time - start_time
            
            timing_results.append({
                'expected_delay': delay,
                'actual_delay': actual_delay,
                'result': result
            })
        
        # Verify timing precision
        for timing in timing_results:
            expected = timing['expected_delay']
            actual = timing['actual_delay']
            
            # Actual delay should be at least the expected delay
            self.assertGreaterEqual(actual, expected * 0.8, 
                                  f"Actual delay {actual:.3f}s should be >= expected {expected:.3f}s")
            
            # But not too much longer (within reasonable bounds)
            self.assertLess(actual, expected + 0.5, 
                          f"Actual delay {actual:.3f}s should be < {expected + 0.5:.3f}s")
    
    def test_concurrent_feedback_requests(self):
        """Test handling of concurrent feedback requests."""
        if not self.available:
            self.skipTest("Feedback systems not available")
        
        results = []
        threads = []
        
        def feedback_worker(letter: str, confidence: float):
            result = self.sync_system.provide_synchronized_feedback(
                predicted_letter=letter,
                confidence_score=confidence
            )
            results.append(result)
        
        # Create multiple concurrent requests
        test_data = [
            ('A', 0.9),
            ('B', 0.8),
            ('C', 0.7),
            ('D', 0.85),
            ('E', 0.95)
        ]
        
        # Start threads
        for letter, confidence in test_data:
            thread = threading.Thread(target=feedback_worker, args=(letter, confidence))
            threads.append(thread)
            thread.start()
        
        # Wait for all threads to complete
        for thread in threads:
            thread.join(timeout=5.0)
        
        # Verify all requests were processed
        self.assertEqual(len(results), len(test_data))
        
        # Verify each result is valid
        for result in results:
            self.assertIn('letter', result)
            self.assertIn('confidence', result)
            self.assertIn('visual_success', result)
            self.assertIn('sync_successful', result)
    
    def test_synchronization_statistics_tracking(self):
        """Test that synchronization statistics are properly tracked."""
        if not self.available:
            self.skipTest("Feedback systems not available")
        
        # Get initial statistics
        initial_stats = self.sync_system.get_synchronization_statistics()
        initial_total = initial_stats['total_synchronized_outputs']
        
        # Perform several synchronized feedback operations
        test_operations = [
            ('A', 0.9),
            ('B', 0.8),
            ('C', 0.7)
        ]
        
        for letter, confidence in test_operations:
            self.sync_system.provide_synchronized_feedback(
                predicted_letter=letter,
                confidence_score=confidence
            )
        
        # Get updated statistics
        final_stats = self.sync_system.get_synchronization_statistics()
        
        # Verify statistics were updated
        self.assertEqual(
            final_stats['total_synchronized_outputs'],
            initial_total + len(test_operations)
        )
        
        # Verify statistics structure
        required_stats = [
            'total_synchronized_outputs',
            'successful_synchronizations',
            'audio_failures',
            'visual_failures',
            'sync_success_rate',
            'audio_failure_rate',
            'visual_failure_rate'
        ]
        
        for stat in required_stats:
            self.assertIn(stat, final_stats)
    
    def test_requirements_compliance(self):
        """Test compliance with requirements 5.3 and 5.4."""
        if not self.available:
            self.skipTest("Feedback systems not available")
        
        # Requirement 5.3: Audio-visual synchronization timing
        sync_result = self.sync_system.provide_synchronized_feedback(
            predicted_letter='R',
            confidence_score=0.88
        )
        
        # Should have visual and audio coordination
        self.assertTrue(sync_result['visual_success'])
        self.assertIn('audio_queued', sync_result)
        
        # Requirement 5.4: Fallback mechanisms for audio failures
        # Test with audio disabled
        self.audio_feedback.enable_audio_output(False)
        
        fallback_result = self.sync_system.provide_synchronized_feedback(
            predicted_letter='S',
            confidence_score=0.92
        )
        
        # Visual should still work (fallback)
        self.assertTrue(fallback_result['visual_success'])
        
        # System should handle audio failure gracefully
        self.assertTrue(fallback_result['sync_successful'])
        
        # Re-enable audio
        self.audio_feedback.enable_audio_output(True)


def run_multimodal_feedback_tests():
    """Run multi-modal feedback coordination tests."""
    print("🎭 Testing Multi-Modal Feedback Coordination")
    print("=" * 50)
    
    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add test class
    suite.addTests(loader.loadTestsFromTestCase(TestMultiModalFeedbackCoordination))
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # Print summary
    print("\n" + "=" * 50)
    if result.wasSuccessful():
        print("✅ All multi-modal feedback coordination tests passed!")
        print("Requirements 5.3 and 5.4 are satisfied:")
        print("  ✅ Audio-visual synchronization timing validated")
        print("  ✅ Fallback mechanisms for audio failures tested")
    else:
        print("⚠️  Some multi-modal feedback tests had issues.")
        print("Check the feedback system implementations.")
    
    return result.wasSuccessful()


if __name__ == "__main__":
    run_multimodal_feedback_tests()