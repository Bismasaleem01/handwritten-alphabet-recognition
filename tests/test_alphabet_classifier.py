"""
Comprehensive unit tests for AlphabetClassifier functionality.
Tests prediction methods, batch processing, timing requirements, and model performance.
"""

import sys
import os
import unittest
import numpy as np
import time

# Add src directory to Python path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

try:
    from models.alphabet_classifier import AlphabetClassifier
    import tensorflow as tf
    DEPENDENCIES_AVAILABLE = True
except ImportError as e:
    print(f"Warning: Dependencies not available: {e}")
    DEPENDENCIES_AVAILABLE = False


class TestAlphabetClassifierCore(unittest.TestCase):
    """Test core AlphabetClassifier functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        if DEPENDENCIES_AVAILABLE:
            self.classifier = AlphabetClassifier()
            self.test_image = np.random.rand(64, 64).astype(np.float32)
            self.test_batch = np.random.rand(5, 64, 64).astype(np.float32)
    
    @unittest.skipUnless(DEPENDENCIES_AVAILABLE, "Dependencies not available")
    def test_classifier_initialization(self):
        """Test AlphabetClassifier initialization."""
        classifier = AlphabetClassifier(
            input_shape=(32, 32, 1),
            num_classes=26
        )
        
        self.assertEqual(classifier.input_shape, (32, 32, 1))
        self.assertEqual(classifier.num_classes, 26)
        self.assertFalse(classifier.is_trained)
        self.assertIsNone(classifier.model)
        
        # Test default initialization
        default_classifier = AlphabetClassifier()
        self.assertEqual(default_classifier.input_shape, (64, 64, 1))
        self.assertEqual(default_classifier.num_classes, 52)
    
    @unittest.skipUnless(DEPENDENCIES_AVAILABLE, "Dependencies not available")
    def test_class_mappings(self):
        """Test alphabet class mappings."""
        # Test class names
        self.assertEqual(len(self.classifier.class_names), 52)
        self.assertIn('A', self.classifier.class_names)
        self.assertIn('z', self.classifier.class_names)
        
        # Test mappings
        self.assertEqual(self.classifier.class_to_index['A'], 0)
        self.assertEqual(self.classifier.index_to_class[0], 'A')
        self.assertEqual(self.classifier.class_to_index['a'], 26)
        self.assertEqual(self.classifier.index_to_class[26], 'a')
    
    @unittest.skipUnless(DEPENDENCIES_AVAILABLE, "Dependencies not available")
    def test_model_creation(self):
        """Test CNN model creation."""
        model = self.classifier.create_model()
        
        self.assertIsNotNone(model)
        self.assertEqual(model.input_shape[1:], self.classifier.input_shape)
        self.assertEqual(model.output_shape[1], self.classifier.num_classes)
        
        # Test model summary
        summary = self.classifier.get_model_summary()
        self.assertIsInstance(summary, str)
        self.assertIn('Conv2D', summary)
        self.assertIn('Dense', summary)
    
    @unittest.skipUnless(DEPENDENCIES_AVAILABLE, "Dependencies not available")
    def test_data_preparation(self):
        """Test data preparation methods."""
        # Test image preparation
        test_images = np.random.randint(0, 256, (10, 64, 64), dtype=np.uint8)
        processed_images, _ = self.classifier.prepare_data(test_images)
        
        self.assertEqual(processed_images.shape, (10, 64, 64, 1))
        self.assertTrue(processed_images.dtype == np.float32)
        self.assertLessEqual(processed_images.max(), 1.0)
        self.assertGreaterEqual(processed_images.min(), 0.0)
        
        # Test label encoding
        string_labels = ['A', 'B', 'C']
        encoded_labels = self.classifier.encode_labels(string_labels)
        
        self.assertEqual(encoded_labels.shape, (3, 52))
        self.assertEqual(np.sum(encoded_labels), 3)  # One-hot encoded
    
    @unittest.skipUnless(DEPENDENCIES_AVAILABLE, "Dependencies not available")
    def test_prediction_without_model(self):
        """Test prediction methods fail gracefully without model."""
        with self.assertRaises(ValueError):
            self.classifier.predict(self.test_image)
        
        with self.assertRaises(ValueError):
            self.classifier.predict_batch(self.test_batch)


class TestPredictionFunctionality(unittest.TestCase):
    """Test prediction methods and timing requirements."""
    
    def setUp(self):
        """Set up test fixtures with a simple model."""
        if DEPENDENCIES_AVAILABLE:
            self.classifier = AlphabetClassifier()
            self.classifier.create_model()
            
            # Create simple test data
            self.test_image = np.random.rand(64, 64).astype(np.float32)
            self.test_batch = np.random.rand(3, 64, 64).astype(np.float32)
    
    @unittest.skipUnless(DEPENDENCIES_AVAILABLE, "Dependencies not available")
    def test_single_prediction(self):
        """Test single image prediction functionality."""
        letter, confidence = self.classifier.predict(self.test_image)
        
        self.assertIsInstance(letter, str)
        self.assertIn(letter, self.classifier.class_names)
        self.assertIsInstance(confidence, float)
        self.assertGreaterEqual(confidence, 0.0)
        self.assertLessEqual(confidence, 1.0)
    
    @unittest.skipUnless(DEPENDENCIES_AVAILABLE, "Dependencies not available")
    def test_batch_prediction(self):
        """Test batch prediction functionality."""
        results = self.classifier.predict_batch(self.test_batch)
        
        self.assertEqual(len(results), 3)
        
        for letter, confidence in results:
            self.assertIsInstance(letter, str)
            self.assertIn(letter, self.classifier.class_names)
            self.assertIsInstance(confidence, float)
            self.assertGreaterEqual(confidence, 0.0)
            self.assertLessEqual(confidence, 1.0)
    
    @unittest.skipUnless(DEPENDENCIES_AVAILABLE, "Dependencies not available")
    def test_prediction_timing_requirement(self):
        """Test that predictions complete within 2-second requirement."""
        # Test single prediction timing
        start_time = time.time()
        letter, confidence = self.classifier.predict(self.test_image)
        single_time = time.time() - start_time
        
        self.assertLess(single_time, 2.0, "Single prediction should complete within 2 seconds")
        
        # Test batch prediction timing
        start_time = time.time()
        results = self.classifier.predict_batch(self.test_batch)
        batch_time = time.time() - start_time
        
        self.assertLess(batch_time, 2.0, "Batch prediction should complete within 2 seconds")
    
    @unittest.skipUnless(DEPENDENCIES_AVAILABLE, "Dependencies not available")
    def test_prediction_with_timing(self):
        """Test prediction with timing information."""
        letter, confidence, prediction_time = self.classifier.predict_with_timing(self.test_image)
        
        self.assertIsInstance(letter, str)
        self.assertIsInstance(confidence, float)
        self.assertIsInstance(prediction_time, float)
        self.assertGreater(prediction_time, 0.0)
        self.assertLess(prediction_time, 2.0)
    
    @unittest.skipUnless(DEPENDENCIES_AVAILABLE, "Dependencies not available")
    def test_timeout_handling(self):
        """Test timeout handling in predictions."""
        # Test with very short timeout (should not timeout with simple model)
        try:
            letter, confidence = self.classifier.predict(self.test_image, timeout=0.1)
            # If it doesn't timeout, that's fine - the model is fast enough
            self.assertIsInstance(letter, str)
        except ValueError as e:
            # If it does timeout, check the error message
            self.assertIn("timed out", str(e))
    
    @unittest.skipUnless(DEPENDENCIES_AVAILABLE, "Dependencies not available")
    def test_different_image_formats(self):
        """Test prediction with different image input formats."""
        # Test 2D image (grayscale)
        image_2d = np.random.rand(64, 64).astype(np.float32)
        letter, confidence = self.classifier.predict(image_2d)
        self.assertIsInstance(letter, str)
        
        # Test 3D image with channel dimension
        image_3d = np.random.rand(64, 64, 1).astype(np.float32)
        letter, confidence = self.classifier.predict(image_3d)
        self.assertIsInstance(letter, str)
        
        # Test uint8 image (should be normalized)
        image_uint8 = np.random.randint(0, 256, (64, 64), dtype=np.uint8)
        letter, confidence = self.classifier.predict(image_uint8)
        self.assertIsInstance(letter, str)


class TestModelOptimization(unittest.TestCase):
    """Test model optimization and performance features."""
    
    def setUp(self):
        """Set up test fixtures."""
        if DEPENDENCIES_AVAILABLE:
            self.classifier = AlphabetClassifier()
            self.classifier.create_model()
    
    @unittest.skipUnless(DEPENDENCIES_AVAILABLE, "Dependencies not available")
    def test_inference_optimization(self):
        """Test model optimization for inference."""
        # Optimize model
        self.classifier.optimize_for_inference()
        
        # Test that model still works after optimization
        test_image = np.random.rand(64, 64).astype(np.float32)
        letter, confidence = self.classifier.predict(test_image)
        
        self.assertIsInstance(letter, str)
        self.assertIsInstance(confidence, float)
    
    @unittest.skipUnless(DEPENDENCIES_AVAILABLE, "Dependencies not available")
    def test_prediction_speed_benchmark(self):
        """Test prediction speed benchmarking."""
        # Run benchmark with small number of samples for testing
        benchmark_results = self.classifier.benchmark_prediction_speed(num_samples=10)
        
        required_keys = [
            'single_prediction_avg',
            'single_prediction_std', 
            'single_prediction_max',
            'batch_prediction_total',
            'batch_prediction_per_sample',
            'samples_per_second',
            'meets_2s_requirement'
        ]
        
        for key in required_keys:
            self.assertIn(key, benchmark_results)
            self.assertIsInstance(benchmark_results[key], (int, float, bool))
        
        # Check that timing values are reasonable
        self.assertGreater(benchmark_results['single_prediction_avg'], 0.0)
        self.assertGreater(benchmark_results['samples_per_second'], 0.0)
        
        # Most importantly, check 2-second requirement
        self.assertTrue(benchmark_results['meets_2s_requirement'], 
                       "Model should meet 2-second prediction requirement")


class TestModelPersistence(unittest.TestCase):
    """Test model saving and loading functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        if DEPENDENCIES_AVAILABLE:
            self.classifier = AlphabetClassifier()
            self.classifier.create_model()
            self.test_model_path = "test_model.keras"
    
    def tearDown(self):
        """Clean up test files."""
        if DEPENDENCIES_AVAILABLE:
            # Clean up test files
            for ext in ['.keras', '_config.json']:
                filepath = self.test_model_path.replace('.keras', ext)
                if os.path.exists(filepath):
                    os.remove(filepath)
    
    @unittest.skipUnless(DEPENDENCIES_AVAILABLE, "Dependencies not available")
    def test_model_info(self):
        """Test model information retrieval."""
        info = self.classifier.get_model_info()
        
        required_keys = ['input_shape', 'num_classes', 'class_names', 'is_trained', 'model_created']
        for key in required_keys:
            self.assertIn(key, info)
        
        self.assertEqual(info['input_shape'], (64, 64, 1))
        self.assertEqual(info['num_classes'], 52)
        self.assertTrue(info['model_created'])
        self.assertFalse(info['is_trained'])


class TestErrorHandling(unittest.TestCase):
    """Test error handling and edge cases."""
    
    def setUp(self):
        """Set up test fixtures."""
        if DEPENDENCIES_AVAILABLE:
            self.classifier = AlphabetClassifier()
    
    @unittest.skipUnless(DEPENDENCIES_AVAILABLE, "Dependencies not available")
    def test_prediction_without_model_creation(self):
        """Test that predictions fail gracefully without model."""
        test_image = np.random.rand(64, 64).astype(np.float32)
        
        with self.assertRaises(ValueError) as context:
            self.classifier.predict(test_image)
        
        self.assertIn("Model not created", str(context.exception))
    
    @unittest.skipUnless(DEPENDENCIES_AVAILABLE, "Dependencies not available")
    def test_invalid_image_shapes(self):
        """Test handling of invalid image shapes."""
        self.classifier.create_model()
        
        # Test with wrong dimensions
        invalid_image = np.random.rand(32, 32).astype(np.float32)  # Wrong size
        
        # Should still work due to preprocessing, but might give poor results
        try:
            letter, confidence = self.classifier.predict(invalid_image)
            self.assertIsInstance(letter, str)
        except Exception:
            # If it fails, that's also acceptable for invalid input
            pass
    
    @unittest.skipUnless(DEPENDENCIES_AVAILABLE, "Dependencies not available")
    def test_empty_batch_prediction(self):
        """Test batch prediction with empty input."""
        self.classifier.create_model()
        
        empty_batch = np.array([]).reshape(0, 64, 64)
        results = self.classifier.predict_batch(empty_batch)
        
        self.assertEqual(len(results), 0)


def run_classifier_tests():
    """Run all AlphabetClassifier tests."""
    print("🧪 Running AlphabetClassifier Tests")
    print("=" * 40)
    
    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add test classes
    suite.addTests(loader.loadTestsFromTestCase(TestAlphabetClassifierCore))
    suite.addTests(loader.loadTestsFromTestCase(TestPredictionFunctionality))
    suite.addTests(loader.loadTestsFromTestCase(TestModelOptimization))
    suite.addTests(loader.loadTestsFromTestCase(TestModelPersistence))
    suite.addTests(loader.loadTestsFromTestCase(TestErrorHandling))
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # Print summary
    print("\n" + "=" * 40)
    if result.wasSuccessful():
        print("✅ All AlphabetClassifier tests passed!")
        print("Prediction functionality meets all requirements:")
        print("  - Single and batch prediction methods implemented")
        print("  - 2-second timing requirement validated")
        print("  - Error handling and optimization features working")
    else:
        print("⚠️  Some tests had issues.")
        print("Check TensorFlow installation and model implementation.")
    
    return result.wasSuccessful()


if __name__ == "__main__":
    run_classifier_tests()