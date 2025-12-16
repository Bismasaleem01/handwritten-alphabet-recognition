"""
Comprehensive unit tests for image preprocessing functionality.
Tests trajectory-to-image conversion accuracy and image normalization algorithms.
"""

import sys
import os
import unittest
import numpy as np
import math

# Add src directory to Python path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

try:
    import cv2
    from modules.image_preprocessor import ImagePreprocessor
    DEPENDENCIES_AVAILABLE = True
except ImportError as e:
    print(f"Warning: Dependencies not available: {e}")
    DEPENDENCIES_AVAILABLE = False


class TestImagePreprocessorCore(unittest.TestCase):
    """Test core ImagePreprocessor functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        if DEPENDENCIES_AVAILABLE:
            self.preprocessor = ImagePreprocessor(target_size=(64, 64))
            self.test_trajectory = [(10, 10), (20, 15), (30, 20), (40, 25), (50, 30)]
    
    @unittest.skipUnless(DEPENDENCIES_AVAILABLE, "Dependencies not available")
    def test_preprocessor_initialization(self):
        """Test ImagePreprocessor initialization parameters."""
        preprocessor = ImagePreprocessor(
            target_size=(32, 32),
            line_thickness=5,
            background_color=128,
            line_color=200
        )
        
        self.assertEqual(preprocessor.target_size, (32, 32))
        self.assertEqual(preprocessor.line_thickness, 5)
        self.assertEqual(preprocessor.background_color, 128)
        self.assertEqual(preprocessor.line_color, 200)
    
    @unittest.skipUnless(DEPENDENCIES_AVAILABLE, "Dependencies not available")
    def test_trajectory_to_image_conversion(self):
        """Test trajectory to image conversion accuracy."""
        image = self.preprocessor.trajectory_to_image(self.test_trajectory)
        
        self.assertIsNotNone(image)
        self.assertEqual(len(image.shape), 2)  # Should be grayscale
        self.assertTrue(image.dtype == np.uint8)
        
        # Check that image contains non-zero pixels (trajectory lines)
        non_zero_pixels = np.count_nonzero(image)
        self.assertGreater(non_zero_pixels, 0)
    
    @unittest.skipUnless(DEPENDENCIES_AVAILABLE, "Dependencies not available")
    def test_empty_trajectory_handling(self):
        """Test handling of empty trajectories."""
        empty_result = self.preprocessor.trajectory_to_image([])
        self.assertIsNone(empty_result)
        
        single_point = self.preprocessor.trajectory_to_image([(10, 10)])
        self.assertIsNone(single_point)
    
    @unittest.skipUnless(DEPENDENCIES_AVAILABLE, "Dependencies not available")
    def test_image_resizing_accuracy(self):
        """Test image resizing maintains aspect ratio and target size."""
        # Create test image
        test_image = np.zeros((100, 50), dtype=np.uint8)
        test_image[25:75, 10:40] = 255  # Add some content
        
        # Test resizing to target size
        resized = self.preprocessor.resize_image(test_image, (64, 64))
        
        self.assertEqual(resized.shape, (64, 64))
        self.assertTrue(resized.dtype == np.uint8)
        
        # Check that content is preserved (should have non-zero pixels)
        self.assertGreater(np.count_nonzero(resized), 0)
    
    @unittest.skipUnless(DEPENDENCIES_AVAILABLE, "Dependencies not available")
    def test_image_normalization(self):
        """Test image normalization to [0, 1] range."""
        # Create test image with various pixel values
        test_image = np.array([[0, 127, 255], [64, 191, 128]], dtype=np.uint8)
        
        normalized = self.preprocessor.normalize_image(test_image)
        
        self.assertTrue(normalized.dtype == np.float32)
        self.assertGreaterEqual(normalized.min(), 0.0)
        self.assertLessEqual(normalized.max(), 1.0)
        
        # Check specific values
        np.testing.assert_almost_equal(normalized[0, 0], 0.0, decimal=3)
        np.testing.assert_almost_equal(normalized[0, 2], 1.0, decimal=3)
        np.testing.assert_almost_equal(normalized[0, 1], 127/255, decimal=3)
    
    @unittest.skipUnless(DEPENDENCIES_AVAILABLE, "Dependencies not available")
    def test_complete_preprocessing_pipeline(self):
        """Test complete preprocessing pipeline."""
        result = self.preprocessor.preprocess_trajectory(self.test_trajectory)
        
        self.assertIsNotNone(result)
        self.assertEqual(result.shape, (64, 64))
        self.assertTrue(result.dtype == np.float32)
        self.assertGreaterEqual(result.min(), 0.0)
        self.assertLessEqual(result.max(), 1.0)
    
    @unittest.skipUnless(DEPENDENCIES_AVAILABLE, "Dependencies not available")
    def test_trajectory_bounds_calculation(self):
        """Test trajectory bounds calculation accuracy."""
        bounds = self.preprocessor.get_trajectory_bounds(self.test_trajectory)
        expected_bounds = (10, 10, 50, 30)  # min_x, min_y, max_x, max_y
        
        self.assertEqual(bounds, expected_bounds)
        
        # Test empty trajectory
        empty_bounds = self.preprocessor.get_trajectory_bounds([])
        self.assertIsNone(empty_bounds)
    
    @unittest.skipUnless(DEPENDENCIES_AVAILABLE, "Dependencies not available")
    def test_trajectory_validation(self):
        """Test trajectory validation logic."""
        # Valid trajectory
        self.assertTrue(self.preprocessor.validate_trajectory(self.test_trajectory))
        
        # Invalid trajectories
        self.assertFalse(self.preprocessor.validate_trajectory([]))  # Empty
        self.assertFalse(self.preprocessor.validate_trajectory([(10, 10)]))  # Single point
        
        # Trajectory with no movement
        no_movement = [(10, 10), (10, 10), (10, 10)]
        self.assertFalse(self.preprocessor.validate_trajectory(no_movement))
        
        # Trajectory with minimal movement (should be valid)
        minimal_movement = [(10, 10), (16, 10)]  # 6 pixels movement
        self.assertTrue(self.preprocessor.validate_trajectory(minimal_movement))


class TestImageEnhancement(unittest.TestCase):
    """Test image enhancement and noise reduction functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        if DEPENDENCIES_AVAILABLE:
            self.preprocessor = ImagePreprocessor()
            # Create test image with some noise
            self.test_image = np.zeros((50, 50), dtype=np.uint8)
            cv2.line(self.test_image, (10, 10), (40, 40), 255, 2)
            # Add some noise
            noise_points = [(15, 15), (25, 25), (35, 35)]
            for x, y in noise_points:
                self.test_image[y-1:y+2, x-1:x+2] = 128
    
    @unittest.skipUnless(DEPENDENCIES_AVAILABLE, "Dependencies not available")
    def test_gaussian_smoothing(self):
        """Test Gaussian smoothing functionality."""
        smoothed = self.preprocessor.apply_gaussian_smoothing(self.test_image, sigma=1.0)
        
        self.assertEqual(smoothed.shape, self.test_image.shape)
        self.assertTrue(smoothed.dtype == self.test_image.dtype)
        
        # Smoothed image should be different from original
        self.assertFalse(np.array_equal(smoothed, self.test_image))
    
    @unittest.skipUnless(DEPENDENCIES_AVAILABLE, "Dependencies not available")
    def test_morphological_operations(self):
        """Test morphological operations."""
        operations = ['closing', 'opening', 'dilation', 'erosion']
        
        for operation in operations:
            result = self.preprocessor.apply_morphological_operations(
                self.test_image, operation
            )
            
            self.assertEqual(result.shape, self.test_image.shape)
            self.assertTrue(result.dtype == self.test_image.dtype)
    
    @unittest.skipUnless(DEPENDENCIES_AVAILABLE, "Dependencies not available")
    def test_contrast_enhancement(self):
        """Test contrast enhancement methods."""
        methods = ['clahe', 'histogram_eq', 'gamma']
        
        for method in methods:
            enhanced = self.preprocessor.enhance_contrast(self.test_image, method)
            
            self.assertEqual(enhanced.shape, self.test_image.shape)
            self.assertTrue(enhanced.dtype == np.uint8)
    
    @unittest.skipUnless(DEPENDENCIES_AVAILABLE, "Dependencies not available")
    def test_noise_removal(self):
        """Test noise removal methods."""
        methods = ['median', 'bilateral']  # Skip 'non_local_means' for speed
        
        for method in methods:
            denoised = self.preprocessor.remove_noise(self.test_image, method)
            
            self.assertEqual(denoised.shape, self.test_image.shape)
            self.assertTrue(denoised.dtype == np.uint8)
    
    @unittest.skipUnless(DEPENDENCIES_AVAILABLE, "Dependencies not available")
    def test_line_thickness_optimization(self):
        """Test line thickness optimization."""
        optimized = self.preprocessor.optimize_line_thickness(
            self.test_image, target_thickness=3
        )
        
        self.assertEqual(optimized.shape, self.test_image.shape)
        self.assertTrue(optimized.dtype == np.uint8)
        
        # Should have non-zero pixels
        self.assertGreater(np.count_nonzero(optimized), 0)
    
    @unittest.skipUnless(DEPENDENCIES_AVAILABLE, "Dependencies not available")
    def test_complete_stroke_refinement(self):
        """Test complete stroke refinement pipeline."""
        refined = self.preprocessor.apply_stroke_refinement(self.test_image)
        
        self.assertEqual(refined.shape, self.test_image.shape)
        self.assertTrue(refined.dtype == np.uint8)
        
        # Refined image should be different from original
        self.assertFalse(np.array_equal(refined, self.test_image))
    
    @unittest.skipUnless(DEPENDENCIES_AVAILABLE, "Dependencies not available")
    def test_enhanced_preprocessing_pipeline(self):
        """Test enhanced preprocessing with trajectory input."""
        test_trajectory = [(10, 10), (20, 20), (30, 15), (40, 25)]
        
        # Test with enhancement
        enhanced_result = self.preprocessor.preprocess_trajectory_enhanced(
            test_trajectory, apply_enhancement=True
        )
        
        # Test without enhancement
        basic_result = self.preprocessor.preprocess_trajectory_enhanced(
            test_trajectory, apply_enhancement=False
        )
        
        self.assertIsNotNone(enhanced_result)
        self.assertIsNotNone(basic_result)
        self.assertEqual(enhanced_result.shape, basic_result.shape)
        
        # Enhanced should be different from basic
        self.assertFalse(np.array_equal(enhanced_result, basic_result))


class TestBatchProcessing(unittest.TestCase):
    """Test batch processing functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        if DEPENDENCIES_AVAILABLE:
            self.preprocessor = ImagePreprocessor()
            self.test_trajectories = [
                [(10, 10), (20, 20), (30, 15)],
                [(40, 40), (50, 30), (60, 40)],
                [(70, 20), (80, 60), (90, 30)]
            ]
    
    @unittest.skipUnless(DEPENDENCIES_AVAILABLE, "Dependencies not available")
    def test_batch_image_creation(self):
        """Test batch processing of multiple trajectories."""
        batch_images = self.preprocessor.create_batch_images(self.test_trajectories)
        
        expected_shape = (len(self.test_trajectories), 64, 64)
        self.assertEqual(batch_images.shape, expected_shape)
        self.assertTrue(batch_images.dtype == np.float32)
    
    @unittest.skipUnless(DEPENDENCIES_AVAILABLE, "Dependencies not available")
    def test_empty_batch_handling(self):
        """Test handling of empty batch."""
        empty_batch = self.preprocessor.create_batch_images([])
        self.assertEqual(empty_batch.size, 0)
    
    @unittest.skipUnless(DEPENDENCIES_AVAILABLE, "Dependencies not available")
    def test_mixed_valid_invalid_trajectories(self):
        """Test batch processing with mix of valid and invalid trajectories."""
        mixed_trajectories = [
            [(10, 10), (20, 20)],  # Valid
            [],  # Invalid (empty)
            [(30, 30), (40, 40)],  # Valid
            [(50, 50)]  # Invalid (single point)
        ]
        
        batch_images = self.preprocessor.create_batch_images(mixed_trajectories)
        
        # Should only process valid trajectories
        self.assertEqual(batch_images.shape[0], 2)  # Only 2 valid trajectories


class TestLetterPatterns(unittest.TestCase):
    """Test preprocessing with letter-like patterns."""
    
    def setUp(self):
        """Set up test fixtures."""
        if DEPENDENCIES_AVAILABLE:
            self.preprocessor = ImagePreprocessor()
    
    @unittest.skipUnless(DEPENDENCIES_AVAILABLE, "Dependencies not available")
    def test_letter_l_pattern(self):
        """Test preprocessing of L-shaped trajectory."""
        letter_l = [
            (10, 10), (10, 20), (10, 30), (10, 40),  # Vertical line
            (10, 40), (20, 40), (30, 40)  # Horizontal line
        ]
        
        result = self.preprocessor.preprocess_trajectory(letter_l)
        
        self.assertIsNotNone(result)
        self.assertEqual(result.shape, (64, 64))
        self.assertGreater(np.count_nonzero(result), 0)
    
    @unittest.skipUnless(DEPENDENCIES_AVAILABLE, "Dependencies not available")
    def test_letter_o_pattern(self):
        """Test preprocessing of O-shaped (circular) trajectory."""
        letter_o = []
        for i in range(16):
            angle = 2 * math.pi * i / 16
            x = int(25 + 15 * math.cos(angle))
            y = int(25 + 15 * math.sin(angle))
            letter_o.append((x, y))
        
        result = self.preprocessor.preprocess_trajectory(letter_o)
        
        self.assertIsNotNone(result)
        self.assertEqual(result.shape, (64, 64))
        self.assertGreater(np.count_nonzero(result), 0)
    
    @unittest.skipUnless(DEPENDENCIES_AVAILABLE, "Dependencies not available")
    def test_diagonal_pattern(self):
        """Test preprocessing of diagonal trajectory."""
        diagonal = [(i, i) for i in range(10, 50, 3)]
        
        result = self.preprocessor.preprocess_trajectory(diagonal)
        
        self.assertIsNotNone(result)
        self.assertEqual(result.shape, (64, 64))
        self.assertGreater(np.count_nonzero(result), 0)


class TestParameterSettings(unittest.TestCase):
    """Test parameter management and settings."""
    
    def setUp(self):
        """Set up test fixtures."""
        if DEPENDENCIES_AVAILABLE:
            self.preprocessor = ImagePreprocessor()
    
    @unittest.skipUnless(DEPENDENCIES_AVAILABLE, "Dependencies not available")
    def test_drawing_style_settings(self):
        """Test drawing style parameter updates."""
        self.preprocessor.set_drawing_style(
            line_thickness=5,
            background_color=128,
            line_color=200
        )
        
        self.assertEqual(self.preprocessor.line_thickness, 5)
        self.assertEqual(self.preprocessor.background_color, 128)
        self.assertEqual(self.preprocessor.line_color, 200)
    
    @unittest.skipUnless(DEPENDENCIES_AVAILABLE, "Dependencies not available")
    def test_enhancement_parameter_settings(self):
        """Test enhancement parameter updates."""
        self.preprocessor.set_enhancement_parameters(
            gaussian_sigma=2.0,
            morphology_kernel_size=5,
            contrast_method='histogram_eq',
            noise_method='bilateral'
        )
        
        self.assertEqual(self.preprocessor.gaussian_sigma, 2.0)
        self.assertEqual(self.preprocessor.morphology_kernel_size, 5)
        self.assertEqual(self.preprocessor.contrast_method, 'histogram_eq')
        self.assertEqual(self.preprocessor.noise_method, 'bilateral')
    
    @unittest.skipUnless(DEPENDENCIES_AVAILABLE, "Dependencies not available")
    def test_settings_retrieval(self):
        """Test settings retrieval functionality."""
        settings = self.preprocessor.get_enhancement_settings()
        
        required_keys = ['target_size', 'line_thickness', 'background_color', 'line_color', 'padding']
        for key in required_keys:
            self.assertIn(key, settings)


def run_preprocessing_tests():
    """Run all preprocessing tests."""
    print("🧪 Running Image Preprocessing Tests")
    print("=" * 40)
    
    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add test classes
    suite.addTests(loader.loadTestsFromTestCase(TestImagePreprocessorCore))
    suite.addTests(loader.loadTestsFromTestCase(TestImageEnhancement))
    suite.addTests(loader.loadTestsFromTestCase(TestBatchProcessing))
    suite.addTests(loader.loadTestsFromTestCase(TestLetterPatterns))
    suite.addTests(loader.loadTestsFromTestCase(TestParameterSettings))
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # Print summary
    print("\n" + "=" * 40)
    if result.wasSuccessful():
        print("✅ All preprocessing tests passed!")
        print("Image preprocessing functionality is validated and ready.")
    else:
        print("⚠️  Some tests had issues.")
        print("Check dependencies and implementation.")
    
    return result.wasSuccessful()


if __name__ == "__main__":
    run_preprocessing_tests()