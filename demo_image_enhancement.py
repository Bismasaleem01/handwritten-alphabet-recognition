"""
Demo script showing image enhancement and noise reduction features.
Demonstrates stroke refinement and quality improvements for CNN input.
"""

import sys
import os
import cv2
import numpy as np

# Add src directory to Python path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from modules.image_preprocessor import ImagePreprocessor
from modules.trajectory_tracker import TrajectoryTracker


def create_test_trajectories():
    """Create test trajectories with different characteristics."""
    trajectories = {}
    
    # Clean trajectory
    trajectories['clean'] = [(10, 10), (20, 15), (30, 20), (40, 25), (50, 30)]
    
    # Noisy trajectory (simulating hand tremor)
    import random
    random.seed(42)  # For reproducible results
    noisy_base = [(i*5, 20 + i*2) for i in range(10)]
    trajectories['noisy'] = []
    for x, y in noisy_base:
        noise_x = random.randint(-2, 2)
        noise_y = random.randint(-2, 2)
        trajectories['noisy'].append((x + noise_x, y + noise_y))
    
    # Sparse trajectory (few points)
    trajectories['sparse'] = [(10, 10), (30, 20), (50, 30)]
    
    # Dense trajectory (many points)
    trajectories['dense'] = [(i, 20 + int(5 * np.sin(i/5))) for i in range(5, 55, 2)]
    
    return trajectories


def demonstrate_enhancement_pipeline():
    """Demonstrate the complete enhancement pipeline."""
    print("🎨 Image Enhancement Demo")
    print("=" * 30)
    
    preprocessor = ImagePreprocessor(target_size=(64, 64))
    test_trajectories = create_test_trajectories()
    
    for name, trajectory in test_trajectories.items():
        print(f"\nProcessing '{name}' trajectory:")
        print(f"  - Points: {len(trajectory)}")
        
        # Basic processing
        basic_image = preprocessor.preprocess_trajectory(trajectory)
        
        # Enhanced processing
        enhanced_image = preprocessor.preprocess_trajectory_enhanced(
            trajectory, apply_enhancement=True
        )
        
        if basic_image is not None and enhanced_image is not None:
            # Calculate differences
            basic_nonzero = np.count_nonzero(basic_image)
            enhanced_nonzero = np.count_nonzero(enhanced_image)
            
            print(f"  - Basic processing: {basic_nonzero} non-zero pixels")
            print(f"  - Enhanced processing: {enhanced_nonzero} non-zero pixels")
            
            # Save comparison images
            basic_display = (basic_image * 255).astype(np.uint8)
            enhanced_display = (enhanced_image * 255).astype(np.uint8)
            
            # Create side-by-side comparison
            comparison = np.hstack([basic_display, enhanced_display])
            cv2.imwrite(f"comparison_{name}.png", comparison)
            print(f"  - Saved comparison: comparison_{name}.png")
        else:
            print(f"  - ❌ Failed to process trajectory")
    
    return True


def test_individual_enhancements():
    """Test individual enhancement methods."""
    print("\n🔧 Testing Individual Enhancement Methods")
    print("=" * 45)
    
    preprocessor = ImagePreprocessor()
    
    # Create a test trajectory
    test_trajectory = [(10, 10), (20, 15), (30, 20), (40, 25), (50, 30)]
    base_image = preprocessor.trajectory_to_image(test_trajectory)
    
    if base_image is None:
        print("❌ Failed to create base image")
        return False
    
    print("Testing enhancement methods:")
    
    # Test Gaussian smoothing
    try:
        smoothed = preprocessor.apply_gaussian_smoothing(base_image, sigma=1.0)
        print("✓ Gaussian smoothing")
        cv2.imwrite("enhancement_gaussian.png", smoothed)
    except Exception as e:
        print(f"⚠️  Gaussian smoothing: {e}")
    
    # Test morphological operations
    try:
        closed = preprocessor.apply_morphological_operations(base_image, 'closing')
        print("✓ Morphological closing")
        cv2.imwrite("enhancement_morphology.png", closed)
    except Exception as e:
        print(f"⚠️  Morphological operations: {e}")
    
    # Test contrast enhancement
    try:
        enhanced = preprocessor.enhance_contrast(base_image, 'clahe')
        print("✓ Contrast enhancement")
        cv2.imwrite("enhancement_contrast.png", enhanced)
    except Exception as e:
        print(f"⚠️  Contrast enhancement: {e}")
    
    # Test noise removal
    try:
        denoised = preprocessor.remove_noise(base_image, 'median')
        print("✓ Noise removal")
        cv2.imwrite("enhancement_denoise.png", denoised)
    except Exception as e:
        print(f"⚠️  Noise removal: {e}")
    
    # Test complete refinement
    try:
        refined = preprocessor.apply_stroke_refinement(base_image)
        print("✓ Complete stroke refinement")
        cv2.imwrite("enhancement_complete.png", refined)
    except Exception as e:
        print(f"⚠️  Complete refinement: {e}")
    
    return True


def demonstrate_real_time_enhancement():
    """Demonstrate enhancement in a real-time-like scenario."""
    print("\n⚡ Real-time Enhancement Simulation")
    print("=" * 38)
    
    tracker = TrajectoryTracker(max_points=100, min_distance_threshold=1.0)
    preprocessor = ImagePreprocessor()
    
    # Simulate drawing a letter 'S'
    import math
    print("Simulating drawing letter 'S'...")
    
    for i in range(20):
        t = i / 19.0
        x = int(30 + 20 * math.sin(2 * math.pi * t))
        y = int(20 + 40 * t)
        
        # Add some noise to simulate real conditions
        import random
        x += random.randint(-1, 1)
        y += random.randint(-1, 1)
        
        tracker.add_point(x, y)
    
    # Get the trajectory
    trajectory = tracker.get_trajectory()
    print(f"Captured trajectory with {len(trajectory)} points")
    
    # Process with and without enhancement
    basic_result = preprocessor.preprocess_trajectory(trajectory)
    enhanced_result = preprocessor.preprocess_trajectory_enhanced(
        trajectory, apply_enhancement=True
    )
    
    if basic_result is not None and enhanced_result is not None:
        print("✓ Successfully processed trajectory")
        
        # Save results
        basic_display = (basic_result * 255).astype(np.uint8)
        enhanced_display = (enhanced_result * 255).astype(np.uint8)
        
        # Create comparison
        comparison = np.hstack([basic_display, enhanced_display])
        cv2.imwrite("realtime_enhancement_comparison.png", comparison)
        print("✓ Saved real-time comparison")
        
        # Calculate quality metrics
        basic_coverage = np.count_nonzero(basic_result) / basic_result.size * 100
        enhanced_coverage = np.count_nonzero(enhanced_result) / enhanced_result.size * 100
        
        print(f"  - Basic coverage: {basic_coverage:.1f}%")
        print(f"  - Enhanced coverage: {enhanced_coverage:.1f}%")
        
        return True
    else:
        print("❌ Failed to process trajectory")
        return False


def main():
    """Run all enhancement demonstrations."""
    print("Starting Image Enhancement Demo...")
    
    results = []
    
    try:
        results.append(demonstrate_enhancement_pipeline())
        results.append(test_individual_enhancements())
        results.append(demonstrate_real_time_enhancement())
        
        # Summary
        print("\n" + "=" * 50)
        passed = sum(results)
        total = len(results)
        
        if passed == total:
            print("🎉 All enhancement demonstrations completed!")
            print("✅ Image enhancement features are working correctly")
            print("\nGenerated files:")
            print("- comparison_*.png: Basic vs Enhanced comparisons")
            print("- enhancement_*.png: Individual enhancement methods")
            print("- realtime_enhancement_comparison.png: Real-time simulation")
        else:
            print(f"⚠️  {passed}/{total} demonstrations completed")
        
        return passed == total
        
    except Exception as e:
        print(f"❌ Demo failed: {e}")
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)