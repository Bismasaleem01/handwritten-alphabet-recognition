"""
Demo script showing ImagePreprocessor integration with TrajectoryTracker.
Demonstrates trajectory capture and conversion to CNN-ready images.
"""

import sys
import os
import cv2
import numpy as np

# Add src directory to Python path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from modules.trajectory_tracker import TrajectoryTracker
from modules.image_preprocessor import ImagePreprocessor


def create_sample_trajectories():
    """Create sample letter-like trajectories for demonstration."""
    trajectories = {}
    
    # Letter 'A' pattern
    trajectories['A'] = [
        (50, 100), (75, 50), (100, 100),  # Triangle shape
        (65, 75), (85, 75)  # Cross bar
    ]
    
    # Letter 'B' pattern
    trajectories['B'] = [
        (50, 50), (50, 100),  # Vertical line
        (50, 50), (75, 50), (80, 60), (75, 75), (50, 75),  # Top curve
        (50, 75), (80, 75), (85, 85), (80, 100), (50, 100)  # Bottom curve
    ]
    
    # Letter 'C' pattern
    trajectories['C'] = []
    import math
    for i in range(15):
        angle = math.pi * i / 14 + math.pi/2  # Half circle
        x = int(75 + 25 * math.cos(angle))
        y = int(75 + 25 * math.sin(angle))
        trajectories['C'].append((x, y))
    
    # Letter 'O' pattern
    trajectories['O'] = []
    for i in range(20):
        angle = 2 * math.pi * i / 20
        x = int(75 + 25 * math.cos(angle))
        y = int(75 + 25 * math.sin(angle))
        trajectories['O'].append((x, y))
    
    return trajectories


def demonstrate_preprocessing():
    """Demonstrate the complete preprocessing pipeline."""
    print("🎨 ImagePreprocessor Demo - Trajectory to CNN Images")
    print("=" * 55)
    
    # Initialize components
    tracker = TrajectoryTracker()
    preprocessor = ImagePreprocessor(target_size=(64, 64))
    
    # Create sample trajectories
    sample_trajectories = create_sample_trajectories()
    
    print("Processing sample letter trajectories...")
    
    for letter, trajectory in sample_trajectories.items():
        print(f"\nProcessing letter '{letter}':")
        
        # Clear tracker and add trajectory points
        tracker.clear_trajectory()
        for x, y in trajectory:
            tracker.add_point(x, y)
        
        # Get trajectory from tracker
        recorded_trajectory = tracker.get_trajectory()
        print(f"  - Trajectory points: {len(recorded_trajectory)}")
        
        # Process through image preprocessor
        processed_image = preprocessor.preprocess_trajectory(recorded_trajectory)
        
        if processed_image is not None:
            print(f"  - Image shape: {processed_image.shape}")
            print(f"  - Pixel value range: [{processed_image.min():.3f}, {processed_image.max():.3f}]")
            print(f"  - Data type: {processed_image.dtype}")
            
            # Calculate some statistics
            non_zero_pixels = np.count_nonzero(processed_image)
            total_pixels = processed_image.size
            coverage = (non_zero_pixels / total_pixels) * 100
            print(f"  - Pixel coverage: {coverage:.1f}%")
            
            # Save image for visualization (optional)
            display_image = (processed_image * 255).astype(np.uint8)
            filename = f"letter_{letter}_processed.png"
            cv2.imwrite(filename, display_image)
            print(f"  - Saved as: {filename}")
        else:
            print(f"  - ❌ Failed to process trajectory")
    
    print(f"\n✅ Processed {len(sample_trajectories)} letter trajectories")
    return True


def test_real_time_integration():
    """Test integration with real-time trajectory tracking."""
    print("\n🔄 Testing Real-time Integration")
    print("=" * 35)
    
    tracker = TrajectoryTracker(max_points=200, min_distance_threshold=2.0)
    preprocessor = ImagePreprocessor()
    
    # Simulate real-time point addition
    print("Simulating real-time trajectory capture...")
    
    # Create a curved trajectory (like writing 'S')
    import math
    for i in range(30):
        t = i / 29.0  # Normalize to [0, 1]
        x = int(50 + 40 * math.sin(2 * math.pi * t))
        y = int(50 + 60 * t)
        
        added = tracker.add_point(x, y)
        if added and i % 10 == 0:
            print(f"  - Added point {i+1}: ({x}, {y})")
    
    # Process the captured trajectory
    trajectory = tracker.get_trajectory()
    processed_image = preprocessor.preprocess_trajectory(trajectory)
    
    if processed_image is not None:
        print(f"✅ Successfully processed real-time trajectory")
        print(f"   - Final trajectory length: {len(trajectory)} points")
        print(f"   - Processed image shape: {processed_image.shape}")
        
        # Save the result
        display_image = (processed_image * 255).astype(np.uint8)
        cv2.imwrite("realtime_trajectory.png", display_image)
        print(f"   - Saved as: realtime_trajectory.png")
    else:
        print("❌ Failed to process real-time trajectory")
    
    return processed_image is not None


def demonstrate_batch_processing():
    """Demonstrate batch processing of multiple trajectories."""
    print("\n📦 Testing Batch Processing")
    print("=" * 28)
    
    preprocessor = ImagePreprocessor()
    
    # Create multiple simple trajectories
    trajectories = [
        [(10, 10), (20, 20), (30, 15)],  # Simple line
        [(40, 40), (50, 30), (60, 40), (50, 50)],  # Diamond shape
        [(70, 20), (70, 60), (90, 60)],  # L shape
    ]
    
    print(f"Processing batch of {len(trajectories)} trajectories...")
    
    # Process as batch
    batch_images = preprocessor.create_batch_images(trajectories)
    
    if batch_images.size > 0:
        print(f"✅ Batch processing successful")
        print(f"   - Batch shape: {batch_images.shape}")
        print(f"   - Individual image shape: {batch_images[0].shape}")
        
        # Save batch images
        for i, image in enumerate(batch_images):
            display_image = (image * 255).astype(np.uint8)
            cv2.imwrite(f"batch_image_{i}.png", display_image)
        
        print(f"   - Saved {len(batch_images)} batch images")
    else:
        print("❌ Batch processing failed")
    
    return batch_images.size > 0


def main():
    """Run all demonstrations."""
    print("Starting ImagePreprocessor Integration Demo...")
    
    results = []
    
    try:
        # Run demonstrations
        results.append(demonstrate_preprocessing())
        results.append(test_real_time_integration())
        results.append(demonstrate_batch_processing())
        
        # Summary
        print("\n" + "=" * 55)
        passed = sum(results)
        total = len(results)
        
        if passed == total:
            print("🎉 All demonstrations completed successfully!")
            print("✅ ImagePreprocessor is ready for CNN integration")
            print("\nGenerated files:")
            print("- letter_*.png: Sample letter images")
            print("- realtime_trajectory.png: Real-time capture result")
            print("- batch_image_*.png: Batch processing results")
        else:
            print(f"⚠️  {passed}/{total} demonstrations passed")
        
        return passed == total
        
    except Exception as e:
        print(f"❌ Demo failed with error: {e}")
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)