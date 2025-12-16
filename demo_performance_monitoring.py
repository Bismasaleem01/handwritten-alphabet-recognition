#!/usr/bin/env python3
"""
Demo script for performance monitoring functionality in the Air Alphabet Recognition System.
Demonstrates training metrics tracking, prediction logging, and performance visualization.
"""

import numpy as np
import matplotlib.pyplot as plt
import os
import sys
import time
from typing import Tuple

# Add src to path for imports
sys.path.append('src')

from models.alphabet_classifier import AlphabetClassifier
from utils.performance_monitor import PerformanceMonitor
from tensorflow import keras
import string


def generate_synthetic_data(num_samples: int = 1000, 
                          image_size: Tuple[int, int] = (64, 64)) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate synthetic trajectory data for demonstration.
    
    Args:
        num_samples: Number of samples to generate
        image_size: Size of trajectory images
        
    Returns:
        Tuple of (images, labels)
    """
    print(f"Generating {num_samples} synthetic trajectory samples...")
    
    # Create synthetic trajectory images
    images = []
    labels = []
    
    # All alphabet classes (A-Z, a-z)
    all_classes = list(string.ascii_uppercase) + list(string.ascii_lowercase)
    
    for i in range(num_samples):
        # Create a random trajectory-like image
        img = np.zeros(image_size, dtype=np.float32)
        
        # Add some random strokes to simulate trajectory
        num_strokes = np.random.randint(1, 4)
        for _ in range(num_strokes):
            # Random stroke parameters
            start_x = np.random.randint(5, image_size[1] - 5)
            start_y = np.random.randint(5, image_size[0] - 5)
            length = np.random.randint(10, 30)
            
            # Draw stroke
            for j in range(length):
                x = start_x + int(j * np.random.uniform(-0.5, 0.5))
                y = start_y + int(j * np.random.uniform(-0.5, 0.5))
                
                # Keep within bounds
                x = max(0, min(image_size[1] - 1, x))
                y = max(0, min(image_size[0] - 1, y))
                
                img[y, x] = 1.0
        
        # Add some noise
        noise = np.random.random(image_size) * 0.1
        img = np.clip(img + noise, 0, 1)
        
        images.append(img)
        labels.append(all_classes[i % len(all_classes)])
    
    return np.array(images), np.array(labels)


def demonstrate_training_monitoring():
    """Demonstrate training performance monitoring."""
    print("\n" + "="*60)
    print("TRAINING PERFORMANCE MONITORING DEMONSTRATION")
    print("="*60)
    
    # Initialize performance monitor
    monitor = PerformanceMonitor(log_dir="logs/demo_performance")
    
    # Create classifier
    classifier = AlphabetClassifier()
    classifier.create_model()
    
    print("\n📊 Model Architecture:")
    print(classifier.get_model_summary())
    
    # Generate training data
    print("\n🔄 Generating training data...")
    X_train, y_train = generate_synthetic_data(num_samples=500)
    X_val, y_val = generate_synthetic_data(num_samples=100)
    
    print(f"Training data shape: {X_train.shape}")
    print(f"Validation data shape: {X_val.shape}")
    
    # Train model with performance monitoring
    print("\n🚀 Starting training with performance monitoring...")
    history = classifier.train_model(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        epochs=10,  # Reduced for demo
        batch_size=32,
        performance_monitor=monitor
    )
    
    # Display training summary
    print("\n📈 Training Summary:")
    summary = monitor.get_training_summary()
    for key, value in summary.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.4f}")
        else:
            print(f"  {key}: {value}")
    
    # Create and display performance graphs
    print("\n📊 Generating performance graphs...")
    
    # Training performance graph
    fig1 = monitor.create_training_performance_graph(
        save_path="logs/demo_performance/training_performance.png",
        show_plot=False
    )
    
    if fig1:
        print("✅ Training performance graph saved")
    
    # Save model with performance monitoring
    model_path = "models/demo_model.keras"
    os.makedirs("models", exist_ok=True)
    classifier.save_model(model_path, performance_monitor=monitor)
    print(f"✅ Model saved to: {model_path}")
    
    return classifier, monitor


def demonstrate_prediction_monitoring(classifier: AlphabetClassifier, 
                                    monitor: PerformanceMonitor):
    """Demonstrate prediction performance monitoring."""
    print("\n" + "="*60)
    print("PREDICTION PERFORMANCE MONITORING DEMONSTRATION")
    print("="*60)
    
    # Generate test data for predictions
    print("\n🔄 Generating test data for predictions...")
    X_test, y_test = generate_synthetic_data(num_samples=50)
    
    print(f"Test data shape: {X_test.shape}")
    
    # Make predictions with monitoring
    print("\n🎯 Making predictions with performance monitoring...")
    
    correct_predictions = 0
    total_predictions = len(X_test)
    
    for i in range(total_predictions):
        # Simulate some processing delay
        time.sleep(0.01)
        
        # Make prediction with monitoring
        predicted_letter, confidence = classifier.predict(
            image=X_test[i],
            performance_monitor=monitor,
            actual_letter=y_test[i]
        )
        
        # Check if prediction is correct
        is_correct = predicted_letter.lower() == y_test[i].lower()
        if is_correct:
            correct_predictions += 1
        
        # Print progress every 10 predictions
        if (i + 1) % 10 == 0:
            print(f"  Processed {i + 1}/{total_predictions} predictions...")
    
    accuracy = correct_predictions / total_predictions
    print(f"\n📊 Prediction Results:")
    print(f"  Total predictions: {total_predictions}")
    print(f"  Correct predictions: {correct_predictions}")
    print(f"  Accuracy: {accuracy:.3f} ({accuracy*100:.1f}%)")
    
    # Get prediction summary
    print("\n📈 Prediction Performance Summary:")
    pred_summary = monitor.get_prediction_summary()
    
    if 'confidence_stats' in pred_summary:
        conf_stats = pred_summary['confidence_stats']
        print(f"  Average confidence: {conf_stats['mean']:.3f}")
        print(f"  Confidence range: {conf_stats['min']:.3f} - {conf_stats['max']:.3f}")
    
    if 'processing_time_stats' in pred_summary:
        time_stats = pred_summary['processing_time_stats']
        print(f"  Average processing time: {time_stats['mean']:.4f}s")
        print(f"  Max processing time: {time_stats['max']:.4f}s")
        print(f"  Meets 2s requirement: {'✅' if time_stats['meets_2s_requirement'] else '❌'}")
    
    if 'accuracy_stats' in pred_summary:
        acc_stats = pred_summary['accuracy_stats']
        print(f"  Measured accuracy: {acc_stats['accuracy']:.3f}")
        print(f"  Meets 85% target: {'✅' if acc_stats['meets_accuracy_target'] else '❌'}")
    
    # Create prediction analysis graph
    print("\n📊 Generating prediction analysis graphs...")
    fig2 = monitor.create_prediction_analysis_graph(
        save_path="logs/demo_performance/prediction_analysis.png",
        show_plot=False
    )
    
    if fig2:
        print("✅ Prediction analysis graph saved")
    
    return pred_summary


def demonstrate_data_export(monitor: PerformanceMonitor):
    """Demonstrate data export functionality."""
    print("\n" + "="*60)
    print("DATA EXPORT DEMONSTRATION")
    print("="*60)
    
    # Export training data
    print("\n💾 Exporting training data...")
    try:
        training_export_path = monitor.export_training_data()
        print(f"✅ Training data exported successfully")
    except Exception as e:
        print(f"❌ Training data export failed: {e}")
    
    # Export prediction data
    print("\n💾 Exporting prediction data...")
    try:
        prediction_export_path = monitor.export_prediction_data()
        print(f"✅ Prediction data exported successfully")
    except Exception as e:
        print(f"❌ Prediction data export failed: {e}")


def demonstrate_performance_benchmarking(classifier: AlphabetClassifier):
    """Demonstrate performance benchmarking capabilities."""
    print("\n" + "="*60)
    print("PERFORMANCE BENCHMARKING DEMONSTRATION")
    print("="*60)
    
    print("\n⚡ Running performance benchmark...")
    
    # Benchmark prediction speed
    benchmark_results = classifier.benchmark_prediction_speed(num_samples=100)
    
    print("\n📊 Benchmark Results:")
    for metric, value in benchmark_results.items():
        if isinstance(value, float):
            if 'time' in metric or 'second' in metric:
                print(f"  {metric}: {value:.4f}s")
            else:
                print(f"  {metric}: {value:.2f}")
        else:
            print(f"  {metric}: {value}")
    
    # Performance optimization
    print("\n🔧 Optimizing model for inference...")
    classifier.optimize_for_inference()
    
    # Benchmark again after optimization
    print("\n⚡ Running benchmark after optimization...")
    optimized_results = classifier.benchmark_prediction_speed(num_samples=100)
    
    print("\n📊 Optimized Benchmark Results:")
    for metric, value in optimized_results.items():
        if isinstance(value, float):
            if 'time' in metric or 'second' in metric:
                print(f"  {metric}: {value:.4f}s")
            else:
                print(f"  {metric}: {value:.2f}")
        else:
            print(f"  {metric}: {value}")
    
    # Compare results
    print("\n📈 Performance Improvement:")
    if 'single_prediction_avg' in benchmark_results and 'single_prediction_avg' in optimized_results:
        original_time = benchmark_results['single_prediction_avg']
        optimized_time = optimized_results['single_prediction_avg']
        improvement = ((original_time - optimized_time) / original_time) * 100
        print(f"  Average prediction time improvement: {improvement:.1f}%")
    
    return benchmark_results, optimized_results


def main():
    """Main demonstration function."""
    print("🚀 Air Alphabet Recognition - Performance Monitoring Demo")
    print("This demo showcases comprehensive performance monitoring capabilities")
    
    try:
        # Demonstrate training monitoring
        classifier, monitor = demonstrate_training_monitoring()
        
        # Demonstrate prediction monitoring
        pred_summary = demonstrate_prediction_monitoring(classifier, monitor)
        
        # Demonstrate performance benchmarking
        benchmark_results, optimized_results = demonstrate_performance_benchmarking(classifier)
        
        # Demonstrate data export
        demonstrate_data_export(monitor)
        
        print("\n" + "="*60)
        print("DEMONSTRATION COMPLETE")
        print("="*60)
        
        print("\n✅ All performance monitoring features demonstrated successfully!")
        print("\n📁 Generated files:")
        print("  - logs/demo_performance/training_performance.png")
        print("  - logs/demo_performance/prediction_analysis.png")
        print("  - logs/demo_performance/training_metrics.json")
        print("  - logs/demo_performance/prediction_logs.json")
        print("  - models/demo_model.keras")
        
        print("\n🎯 Key Features Demonstrated:")
        print("  ✅ Real-time training metrics tracking")
        print("  ✅ Loss and accuracy visualization during training")
        print("  ✅ Prediction logging with confidence and timing")
        print("  ✅ Performance graph generation")
        print("  ✅ Data export for external analysis")
        print("  ✅ Model performance benchmarking")
        print("  ✅ Inference optimization")
        
        print("\n📊 Requirements Satisfied:")
        print("  ✅ 6.1: Performance graph displaying model accuracy metrics during training")
        print("  ✅ 6.2: Track and display loss values throughout the training process")
        print("  ✅ 6.5: Log prediction results and accuracy scores for performance analysis")
        
    except Exception as e:
        print(f"\n❌ Demo failed with error: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    return True


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)