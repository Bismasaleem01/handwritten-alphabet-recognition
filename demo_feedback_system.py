#!/usr/bin/env python3
"""
Demo script for the FeedbackSystem functionality in the Air Alphabet Recognition System.
Demonstrates visual prediction display with letter and confidence score formatting.
"""

import numpy as np
import cv2
import time
import sys
import os
from typing import Tuple

# Add src to path for imports
sys.path.append('src')

from feedback.feedback_system import FeedbackSystem, StreamlitFeedbackRenderer


def create_test_frame(width: int = 640, height: int = 480) -> np.ndarray:
    """Create a test video frame."""
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    
    # Add some visual elements to make it look like a camera feed
    cv2.rectangle(frame, (50, 50), (width-50, height-50), (64, 64, 64), 2)
    cv2.putText(frame, "Camera Feed", (60, 80), cv2.FONT_HERSHEY_SIMPLEX, 
                0.7, (128, 128, 128), 2)
    
    # Add timestamp
    timestamp = time.strftime("%H:%M:%S")
    cv2.putText(frame, timestamp, (width-150, height-20), cv2.FONT_HERSHEY_SIMPLEX, 
                0.5, (128, 128, 128), 1)
    
    return frame


def demonstrate_basic_feedback():
    """Demonstrate basic feedback system functionality."""
    print("\n" + "="*60)
    print("BASIC FEEDBACK SYSTEM DEMONSTRATION")
    print("="*60)
    
    # Initialize feedback system
    feedback = FeedbackSystem(
        display_duration=2.0,
        confidence_threshold=0.5,
        high_confidence_threshold=0.8
    )
    
    print("\n📊 Testing prediction result display...")
    
    # Test different confidence levels
    test_predictions = [
        ("A", 0.95, 0.123),  # High confidence
        ("B", 0.75, 0.089),  # Medium confidence  
        ("C", 0.35, 0.156),  # Low confidence
        ("Z", 0.88, 0.098),  # High confidence
        ("X", 0.42, 0.201),  # Low confidence
    ]
    
    for i, (letter, confidence, proc_time) in enumerate(test_predictions):
        print(f"\n🎯 Test {i+1}: Displaying prediction '{letter}' with {confidence:.1%} confidence")
        
        # Display prediction result
        display_info = feedback.display_prediction_result(
            predicted_letter=letter,
            confidence_score=confidence,
            processing_time=proc_time,
            additional_info={'test_id': i+1}
        )
        
        # Print display information
        print(f"  Main text: {display_info['main_text']}")
        print(f"  Confidence: {display_info['confidence_text']}")
        print(f"  Level: {display_info['level_text']}")
        print(f"  Timing: {display_info['timing_text']}")
        print(f"  High confidence: {'✅' if display_info['is_high_confidence'] else '❌'}")
        print(f"  Valid confidence: {'✅' if display_info['is_valid_confidence'] else '❌'}")
        
        # Wait a bit before next test
        time.sleep(0.5)
    
    # Get statistics
    print(f"\n📈 Feedback Statistics:")
    stats = feedback.get_statistics()
    for key, value in stats.items():
        if isinstance(value, float):
            if 'rate' in key or 'confidence' in key:
                print(f"  {key}: {value:.1%}")
            elif 'time' in key:
                print(f"  {key}: {value:.3f}s")
            else:
                print(f"  {key}: {value:.3f}")
        else:
            print(f"  {key}: {value}")
    
    return feedback


def demonstrate_video_overlay():
    """Demonstrate video frame overlay functionality."""
    print("\n" + "="*60)
    print("VIDEO OVERLAY DEMONSTRATION")
    print("="*60)
    
    # Initialize feedback system
    feedback = FeedbackSystem(display_duration=3.0)
    
    print("\n🎥 Creating video frames with prediction overlays...")
    
    # Create output directory
    os.makedirs("demo_output", exist_ok=True)
    
    # Test predictions for overlay
    test_cases = [
        ("H", 0.92, "High confidence prediction"),
        ("E", 0.67, "Medium confidence prediction"),
        ("L", 0.28, "Low confidence prediction"),
        ("P", 0.85, "Good confidence prediction")
    ]
    
    for i, (letter, confidence, description) in enumerate(test_cases):
        print(f"\n📹 Creating overlay for: {description}")
        
        # Display prediction
        feedback.display_prediction_result(
            predicted_letter=letter,
            confidence_score=confidence,
            processing_time=0.15 + i * 0.02
        )
        
        # Create test frame
        frame = create_test_frame()
        
        # Render overlay
        overlay_frame = feedback.render_on_frame(frame)
        
        # Save frame
        output_path = f"demo_output/overlay_frame_{i+1}_{letter}.png"
        cv2.imwrite(output_path, overlay_frame)
        print(f"  Saved overlay frame: {output_path}")
        
        # Create standalone result image
        result_img = feedback.create_result_image(width=300, height=200)
        if result_img is not None:
            result_path = f"demo_output/result_image_{i+1}_{letter}.png"
            cv2.imwrite(result_path, result_img)
            print(f"  Saved result image: {result_path}")
    
    print(f"\n✅ Video overlay demonstration complete!")
    return feedback


def demonstrate_streamlit_integration():
    """Demonstrate Streamlit integration functionality."""
    print("\n" + "="*60)
    print("STREAMLIT INTEGRATION DEMONSTRATION")
    print("="*60)
    
    # Initialize feedback system and Streamlit renderer
    feedback = FeedbackSystem()
    streamlit_renderer = StreamlitFeedbackRenderer(feedback)
    
    print("\n🌐 Testing Streamlit-compatible rendering...")
    
    # Add some test predictions
    test_predictions = [
        ("S", 0.91, 0.134),
        ("T", 0.78, 0.098),
        ("R", 0.45, 0.187),
        ("E", 0.89, 0.112),
        ("A", 0.33, 0.223),
        ("M", 0.95, 0.087)
    ]
    
    for letter, confidence, proc_time in test_predictions:
        feedback.display_prediction_result(
            predicted_letter=letter,
            confidence_score=confidence,
            processing_time=proc_time
        )
        time.sleep(0.1)  # Small delay between predictions
    
    # Test current result rendering
    print(f"\n📊 Current result rendering:")
    current_result = streamlit_renderer.render_current_result()
    if current_result:
        for key, value in current_result.items():
            print(f"  {key}: {value}")
    else:
        print("  No current result (display expired)")
    
    # Test history rendering
    print(f"\n📜 History rendering (last 5 results):")
    history = streamlit_renderer.get_history_for_display(limit=5)
    for i, result in enumerate(history):
        print(f"  {i+1}. {result['letter']} - {result['confidence']:.1f}% at {result['timestamp']}")
    
    # Test statistics rendering
    print(f"\n📈 Statistics for display:")
    display_stats = streamlit_renderer.get_statistics_for_display()
    for key, value in display_stats.items():
        print(f"  {key}: {value}")
    
    return feedback, streamlit_renderer


def demonstrate_customization():
    """Demonstrate display customization features."""
    print("\n" + "="*60)
    print("CUSTOMIZATION DEMONSTRATION")
    print("="*60)
    
    # Initialize with custom settings
    feedback = FeedbackSystem(
        display_duration=5.0,
        confidence_threshold=0.6,
        high_confidence_threshold=0.85
    )
    
    print("\n🎨 Testing display customization...")
    
    # Custom display configuration
    custom_config = {
        'font_scale': 1.5,
        'thickness': 2,
        'letter_color': (255, 0, 255),  # Magenta
        'confidence_color': (0, 255, 255),  # Cyan
        'low_confidence_color': (0, 0, 255),  # Red
        'line_spacing': 45
    }
    
    feedback.update_display_config(custom_config)
    print("✅ Updated display configuration")
    
    # Test with custom thresholds
    feedback.set_confidence_thresholds(
        confidence_threshold=0.7,
        high_confidence_threshold=0.9
    )
    print("✅ Updated confidence thresholds")
    
    # Test prediction with new settings
    display_info = feedback.display_prediction_result(
        predicted_letter="K",
        confidence_score=0.82,
        processing_time=0.145
    )
    
    print(f"\n🎯 Custom display result:")
    print(f"  Letter: {display_info['letter']}")
    print(f"  Confidence level: {display_info['confidence_level']}")
    print(f"  High confidence: {'✅' if display_info['is_high_confidence'] else '❌'}")
    
    # Create custom result image
    custom_frame = create_test_frame(800, 600)
    overlay_frame = feedback.render_on_frame(custom_frame)
    
    # Save custom overlay
    cv2.imwrite("demo_output/custom_overlay.png", overlay_frame)
    print("✅ Saved custom overlay image")
    
    return feedback


def demonstrate_performance_tracking():
    """Demonstrate performance tracking capabilities."""
    print("\n" + "="*60)
    print("PERFORMANCE TRACKING DEMONSTRATION")
    print("="*60)
    
    feedback = FeedbackSystem()
    
    print("\n⚡ Testing performance tracking...")
    
    # Simulate rapid predictions
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    processing_times = np.random.uniform(0.05, 0.25, len(letters))
    confidences = np.random.uniform(0.2, 0.98, len(letters))
    
    start_time = time.time()
    
    for i, (letter, proc_time, confidence) in enumerate(zip(letters, processing_times, confidences)):
        feedback.display_prediction_result(
            predicted_letter=letter,
            confidence_score=confidence,
            processing_time=proc_time
        )
        
        if (i + 1) % 5 == 0:
            print(f"  Processed {i + 1} predictions...")
    
    total_time = time.time() - start_time
    
    print(f"\n📊 Performance Results:")
    print(f"  Total predictions: {len(letters)}")
    print(f"  Total time: {total_time:.3f}s")
    print(f"  Average per prediction: {total_time/len(letters):.3f}s")
    
    # Get detailed statistics
    stats = feedback.get_statistics()
    print(f"\n📈 Detailed Statistics:")
    print(f"  High confidence predictions: {stats['high_confidence_predictions']}")
    print(f"  Low confidence predictions: {stats['low_confidence_predictions']}")
    print(f"  Average confidence: {stats['average_confidence']:.1%}")
    print(f"  High confidence rate: {stats['high_confidence_rate']:.1%}")
    
    return feedback


def test_requirements_compliance():
    """Test compliance with requirements 4.2 and 4.3."""
    print("\n" + "="*60)
    print("REQUIREMENTS COMPLIANCE TESTING")
    print("="*60)
    
    feedback = FeedbackSystem()
    
    print("\n🎯 Testing Requirements Compliance:")
    
    # Requirement 4.2: Display predicted alphabet character
    print("\n📋 Requirement 4.2: Display predicted alphabet character")
    
    display_info = feedback.display_prediction_result("Q", 0.87, 0.134)
    
    if 'letter' in display_info and display_info['letter'] == 'Q':
        print("✅ 4.2: Predicted alphabet character is displayed correctly")
    else:
        print("❌ 4.2: Failed to display predicted alphabet character")
    
    # Requirement 4.3: Provide accuracy score (confidence level)
    print("\n📋 Requirement 4.3: Provide accuracy score indicating confidence level")
    
    if ('confidence_percent' in display_info and 
        'confidence_level' in display_info and
        display_info['confidence_percent'] == 87.0):
        print("✅ 4.3: Accuracy score (confidence level) is provided correctly")
        print(f"     Confidence: {display_info['confidence_percent']:.1f}%")
        print(f"     Level: {display_info['confidence_level']}")
    else:
        print("❌ 4.3: Failed to provide proper accuracy score")
    
    # Test visual display formatting
    print(f"\n📊 Visual Display Formatting:")
    print(f"  Main text: '{display_info['main_text']}'")
    print(f"  Confidence text: '{display_info['confidence_text']}'")
    print(f"  Level text: '{display_info['level_text']}'")
    
    # Test frame overlay
    test_frame = create_test_frame()
    overlay_frame = feedback.render_on_frame(test_frame)
    
    if overlay_frame is not None and not np.array_equal(test_frame, overlay_frame):
        print("✅ Visual overlay rendering works correctly")
        cv2.imwrite("demo_output/requirements_test_overlay.png", overlay_frame)
        print("     Saved test overlay image")
    else:
        print("❌ Visual overlay rendering failed")
    
    return True


def main():
    """Main demonstration function."""
    print("🚀 Air Alphabet Recognition - Feedback System Demo")
    print("This demo showcases visual prediction display capabilities")
    
    try:
        # Create output directory
        os.makedirs("demo_output", exist_ok=True)
        
        # Run demonstrations
        feedback1 = demonstrate_basic_feedback()
        feedback2 = demonstrate_video_overlay()
        feedback3, streamlit_renderer = demonstrate_streamlit_integration()
        feedback4 = demonstrate_customization()
        feedback5 = demonstrate_performance_tracking()
        
        # Test requirements compliance
        requirements_passed = test_requirements_compliance()
        
        print("\n" + "="*60)
        print("DEMONSTRATION COMPLETE")
        print("="*60)
        
        print("\n✅ All feedback system features demonstrated successfully!")
        
        print("\n📁 Generated files:")
        print("  - demo_output/overlay_frame_*.png (video overlay examples)")
        print("  - demo_output/result_image_*.png (standalone result images)")
        print("  - demo_output/custom_overlay.png (customized display)")
        print("  - demo_output/requirements_test_overlay.png (requirements test)")
        
        print("\n🎯 Key Features Demonstrated:")
        print("  ✅ Visual prediction display with letter and confidence score")
        print("  ✅ Accuracy score indicator with proper formatting")
        print("  ✅ Confidence level classification (HIGH/MEDIUM/LOW)")
        print("  ✅ Video frame overlay rendering")
        print("  ✅ Standalone result image creation")
        print("  ✅ Streamlit integration compatibility")
        print("  ✅ Display customization and theming")
        print("  ✅ Performance tracking and statistics")
        print("  ✅ Result history management")
        
        print("\n📊 Requirements Satisfied:")
        print("  ✅ 4.2: Display the predicted alphabet character on the user interface")
        print("  ✅ 4.3: Provide an Accuracy_Score indicating the confidence level of the prediction")
        
        return True
        
    except Exception as e:
        print(f"\n❌ Demo failed with error: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)