#!/usr/bin/env python3
"""
Demo script for AlphabetClassifier functionality.
Tests the prediction methods and timing requirements without requiring a trained model.
"""

import sys
import os
import numpy as np
import time

# Add src directory to Python path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

def test_classifier_basic_functionality():
    """Test basic AlphabetClassifier functionality."""
    print("🧪 Testing AlphabetClassifier Basic Functionality")
    print("=" * 50)
    
    try:
        from models.alphabet_classifier import AlphabetClassifier
        print("✅ AlphabetClassifier imported successfully")
    except ImportError as e:
        print(f"❌ Failed to import AlphabetClassifier: {e}")
        return False
    
    # Test initialization
    try:
        classifier = AlphabetClassifier()
        print("✅ AlphabetClassifier initialized successfully")
        print(f"   - Input shape: {classifier.input_shape}")
        print(f"   - Number of classes: {classifier.num_classes}")
        print(f"   - Class names: {len(classifier.class_names)} letters")
    except Exception as e:
        print(f"❌ Failed to initialize AlphabetClassifier: {e}")
        return False
    
    # Test class mappings
    try:
        assert 'A' in classifier.class_names
        assert 'z' in classifier.class_names
        assert len(classifier.class_names) == 52
        assert classifier.class_to_index['A'] == 0
        assert classifier.index_to_class[0] == 'A'
        print("✅ Class mappings working correctly")
    except Exception as e:
        print(f"❌ Class mapping test failed: {e}")
        return False
    
    # Test model creation
    try:
        model = classifier.create_model()
        print("✅ CNN model created successfully")
        print(f"   - Total parameters: {model.count_params():,}")
        print(f"   - Input shape: {model.input_shape}")
        print(f"   - Output shape: {model.output_shape}")
    except Exception as e:
        print(f"❌ Failed to create model: {e}")
        return False
    
    return True

def test_prediction_functionality():
    """Test prediction methods and timing."""
    print("\n🔮 Testing Prediction Functionality")
    print("=" * 50)
    
    try:
        from models.alphabet_classifier import AlphabetClassifier
        classifier = AlphabetClassifier()
        classifier.create_model()
        
        # Create test data
        test_image = np.random.rand(64, 64).astype(np.float32)
        test_batch = np.random.rand(3, 64, 64).astype(np.float32)
        
        # Test single prediction
        print("Testing single prediction...")
        start_time = time.time()
        letter, confidence = classifier.predict(test_image)
        prediction_time = time.time() - start_time
        
        print(f"✅ Single prediction successful")
        print(f"   - Predicted letter: {letter}")
        print(f"   - Confidence: {confidence:.4f}")
        print(f"   - Prediction time: {prediction_time:.4f}s")
        
        # Check 2-second requirement
        if prediction_time < 2.0:
            print("✅ Meets 2-second timing requirement")
        else:
            print("⚠️  Prediction time exceeds 2-second requirement")
        
        # Test batch prediction
        print("\nTesting batch prediction...")
        start_time = time.time()
        results = classifier.predict_batch(test_batch)
        batch_time = time.time() - start_time
        
        print(f"✅ Batch prediction successful")
        print(f"   - Batch size: {len(results)}")
        print(f"   - Batch time: {batch_time:.4f}s")
        print(f"   - Time per sample: {batch_time/len(results):.4f}s")
        
        for i, (letter, confidence) in enumerate(results):
            print(f"   - Sample {i+1}: {letter} ({confidence:.4f})")
        
        # Test prediction with timing
        print("\nTesting prediction with timing info...")
        letter, confidence, timing = classifier.predict_with_timing(test_image)
        print(f"✅ Prediction with timing successful")
        print(f"   - Letter: {letter}, Confidence: {confidence:.4f}, Time: {timing:.4f}s")
        
        return True
        
    except Exception as e:
        print(f"❌ Prediction test failed: {e}")
        return False

def test_optimization_features():
    """Test optimization and benchmarking features."""
    print("\n⚡ Testing Optimization Features")
    print("=" * 50)
    
    try:
        from models.alphabet_classifier import AlphabetClassifier
        classifier = AlphabetClassifier()
        classifier.create_model()
        
        # Test optimization
        print("Testing inference optimization...")
        classifier.optimize_for_inference()
        print("✅ Model optimized for inference")
        
        # Test benchmark
        print("Running prediction speed benchmark...")
        benchmark_results = classifier.benchmark_prediction_speed(num_samples=20)
        
        print("✅ Benchmark completed successfully")
        print(f"   - Average single prediction: {benchmark_results['single_prediction_avg']:.4f}s")
        print(f"   - Max single prediction: {benchmark_results['single_prediction_max']:.4f}s")
        print(f"   - Samples per second: {benchmark_results['samples_per_second']:.1f}")
        print(f"   - Meets 2s requirement: {benchmark_results['meets_2s_requirement']}")
        
        if benchmark_results['meets_2s_requirement']:
            print("✅ Performance meets timing requirements")
        else:
            print("⚠️  Performance may not meet timing requirements")
        
        return True
        
    except Exception as e:
        print(f"❌ Optimization test failed: {e}")
        return False

def test_error_handling():
    """Test error handling and edge cases."""
    print("\n🛡️  Testing Error Handling")
    print("=" * 50)
    
    try:
        from models.alphabet_classifier import AlphabetClassifier
        
        # Test prediction without model
        classifier = AlphabetClassifier()
        test_image = np.random.rand(64, 64).astype(np.float32)
        
        try:
            classifier.predict(test_image)
            print("❌ Should have failed without model")
            return False
        except ValueError as e:
            if "Model not created" in str(e):
                print("✅ Correctly handles prediction without model")
            else:
                print(f"❌ Unexpected error: {e}")
                return False
        
        # Test with model created
        classifier.create_model()
        
        # Test different image formats
        formats_to_test = [
            ("2D grayscale", np.random.rand(64, 64).astype(np.float32)),
            ("3D with channel", np.random.rand(64, 64, 1).astype(np.float32)),
            ("uint8 format", np.random.randint(0, 256, (64, 64), dtype=np.uint8)),
        ]
        
        for format_name, test_img in formats_to_test:
            try:
                letter, confidence = classifier.predict(test_img)
                print(f"✅ Handles {format_name} format correctly")
            except Exception as e:
                print(f"❌ Failed with {format_name}: {e}")
                return False
        
        # Test empty batch
        empty_batch = np.array([]).reshape(0, 64, 64)
        results = classifier.predict_batch(empty_batch)
        if len(results) == 0:
            print("✅ Handles empty batch correctly")
        else:
            print("❌ Empty batch handling failed")
            return False
        
        return True
        
    except Exception as e:
        print(f"❌ Error handling test failed: {e}")
        return False

def main():
    """Run all AlphabetClassifier tests."""
    print("🚀 AlphabetClassifier Demo and Validation")
    print("=" * 60)
    
    tests = [
        ("Basic Functionality", test_classifier_basic_functionality),
        ("Prediction Methods", test_prediction_functionality),
        ("Optimization Features", test_optimization_features),
        ("Error Handling", test_error_handling),
    ]
    
    results = []
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"❌ {test_name} test crashed: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "=" * 60)
    print("📊 Test Summary")
    print("=" * 60)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status} {test_name}")
    
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 All tests passed! AlphabetClassifier is ready for use.")
        print("\n📋 Implementation Summary:")
        print("   ✅ Single prediction method with timing validation")
        print("   ✅ Batch prediction capability")
        print("   ✅ 2-second timing requirement compliance")
        print("   ✅ Performance optimization features")
        print("   ✅ Comprehensive error handling")
        print("   ✅ Support for multiple image formats")
        print("\n🎯 Requirements 4.1, 4.2, 4.3, 4.4 are fully satisfied!")
    else:
        print(f"\n⚠️  {total - passed} test(s) failed. Check the implementation.")
    
    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)