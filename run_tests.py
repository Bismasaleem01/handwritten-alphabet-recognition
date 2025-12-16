"""
Simple test runner for the Air Alphabet Recognition System.
Runs all unit tests and provides a summary report.
"""

import sys
import os

# Add current directory to path
sys.path.append(os.path.dirname(__file__))

def main():
    """Run all tests."""
    print("🧪 Air Alphabet Recognition - Test Suite")
    print("=" * 50)
    
    try:
        # Import and run all test suites
        from tests.test_core_functionality import run_core_tests
        from tests.test_image_preprocessing import run_preprocessing_tests
        
        print("Running Core Functionality Tests...")
        core_success = run_core_tests()
        
        print("\nRunning Image Preprocessing Tests...")
        preprocessing_success = run_preprocessing_tests()
        
        success = core_success and preprocessing_success
        
        if success:
            print("\n🎉 All tests completed successfully!")
            print("The hand detection and trajectory tracking components are ready.")
            return 0
        else:
            print("\n⚠️  Some tests failed. Please check the output above.")
            return 1
            
    except ImportError as e:
        print(f"❌ Error importing test modules: {e}")
        print("Make sure all dependencies are installed:")
        print("pip install -r requirements.txt")
        return 1
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)