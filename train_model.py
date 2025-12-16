"""
Training script for the Air Alphabet Recognition CNN model.
Use this script to train the model with collected data.
"""

import sys
import os
import argparse

# Add src directory to Python path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description='Train Air Alphabet Recognition Model')
    parser.add_argument('--data-dir', default='data/training', 
                       help='Directory containing training data')
    parser.add_argument('--model-dir', default='models/saved',
                       help='Directory to save trained models')
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=32,
                       help='Training batch size')
    parser.add_argument('--learning-rate', type=float, default=0.001,
                       help='Learning rate')
    parser.add_argument('--use-synthetic', action='store_true',
                       help='Use synthetic data for testing')
    parser.add_argument('--samples-per-class', type=int, default=100,
                       help='Samples per class for synthetic data')
    
    args = parser.parse_args()
    
    try:
        from models.training_pipeline import TrainingPipeline
        
        print("🚀 Starting Air Alphabet Model Training")
        print("=" * 42)
        
        # Initialize training pipeline
        pipeline = TrainingPipeline(
            data_dir=args.data_dir,
            model_dir=args.model_dir
        )
        
        # Update configuration
        pipeline.config.update({
            'epochs': args.epochs,
            'batch_size': args.batch_size,
            'learning_rate': args.learning_rate
        })
        
        print(f"Configuration:")
        print(f"- Data directory: {args.data_dir}")
        print(f"- Model directory: {args.model_dir}")
        print(f"- Epochs: {args.epochs}")
        print(f"- Batch size: {args.batch_size}")
        print(f"- Learning rate: {args.learning_rate}")
        
        # Load data
        if args.use_synthetic:
            print(f"\n📊 Generating synthetic data ({args.samples_per_class} per class)...")
            images, labels = pipeline.load_synthetic_data(args.samples_per_class)
        else:
            print(f"\n📊 Loading data from {args.data_dir}...")
            try:
                images, labels = pipeline.load_data_from_directory()
            except FileNotFoundError:
                print("❌ Training data not found!")
                print("Options:")
                print("1. Collect data: python src/utils/data_collector.py")
                print("2. Use synthetic data: python train_model.py --use-synthetic")
                return 1
        
        print(f"✓ Loaded {len(images)} images with {len(set(labels))} classes")
        
        # Prepare data
        print("\n🔄 Preparing data for training...")
        data = pipeline.prepare_data(images, labels)
        
        print(f"✓ Training samples: {len(data['X_train'])}")
        print(f"✓ Validation samples: {len(data['X_val'])}")
        print(f"✓ Classes: {data['num_classes']}")
        
        # Train model
        print(f"\n🧠 Training CNN model...")
        history = pipeline.train_model(data)
        
        # Show results
        print(f"\n📈 Training completed!")
        summary = pipeline.get_training_summary()
        
        print(f"Results:")
        print(f"- Epochs completed: {summary['epochs_completed']}")
        print(f"- Best validation accuracy: {summary['best_val_accuracy']:.4f}")
        print(f"- Final validation accuracy: {summary['final_val_accuracy']:.4f}")
        print(f"- Model parameters: {summary['model_parameters']:,}")
        
        # Plot training history
        print(f"\n📊 Generating training plots...")
        plot_path = os.path.join(args.model_dir, "training_history.png")
        pipeline.plot_training_history(save_path=plot_path)
        
        print(f"✅ Training complete! Model saved in {args.model_dir}")
        
        return 0
        
    except ImportError as e:
        print(f"❌ Error: {e}")
        print("Please install TensorFlow: pip install tensorflow")
        return 1
    except Exception as e:
        print(f"❌ Training failed: {e}")
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)