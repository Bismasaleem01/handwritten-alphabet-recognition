"""
Training pipeline for the Air Alphabet Recognition CNN model.
Handles data loading, preprocessing, training, and model persistence.
"""

import tensorflow as tf
from tensorflow import keras
import numpy as np
import os
import json
import cv2
from typing import Tuple, List, Dict, Optional, Union
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TrainingPipeline:
    """
    Complete training pipeline for the AlphabetClassifier.
    
    Handles data loading, preprocessing, augmentation, training,
    validation, and model saving with comprehensive monitoring.
    """
    
    def __init__(self, 
                 data_dir: str = "data/training",
                 model_dir: str = "models/saved",
                 logs_dir: str = "logs/training"):
        """
        Initialize the training pipeline.
        
        Args:
            data_dir: Directory containing training data
            model_dir: Directory to save trained models
            logs_dir: Directory for training logs and metrics
        """
        self.data_dir = data_dir
        self.model_dir = model_dir
        self.logs_dir = logs_dir
        
        # Create directories
        os.makedirs(self.model_dir, exist_ok=True)
        os.makedirs(self.logs_dir, exist_ok=True)
        
        # Training configuration
        self.config = {
            'image_size': (64, 64),
            'batch_size': 32,
            'epochs': 50,
            'validation_split': 0.2,
            'learning_rate': 0.001,
            'early_stopping_patience': 10,
            'reduce_lr_patience': 5,
            'class_weight_balance': True,
            'data_augmentation': True
        }
        
        # Training state
        self.model = None
        self.training_history = None
        self.class_names = None
        self.class_weights = None
        
        # Data augmentation
        self.data_augmentation = self._create_data_augmentation()
    
    def _create_data_augmentation(self) -> keras.Sequential:
        """
        Create data augmentation pipeline.
        
        Returns:
            Keras Sequential model for data augmentation
        """
        return keras.Sequential([
            keras.layers.RandomRotation(0.1),  # ±18 degrees
            keras.layers.RandomTranslation(0.1, 0.1),  # ±10% translation
            keras.layers.RandomZoom(0.1),  # ±10% zoom
            keras.layers.RandomContrast(0.1),  # ±10% contrast
        ])
    
    def load_data_from_directory(self, data_dir: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load training data from directory structure.
        
        Args:
            data_dir: Directory containing image data (uses default if None)
            
        Returns:
            Tuple of (images, labels) arrays
        """
        if data_dir is None:
            data_dir = self.data_dir
        
        images_dir = os.path.join(data_dir, "images")
        
        if not os.path.exists(images_dir):
            raise FileNotFoundError(f"Images directory not found: {images_dir}")
        
        images = []
        labels = []
        
        logger.info(f"Loading data from {images_dir}")
        
        # Load all image files
        for filename in os.listdir(images_dir):
            if filename.endswith(('.png', '.jpg', '.jpeg')):
                # Extract letter from filename (assumes format: letter_timestamp.png)
                letter = filename.split('_')[0]
                
                # Load and preprocess image
                image_path = os.path.join(images_dir, filename)
                image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
                
                if image is not None:
                    # Resize to target size
                    image = cv2.resize(image, self.config['image_size'])
                    # Normalize to [0, 1]
                    image = image.astype(np.float32) / 255.0
                    
                    images.append(image)
                    labels.append(letter)
        
        if not images:
            raise ValueError(f"No valid images found in {images_dir}")
        
        # Convert to numpy arrays
        images = np.array(images)
        labels = np.array(labels)
        
        # Add channel dimension for CNN
        if len(images.shape) == 3:
            images = np.expand_dims(images, axis=-1)
        
        logger.info(f"Loaded {len(images)} images with {len(np.unique(labels))} unique labels")
        
        return images, labels
    
    def load_synthetic_data(self, samples_per_class: int = 100) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate synthetic training data for testing.
        
        Args:
            samples_per_class: Number of synthetic samples per letter
            
        Returns:
            Tuple of (images, labels) arrays
        """
        import string
        
        logger.info(f"Generating synthetic data: {samples_per_class} samples per class")
        
        # Create alphabet classes
        alphabet = list(string.ascii_uppercase) + list(string.ascii_lowercase)
        
        images = []
        labels = []
        
        for letter in alphabet:
            for _ in range(samples_per_class):
                # Generate random trajectory-like image
                image = self._generate_synthetic_letter_image()
                images.append(image)
                labels.append(letter)
        
        images = np.array(images)
        labels = np.array(labels)
        
        # Add channel dimension
        images = np.expand_dims(images, axis=-1)
        
        logger.info(f"Generated {len(images)} synthetic images")
        
        return images, labels
    
    def _generate_synthetic_letter_image(self) -> np.ndarray:
        """
        Generate a synthetic letter-like image.
        
        Returns:
            64x64 grayscale image
        """
        image = np.zeros(self.config['image_size'], dtype=np.float32)
        
        # Generate random strokes
        num_strokes = np.random.randint(1, 4)
        
        for _ in range(num_strokes):
            # Random start and end points
            start_x = np.random.randint(10, 54)
            start_y = np.random.randint(10, 54)
            end_x = np.random.randint(10, 54)
            end_y = np.random.randint(10, 54)
            
            # Draw line
            cv2.line(image, (start_x, start_y), (end_x, end_y), 1.0, 2)
        
        # Add some noise
        noise = np.random.normal(0, 0.05, image.shape)
        image = np.clip(image + noise, 0, 1)
        
        return image
    
    def prepare_data(self, 
                    images: np.ndarray, 
                    labels: np.ndarray,
                    validation_split: Optional[float] = None) -> Dict:
        """
        Prepare data for training with train/validation split.
        
        Args:
            images: Input images array
            labels: Labels array
            validation_split: Validation split ratio (uses config if None)
            
        Returns:
            Dictionary with prepared data splits
        """
        if validation_split is None:
            validation_split = self.config['validation_split']
        
        # Get unique class names
        self.class_names = sorted(list(set(labels)))
        num_classes = len(self.class_names)
        
        logger.info(f"Preparing data for {num_classes} classes")
        
        # Create class mapping
        class_to_index = {name: idx for idx, name in enumerate(self.class_names)}
        
        # Convert string labels to integers
        label_indices = np.array([class_to_index[label] for label in labels])
        
        # Convert to categorical
        labels_categorical = keras.utils.to_categorical(label_indices, num_classes)
        
        # Train/validation split
        X_train, X_val, y_train, y_val = train_test_split(
            images, labels_categorical,
            test_size=validation_split,
            stratify=label_indices,
            random_state=42
        )
        
        # Calculate class weights for balanced training
        if self.config['class_weight_balance']:
            class_weights = compute_class_weight(
                'balanced',
                classes=np.unique(label_indices),
                y=label_indices
            )
            self.class_weights = {i: weight for i, weight in enumerate(class_weights)}
        
        logger.info(f"Training set: {len(X_train)} samples")
        logger.info(f"Validation set: {len(X_val)} samples")
        
        return {
            'X_train': X_train,
            'X_val': X_val,
            'y_train': y_train,
            'y_val': y_val,
            'class_names': self.class_names,
            'num_classes': num_classes
        }
    
    def create_model(self, num_classes: int) -> keras.Model:
        """
        Create the CNN model for training.
        
        Args:
            num_classes: Number of output classes
            
        Returns:
            Compiled Keras model
        """
        from .alphabet_classifier import AlphabetClassifier
        
        # Create classifier instance
        classifier = AlphabetClassifier(
            input_shape=(*self.config['image_size'], 1),
            num_classes=num_classes
        )
        
        # Create and compile model
        model = classifier.create_model()
        
        # Update optimizer with custom learning rate
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.config['learning_rate']),
            loss='categorical_crossentropy',
            metrics=['accuracy', 'top_3_accuracy']
        )
        
        self.model = model
        return model
    
    def create_callbacks(self, model_name: str) -> List[keras.callbacks.Callback]:
        """
        Create training callbacks.
        
        Args:
            model_name: Name for saving model checkpoints
            
        Returns:
            List of Keras callbacks
        """
        callbacks = [
            # Early stopping
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=self.config['early_stopping_patience'],
                restore_best_weights=True,
                verbose=1
            ),
            
            # Reduce learning rate on plateau
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=self.config['reduce_lr_patience'],
                min_lr=1e-7,
                verbose=1
            ),
            
            # Model checkpoint
            keras.callbacks.ModelCheckpoint(
                filepath=os.path.join(self.model_dir, f"{model_name}_best.keras"),
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            ),
            
            # CSV logger
            keras.callbacks.CSVLogger(
                filename=os.path.join(self.logs_dir, f"{model_name}_training.csv"),
                append=True
            ),
            
            # TensorBoard logging
            keras.callbacks.TensorBoard(
                log_dir=os.path.join(self.logs_dir, f"tensorboard_{model_name}"),
                histogram_freq=1,
                write_graph=True
            )
        ]
        
        return callbacks
    
    def train_model(self, 
                   data: Dict,
                   model_name: Optional[str] = None,
                   use_augmentation: Optional[bool] = None) -> keras.callbacks.History:
        """
        Train the CNN model.
        
        Args:
            data: Prepared data dictionary from prepare_data()
            model_name: Name for model saving (auto-generated if None)
            use_augmentation: Whether to use data augmentation (uses config if None)
            
        Returns:
            Training history object
        """
        if model_name is None:
            model_name = f"alphabet_model_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        if use_augmentation is None:
            use_augmentation = self.config['data_augmentation']
        
        # Create model
        model = self.create_model(data['num_classes'])
        
        # Create callbacks
        callbacks = self.create_callbacks(model_name)
        
        # Prepare training data
        X_train = data['X_train']
        y_train = data['y_train']
        
        # Apply data augmentation if enabled
        if use_augmentation:
            logger.info("Using data augmentation")
            # Create augmented dataset
            train_dataset = tf.data.Dataset.from_tensor_slices((X_train, y_train))
            train_dataset = train_dataset.map(
                lambda x, y: (self.data_augmentation(x, training=True), y),
                num_parallel_calls=tf.data.AUTOTUNE
            )
            train_dataset = train_dataset.batch(self.config['batch_size'])
            train_dataset = train_dataset.prefetch(tf.data.AUTOTUNE)
        else:
            train_dataset = None
        
        logger.info(f"Starting training: {model_name}")
        logger.info(f"Epochs: {self.config['epochs']}, Batch size: {self.config['batch_size']}")
        
        # Train model
        if train_dataset is not None:
            # Train with augmentation
            history = model.fit(
                train_dataset,
                epochs=self.config['epochs'],
                validation_data=(data['X_val'], data['y_val']),
                callbacks=callbacks,
                class_weight=self.class_weights,
                verbose=1
            )
        else:
            # Train without augmentation
            history = model.fit(
                X_train, y_train,
                batch_size=self.config['batch_size'],
                epochs=self.config['epochs'],
                validation_data=(data['X_val'], data['y_val']),
                callbacks=callbacks,
                class_weight=self.class_weights,
                verbose=1
            )
        
        self.training_history = history
        
        # Save final model
        final_model_path = os.path.join(self.model_dir, f"{model_name}_final.keras")
        model.save(final_model_path)
        
        # Save training configuration
        self._save_training_config(model_name, data)
        
        logger.info(f"Training completed. Model saved as: {model_name}")
        
        return history
    
    def _save_training_config(self, model_name: str, data: Dict):
        """Save training configuration and metadata."""
        config_data = {
            'model_name': model_name,
            'training_config': self.config,
            'class_names': data['class_names'],
            'num_classes': data['num_classes'],
            'training_samples': len(data['X_train']),
            'validation_samples': len(data['X_val']),
            'timestamp': datetime.now().isoformat()
        }
        
        config_path = os.path.join(self.model_dir, f"{model_name}_config.json")
        with open(config_path, 'w') as f:
            json.dump(config_data, f, indent=2)
    
    def plot_training_history(self, save_path: Optional[str] = None):
        """
        Plot training history metrics.
        
        Args:
            save_path: Path to save the plot (optional)
        """
        if self.training_history is None:
            logger.warning("No training history available")
            return
        
        history = self.training_history.history
        
        # Create subplots
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle('Training History', fontsize=16)
        
        # Plot accuracy
        axes[0, 0].plot(history['accuracy'], label='Training Accuracy')
        axes[0, 0].plot(history['val_accuracy'], label='Validation Accuracy')
        axes[0, 0].set_title('Model Accuracy')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Plot loss
        axes[0, 1].plot(history['loss'], label='Training Loss')
        axes[0, 1].plot(history['val_loss'], label='Validation Loss')
        axes[0, 1].set_title('Model Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Plot top-3 accuracy if available
        if 'top_3_accuracy' in history:
            axes[1, 0].plot(history['top_3_accuracy'], label='Training Top-3 Accuracy')
            axes[1, 0].plot(history['val_top_3_accuracy'], label='Validation Top-3 Accuracy')
            axes[1, 0].set_title('Top-3 Accuracy')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Top-3 Accuracy')
            axes[1, 0].legend()
            axes[1, 0].grid(True)
        
        # Plot learning rate if available
        if 'lr' in history:
            axes[1, 1].plot(history['lr'])
            axes[1, 1].set_title('Learning Rate')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Learning Rate')
            axes[1, 1].set_yscale('log')
            axes[1, 1].grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Training history plot saved to: {save_path}")
        
        plt.show()
    
    def evaluate_model(self, test_data: Tuple[np.ndarray, np.ndarray]) -> Dict:
        """
        Evaluate trained model on test data.
        
        Args:
            test_data: Tuple of (test_images, test_labels)
            
        Returns:
            Dictionary with evaluation metrics
        """
        if self.model is None:
            raise ValueError("No trained model available")
        
        X_test, y_test = test_data
        
        # Prepare test labels
        if isinstance(y_test[0], str):
            # Convert string labels to categorical
            class_to_index = {name: idx for idx, name in enumerate(self.class_names)}
            label_indices = np.array([class_to_index[label] for label in y_test])
            y_test = keras.utils.to_categorical(label_indices, len(self.class_names))
        
        # Evaluate model
        results = self.model.evaluate(X_test, y_test, verbose=0)
        
        # Create results dictionary
        metrics = {}
        for i, metric_name in enumerate(self.model.metrics_names):
            metrics[metric_name] = float(results[i])
        
        logger.info(f"Test evaluation: {metrics}")
        
        return metrics
    
    def get_training_summary(self) -> Dict:
        """
        Get comprehensive training summary.
        
        Returns:
            Dictionary with training information
        """
        if self.training_history is None:
            return {"status": "No training completed"}
        
        history = self.training_history.history
        
        return {
            'epochs_completed': len(history['loss']),
            'best_val_accuracy': max(history['val_accuracy']),
            'best_val_loss': min(history['val_loss']),
            'final_train_accuracy': history['accuracy'][-1],
            'final_val_accuracy': history['val_accuracy'][-1],
            'training_config': self.config,
            'class_names': self.class_names,
            'model_parameters': self.model.count_params() if self.model else None
        }