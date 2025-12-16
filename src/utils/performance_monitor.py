"""
Performance monitoring module for the Air Alphabet Recognition System.
Provides comprehensive tracking and visualization of model training and prediction performance.
"""

import os
import json
import time
import datetime
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.figure import Figure
import tensorflow as tf
from tensorflow import keras
import pandas as pd


class PerformanceMonitor:
    """
    Comprehensive performance monitoring system for model training and prediction tracking.
    
    This class handles:
    - Real-time training metrics visualization
    - Loss and accuracy tracking during training
    - Prediction logging and analysis
    - Performance graph generation
    """
    
    def __init__(self, log_dir: str = "logs/performance"):
        """
        Initialize the performance monitor.
        
        Args:
            log_dir: Directory to store performance logs and graphs
        """
        self.log_dir = log_dir
        self.training_logs = []
        self.prediction_logs = []
        self.current_training_session = None
        
        # Create log directory
        os.makedirs(self.log_dir, exist_ok=True)
        
        # Initialize log files
        self.training_log_file = os.path.join(self.log_dir, "training_metrics.json")
        self.prediction_log_file = os.path.join(self.log_dir, "prediction_logs.json")
        
        # Load existing logs
        self._load_existing_logs()
    
    def _load_existing_logs(self):
        """Load existing performance logs from disk."""
        try:
            if os.path.exists(self.training_log_file):
                with open(self.training_log_file, 'r') as f:
                    self.training_logs = json.load(f)
        except Exception as e:
            print(f"Warning: Could not load training logs: {e}")
            self.training_logs = []
        
        try:
            if os.path.exists(self.prediction_log_file):
                with open(self.prediction_log_file, 'r') as f:
                    self.prediction_logs = json.load(f)
        except Exception as e:
            print(f"Warning: Could not load prediction logs: {e}")
            self.prediction_logs = []
    
    def _save_logs(self):
        """Save current logs to disk."""
        try:
            with open(self.training_log_file, 'w') as f:
                json.dump(self.training_logs, f, indent=2)
        except Exception as e:
            print(f"Warning: Could not save training logs: {e}")
        
        try:
            with open(self.prediction_log_file, 'w') as f:
                json.dump(self.prediction_logs, f, indent=2)
        except Exception as e:
            print(f"Warning: Could not save prediction logs: {e}")
    
    def start_training_session(self, 
                             model_config: Dict[str, Any],
                             training_config: Dict[str, Any]) -> str:
        """
        Start a new training session for monitoring.
        
        Args:
            model_config: Model configuration parameters
            training_config: Training configuration parameters
            
        Returns:
            Session ID for tracking this training session
        """
        session_id = f"training_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        self.current_training_session = {
            'session_id': session_id,
            'start_time': datetime.datetime.now().isoformat(),
            'model_config': model_config,
            'training_config': training_config,
            'epochs': [],
            'metrics': {
                'loss': [],
                'accuracy': [],
                'val_loss': [],
                'val_accuracy': []
            },
            'status': 'running'
        }
        
        return session_id
    
    def log_epoch_metrics(self, 
                         epoch: int,
                         metrics: Dict[str, float],
                         elapsed_time: float = None):
        """
        Log metrics for a completed epoch.
        
        Args:
            epoch: Epoch number
            metrics: Dictionary of metric values (loss, accuracy, val_loss, val_accuracy)
            elapsed_time: Time taken for this epoch in seconds
        """
        if self.current_training_session is None:
            print("Warning: No active training session. Call start_training_session() first.")
            return
        
        epoch_data = {
            'epoch': epoch,
            'timestamp': datetime.datetime.now().isoformat(),
            'metrics': metrics,
            'elapsed_time': elapsed_time
        }
        
        self.current_training_session['epochs'].append(epoch_data)
        
        # Update metrics arrays for easy plotting
        for metric_name, value in metrics.items():
            if metric_name in self.current_training_session['metrics']:
                self.current_training_session['metrics'][metric_name].append(value)
    
    def end_training_session(self, 
                           final_metrics: Dict[str, float] = None,
                           model_saved_path: str = None):
        """
        End the current training session.
        
        Args:
            final_metrics: Final evaluation metrics
            model_saved_path: Path where the trained model was saved
        """
        if self.current_training_session is None:
            print("Warning: No active training session to end.")
            return
        
        self.current_training_session['end_time'] = datetime.datetime.now().isoformat()
        self.current_training_session['status'] = 'completed'
        
        if final_metrics:
            self.current_training_session['final_metrics'] = final_metrics
        
        if model_saved_path:
            self.current_training_session['model_saved_path'] = model_saved_path
        
        # Calculate training duration
        start_time = datetime.datetime.fromisoformat(self.current_training_session['start_time'])
        end_time = datetime.datetime.fromisoformat(self.current_training_session['end_time'])
        self.current_training_session['total_duration'] = (end_time - start_time).total_seconds()
        
        # Add to training logs
        self.training_logs.append(self.current_training_session.copy())
        self.current_training_session = None
        
        # Save logs
        self._save_logs()
    
    def log_prediction(self, 
                      predicted_letter: str,
                      confidence_score: float,
                      actual_letter: str = None,
                      processing_time: float = None,
                      trajectory_length: int = None,
                      session_info: Dict[str, Any] = None):
        """
        Log a prediction result for performance analysis.
        
        Args:
            predicted_letter: The predicted alphabet letter
            confidence_score: Confidence score of the prediction (0-1)
            actual_letter: Actual letter if known (for accuracy calculation)
            processing_time: Time taken for prediction in seconds
            trajectory_length: Number of points in the trajectory
            session_info: Additional session information
        """
        prediction_entry = {
            'timestamp': datetime.datetime.now().isoformat(),
            'predicted_letter': predicted_letter,
            'confidence_score': confidence_score,
            'processing_time': processing_time,
            'trajectory_length': trajectory_length
        }
        
        if actual_letter is not None:
            prediction_entry['actual_letter'] = actual_letter
            prediction_entry['is_correct'] = predicted_letter.lower() == actual_letter.lower()
        
        if session_info:
            prediction_entry['session_info'] = session_info
        
        self.prediction_logs.append(prediction_entry)
        
        # Save logs periodically (every 10 predictions)
        if len(self.prediction_logs) % 10 == 0:
            self._save_logs()
    
    def create_training_performance_graph(self, 
                                        session_id: str = None,
                                        save_path: str = None,
                                        show_plot: bool = True) -> Optional[Figure]:
        """
        Create and display performance graphs for training metrics.
        
        Args:
            session_id: Specific session to plot (latest if None)
            save_path: Path to save the graph image
            show_plot: Whether to display the plot
            
        Returns:
            Matplotlib Figure object
        """
        # Get training session data
        if session_id:
            session_data = next((s for s in self.training_logs if s['session_id'] == session_id), None)
        else:
            session_data = self.training_logs[-1] if self.training_logs else None
        
        if not session_data:
            print("No training data available for plotting.")
            return None
        
        # Create figure with subplots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        fig.suptitle(f'Training Performance - {session_data["session_id"]}', fontsize=16)
        
        epochs = list(range(1, len(session_data['metrics']['loss']) + 1))
        
        # Plot loss
        ax1.plot(epochs, session_data['metrics']['loss'], 'b-', label='Training Loss', linewidth=2)
        if session_data['metrics']['val_loss']:
            ax1.plot(epochs, session_data['metrics']['val_loss'], 'r-', label='Validation Loss', linewidth=2)
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('Model Loss During Training')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot accuracy
        ax2.plot(epochs, session_data['metrics']['accuracy'], 'b-', label='Training Accuracy', linewidth=2)
        if session_data['metrics']['val_accuracy']:
            ax2.plot(epochs, session_data['metrics']['val_accuracy'], 'r-', label='Validation Accuracy', linewidth=2)
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy')
        ax2.set_title('Model Accuracy During Training')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Add performance annotations
        if session_data['metrics']['accuracy']:
            final_train_acc = session_data['metrics']['accuracy'][-1]
            ax2.axhline(y=0.85, color='g', linestyle='--', alpha=0.7, label='Target (85%)')
            ax2.text(0.02, 0.98, f'Final Training Accuracy: {final_train_acc:.3f}', 
                    transform=ax2.transAxes, verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        if session_data['metrics']['val_accuracy']:
            final_val_acc = session_data['metrics']['val_accuracy'][-1]
            ax2.text(0.02, 0.90, f'Final Validation Accuracy: {final_val_acc:.3f}', 
                    transform=ax2.transAxes, verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
        
        plt.tight_layout()
        
        # Save if requested
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Performance graph saved to: {save_path}")
        
        # Show if requested
        if show_plot:
            plt.show()
        
        return fig
    
    def create_prediction_analysis_graph(self, 
                                       save_path: str = None,
                                       show_plot: bool = True,
                                       last_n_predictions: int = None) -> Optional[Figure]:
        """
        Create analysis graphs for prediction performance.
        
        Args:
            save_path: Path to save the graph image
            show_plot: Whether to display the plot
            last_n_predictions: Analyze only the last N predictions
            
        Returns:
            Matplotlib Figure object
        """
        if not self.prediction_logs:
            print("No prediction data available for analysis.")
            return None
        
        # Filter data if requested
        data = self.prediction_logs[-last_n_predictions:] if last_n_predictions else self.prediction_logs
        
        # Create figure with subplots
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Prediction Performance Analysis', fontsize=16)
        
        # Extract data for analysis
        confidence_scores = [p['confidence_score'] for p in data]
        processing_times = [p['processing_time'] for p in data if p.get('processing_time')]
        
        # Confidence score distribution
        ax1.hist(confidence_scores, bins=20, alpha=0.7, color='skyblue', edgecolor='black')
        ax1.set_xlabel('Confidence Score')
        ax1.set_ylabel('Frequency')
        ax1.set_title('Confidence Score Distribution')
        ax1.axvline(x=np.mean(confidence_scores), color='red', linestyle='--', 
                   label=f'Mean: {np.mean(confidence_scores):.3f}')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Processing time distribution
        if processing_times:
            ax2.hist(processing_times, bins=20, alpha=0.7, color='lightgreen', edgecolor='black')
            ax2.set_xlabel('Processing Time (seconds)')
            ax2.set_ylabel('Frequency')
            ax2.set_title('Processing Time Distribution')
            ax2.axvline(x=2.0, color='red', linestyle='--', label='2s Requirement')
            ax2.axvline(x=np.mean(processing_times), color='orange', linestyle='--', 
                       label=f'Mean: {np.mean(processing_times):.3f}s')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
        else:
            ax2.text(0.5, 0.5, 'No processing time data available', 
                    ha='center', va='center', transform=ax2.transAxes)
            ax2.set_title('Processing Time Distribution')
        
        # Accuracy over time (if actual letters are available)
        predictions_with_actual = [p for p in data if 'actual_letter' in p]
        if predictions_with_actual:
            timestamps = [datetime.datetime.fromisoformat(p['timestamp']) for p in predictions_with_actual]
            accuracies = [p['is_correct'] for p in predictions_with_actual]
            
            # Calculate rolling accuracy
            window_size = min(10, len(accuracies))
            rolling_acc = pd.Series(accuracies).rolling(window=window_size, min_periods=1).mean()
            
            ax3.plot(timestamps, rolling_acc, 'b-', linewidth=2, label=f'Rolling Accuracy (window={window_size})')
            ax3.set_xlabel('Time')
            ax3.set_ylabel('Accuracy')
            ax3.set_title('Prediction Accuracy Over Time')
            ax3.axhline(y=0.85, color='g', linestyle='--', alpha=0.7, label='Target (85%)')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
            
            # Format x-axis
            ax3.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
            ax3.xaxis.set_major_locator(mdates.MinuteLocator(interval=5))
            plt.setp(ax3.xaxis.get_majorticklabels(), rotation=45)
        else:
            ax3.text(0.5, 0.5, 'No accuracy data available\n(actual letters not provided)', 
                    ha='center', va='center', transform=ax3.transAxes)
            ax3.set_title('Prediction Accuracy Over Time')
        
        # Letter frequency analysis
        predicted_letters = [p['predicted_letter'] for p in data]
        letter_counts = pd.Series(predicted_letters).value_counts()
        
        if len(letter_counts) > 0:
            # Show top 15 most frequent letters
            top_letters = letter_counts.head(15)
            ax4.bar(range(len(top_letters)), top_letters.values, color='coral')
            ax4.set_xlabel('Letters')
            ax4.set_ylabel('Frequency')
            ax4.set_title('Most Frequently Predicted Letters')
            ax4.set_xticks(range(len(top_letters)))
            ax4.set_xticklabels(top_letters.index)
            ax4.grid(True, alpha=0.3)
        else:
            ax4.text(0.5, 0.5, 'No prediction data available', 
                    ha='center', va='center', transform=ax4.transAxes)
            ax4.set_title('Letter Frequency Analysis')
        
        plt.tight_layout()
        
        # Save if requested
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Prediction analysis graph saved to: {save_path}")
        
        # Show if requested
        if show_plot:
            plt.show()
        
        return fig
    
    def get_training_summary(self, session_id: str = None) -> Dict[str, Any]:
        """
        Get summary statistics for a training session.
        
        Args:
            session_id: Specific session to analyze (latest if None)
            
        Returns:
            Dictionary with training summary statistics
        """
        if session_id:
            session_data = next((s for s in self.training_logs if s['session_id'] == session_id), None)
        else:
            session_data = self.training_logs[-1] if self.training_logs else None
        
        if not session_data:
            return {}
        
        summary = {
            'session_id': session_data['session_id'],
            'start_time': session_data['start_time'],
            'end_time': session_data.get('end_time'),
            'total_duration': session_data.get('total_duration'),
            'total_epochs': len(session_data['epochs']),
            'status': session_data['status']
        }
        
        # Calculate metrics statistics
        if session_data['metrics']['loss']:
            summary['final_loss'] = session_data['metrics']['loss'][-1]
            summary['best_loss'] = min(session_data['metrics']['loss'])
        
        if session_data['metrics']['accuracy']:
            summary['final_accuracy'] = session_data['metrics']['accuracy'][-1]
            summary['best_accuracy'] = max(session_data['metrics']['accuracy'])
        
        if session_data['metrics']['val_loss']:
            summary['final_val_loss'] = session_data['metrics']['val_loss'][-1]
            summary['best_val_loss'] = min(session_data['metrics']['val_loss'])
        
        if session_data['metrics']['val_accuracy']:
            summary['final_val_accuracy'] = session_data['metrics']['val_accuracy'][-1]
            summary['best_val_accuracy'] = max(session_data['metrics']['val_accuracy'])
        
        # Performance indicators
        if 'final_val_accuracy' in summary:
            summary['meets_accuracy_target'] = summary['final_val_accuracy'] >= 0.85
        
        return summary
    
    def get_prediction_summary(self, last_n_predictions: int = None) -> Dict[str, Any]:
        """
        Get summary statistics for predictions.
        
        Args:
            last_n_predictions: Analyze only the last N predictions
            
        Returns:
            Dictionary with prediction summary statistics
        """
        if not self.prediction_logs:
            return {}
        
        # Filter data if requested
        data = self.prediction_logs[-last_n_predictions:] if last_n_predictions else self.prediction_logs
        
        summary = {
            'total_predictions': len(data),
            'time_range': {
                'start': data[0]['timestamp'] if data else None,
                'end': data[-1]['timestamp'] if data else None
            }
        }
        
        # Confidence statistics
        confidence_scores = [p['confidence_score'] for p in data]
        if confidence_scores:
            summary['confidence_stats'] = {
                'mean': np.mean(confidence_scores),
                'std': np.std(confidence_scores),
                'min': np.min(confidence_scores),
                'max': np.max(confidence_scores),
                'median': np.median(confidence_scores)
            }
        
        # Processing time statistics
        processing_times = [p['processing_time'] for p in data if p.get('processing_time')]
        if processing_times:
            summary['processing_time_stats'] = {
                'mean': np.mean(processing_times),
                'std': np.std(processing_times),
                'min': np.min(processing_times),
                'max': np.max(processing_times),
                'median': np.median(processing_times),
                'meets_2s_requirement': max(processing_times) < 2.0
            }
        
        # Accuracy statistics (if actual letters available)
        predictions_with_actual = [p for p in data if 'actual_letter' in p]
        if predictions_with_actual:
            correct_predictions = sum(1 for p in predictions_with_actual if p['is_correct'])
            summary['accuracy_stats'] = {
                'total_with_ground_truth': len(predictions_with_actual),
                'correct_predictions': correct_predictions,
                'accuracy': correct_predictions / len(predictions_with_actual),
                'meets_accuracy_target': (correct_predictions / len(predictions_with_actual)) >= 0.85
            }
        
        # Letter distribution
        predicted_letters = [p['predicted_letter'] for p in data]
        if predicted_letters:
            letter_counts = pd.Series(predicted_letters).value_counts()
            summary['letter_distribution'] = {
                'unique_letters': len(letter_counts),
                'most_common': letter_counts.head(5).to_dict(),
                'total_classes_covered': len(letter_counts)
            }
        
        return summary
    
    def export_training_data(self, session_id: str = None, export_path: str = None) -> str:
        """
        Export training data to CSV for external analysis.
        
        Args:
            session_id: Specific session to export (latest if None)
            export_path: Path to save the CSV file
            
        Returns:
            Path to the exported file
        """
        if session_id:
            session_data = next((s for s in self.training_logs if s['session_id'] == session_id), None)
        else:
            session_data = self.training_logs[-1] if self.training_logs else None
        
        if not session_data:
            raise ValueError("No training data available for export.")
        
        # Prepare data for export
        export_data = []
        for epoch_data in session_data['epochs']:
            row = {
                'session_id': session_data['session_id'],
                'epoch': epoch_data['epoch'],
                'timestamp': epoch_data['timestamp'],
                'elapsed_time': epoch_data.get('elapsed_time')
            }
            row.update(epoch_data['metrics'])
            export_data.append(row)
        
        # Create DataFrame and export
        df = pd.DataFrame(export_data)
        
        if export_path is None:
            export_path = os.path.join(self.log_dir, f"training_data_{session_data['session_id']}.csv")
        
        df.to_csv(export_path, index=False)
        print(f"Training data exported to: {export_path}")
        
        return export_path
    
    def export_prediction_data(self, export_path: str = None, last_n_predictions: int = None) -> str:
        """
        Export prediction data to CSV for external analysis.
        
        Args:
            export_path: Path to save the CSV file
            last_n_predictions: Export only the last N predictions
            
        Returns:
            Path to the exported file
        """
        if not self.prediction_logs:
            raise ValueError("No prediction data available for export.")
        
        # Filter data if requested
        data = self.prediction_logs[-last_n_predictions:] if last_n_predictions else self.prediction_logs
        
        # Create DataFrame and export
        df = pd.DataFrame(data)
        
        if export_path is None:
            timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
            export_path = os.path.join(self.log_dir, f"prediction_data_{timestamp}.csv")
        
        df.to_csv(export_path, index=False)
        print(f"Prediction data exported to: {export_path}")
        
        return export_path


class TrainingCallback(keras.callbacks.Callback):
    """
    Custom Keras callback for real-time performance monitoring during training.
    Integrates with PerformanceMonitor to log metrics after each epoch.
    """
    
    def __init__(self, performance_monitor: PerformanceMonitor):
        """
        Initialize the training callback.
        
        Args:
            performance_monitor: PerformanceMonitor instance to log to
        """
        super().__init__()
        self.performance_monitor = performance_monitor
        self.epoch_start_time = None
    
    def on_epoch_begin(self, epoch, logs=None):
        """Called at the beginning of each epoch."""
        self.epoch_start_time = time.time()
    
    def on_epoch_end(self, epoch, logs=None):
        """Called at the end of each epoch."""
        if logs is None:
            logs = {}
        
        # Calculate epoch duration
        elapsed_time = time.time() - self.epoch_start_time if self.epoch_start_time else None
        
        # Log metrics to performance monitor
        self.performance_monitor.log_epoch_metrics(
            epoch=epoch + 1,  # Keras uses 0-based indexing
            metrics=logs,
            elapsed_time=elapsed_time
        )
        
        # Print progress
        print(f"Epoch {epoch + 1} completed - Loss: {logs.get('loss', 'N/A'):.4f}, "
              f"Accuracy: {logs.get('accuracy', 'N/A'):.4f}")
        
        if 'val_loss' in logs:
            print(f"  Validation - Loss: {logs['val_loss']:.4f}, "
                  f"Accuracy: {logs.get('val_accuracy', 'N/A'):.4f}")