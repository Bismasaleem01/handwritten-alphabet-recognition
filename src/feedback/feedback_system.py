"""
Feedback system module for the Air Alphabet Recognition System.
Provides visual and audio feedback for prediction results with proper formatting and display.
"""

import time
import threading
from typing import Optional, Dict, Any, Callable, Tuple
import numpy as np
import cv2
from datetime import datetime
import os
import queue
import logging

# Audio feedback imports
try:
    import pyttsx3
    AUDIO_AVAILABLE = True
except ImportError:
    AUDIO_AVAILABLE = False
    pyttsx3 = None


class AudioFeedbackSystem:
    """
    Audio feedback system for text-to-speech output of prediction results.
    
    This class handles:
    - Text-to-speech generation for predicted letters
    - Audio output synchronization with visual results
    - Fallback mechanisms for audio system failures
    - Support for all 52 alphabet variations (A-Z, a-z)
    """
    
    def __init__(self, 
                 voice_rate: int = 150,
                 voice_volume: float = 0.9,
                 audio_format: str = "You wrote {letter}",
                 enable_audio: bool = True):
        """
        Initialize the audio feedback system.
        
        Args:
            voice_rate: Speech rate (words per minute)
            voice_volume: Voice volume (0.0 to 1.0)
            audio_format: Format string for audio output
            enable_audio: Whether to enable audio output
        """
        self.voice_rate = voice_rate
        self.voice_volume = voice_volume
        self.audio_format = audio_format
        self.enable_audio = enable_audio and AUDIO_AVAILABLE
        
        # Audio engine
        self.tts_engine = None
        self.audio_queue = queue.Queue()
        self.audio_thread = None
        self.is_audio_thread_running = False
        
        # Audio statistics
        self.audio_stats = {
            'total_audio_requests': 0,
            'successful_audio_outputs': 0,
            'failed_audio_outputs': 0,
            'audio_generation_times': [],
            'last_audio_error': None
        }
        
        # Initialize audio system
        self._initialize_audio_system()
        
        # Setup logging
        self.logger = logging.getLogger(__name__)
    
    def _initialize_audio_system(self):
        """Initialize the text-to-speech engine and audio thread."""
        if not self.enable_audio:
            self.logger.info("Audio feedback disabled or pyttsx3 not available")
            return
        
        try:
            # Initialize TTS engine
            self.tts_engine = pyttsx3.init()
            
            # Configure voice properties
            self.tts_engine.setProperty('rate', self.voice_rate)
            self.tts_engine.setProperty('volume', self.voice_volume)
            
            # Try to set a clear voice (prefer female voice if available)
            voices = self.tts_engine.getProperty('voices')
            if voices:
                # Look for a female voice first, then any available voice
                female_voice = None
                for voice in voices:
                    if 'female' in voice.name.lower() or 'zira' in voice.name.lower():
                        female_voice = voice
                        break
                
                if female_voice:
                    self.tts_engine.setProperty('voice', female_voice.id)
                else:
                    # Use the first available voice
                    self.tts_engine.setProperty('voice', voices[0].id)
            
            # Start audio processing thread
            self._start_audio_thread()
            
            self.logger.info("Audio feedback system initialized successfully")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize audio system: {e}")
            self.enable_audio = False
            self.audio_stats['last_audio_error'] = str(e)
    
    def _start_audio_thread(self):
        """Start the audio processing thread."""
        if self.is_audio_thread_running:
            return
        
        self.is_audio_thread_running = True
        self.audio_thread = threading.Thread(target=self._audio_worker, daemon=True)
        self.audio_thread.start()
    
    def _audio_worker(self):
        """Audio worker thread that processes audio requests."""
        while self.is_audio_thread_running:
            try:
                # Get audio request from queue (with timeout)
                audio_request = self.audio_queue.get(timeout=1.0)
                
                if audio_request is None:  # Shutdown signal
                    break
                
                # Process audio request
                self._process_audio_request(audio_request)
                
            except queue.Empty:
                continue
            except Exception as e:
                self.logger.error(f"Audio worker error: {e}")
                self.audio_stats['failed_audio_outputs'] += 1
                self.audio_stats['last_audio_error'] = str(e)
    
    def _process_audio_request(self, audio_request: Dict[str, Any]):
        """
        Process an individual audio request.
        
        Args:
            audio_request: Dictionary containing audio request details
        """
        try:
            start_time = time.time()
            
            text = audio_request.get('text', '')
            callback = audio_request.get('callback', None)
            
            if not text:
                return
            
            # Generate speech
            if self.tts_engine:
                self.tts_engine.say(text)
                self.tts_engine.runAndWait()
            
            # Record timing
            generation_time = time.time() - start_time
            self.audio_stats['audio_generation_times'].append(generation_time)
            self.audio_stats['successful_audio_outputs'] += 1
            
            # Keep only recent timing data
            if len(self.audio_stats['audio_generation_times']) > 100:
                self.audio_stats['audio_generation_times'].pop(0)
            
            # Call callback if provided
            if callback:
                callback(True, generation_time)
                
        except Exception as e:
            self.logger.error(f"Audio generation failed: {e}")
            self.audio_stats['failed_audio_outputs'] += 1
            self.audio_stats['last_audio_error'] = str(e)
            
            # Call callback with error
            if callback:
                callback(False, 0.0)
    
    def play_letter_feedback(self, 
                           letter: str, 
                           callback: Optional[Callable[[bool, float], None]] = None,
                           synchronous: bool = False) -> bool:
        """
        Play audio feedback for a predicted letter.
        
        Args:
            letter: The predicted letter (A-Z, a-z)
            callback: Optional callback function called when audio completes
            synchronous: If True, wait for audio to complete
            
        Returns:
            True if audio request was queued successfully, False otherwise
        """
        if not self.enable_audio:
            self.logger.debug("Audio feedback disabled")
            if callback:
                callback(False, 0.0)
            return False
        
        # Update statistics
        self.audio_stats['total_audio_requests'] += 1
        
        # Format the audio message
        audio_text = self.audio_format.format(letter=letter)
        
        # Create audio request
        audio_request = {
            'text': audio_text,
            'callback': callback,
            'timestamp': time.time(),
            'letter': letter
        }
        
        try:
            if synchronous:
                # Process immediately in current thread
                self._process_audio_request(audio_request)
                return True
            else:
                # Queue for background processing
                self.audio_queue.put(audio_request, timeout=0.1)
                return True
                
        except queue.Full:
            self.logger.warning("Audio queue full, dropping request")
            self.audio_stats['failed_audio_outputs'] += 1
            if callback:
                callback(False, 0.0)
            return False
        except Exception as e:
            self.logger.error(f"Failed to queue audio request: {e}")
            self.audio_stats['failed_audio_outputs'] += 1
            self.audio_stats['last_audio_error'] = str(e)
            if callback:
                callback(False, 0.0)
            return False
    
    def play_custom_message(self, 
                          message: str,
                          callback: Optional[Callable[[bool, float], None]] = None,
                          synchronous: bool = False) -> bool:
        """
        Play custom audio message.
        
        Args:
            message: Custom message to speak
            callback: Optional callback function
            synchronous: If True, wait for audio to complete
            
        Returns:
            True if audio request was queued successfully, False otherwise
        """
        if not self.enable_audio:
            if callback:
                callback(False, 0.0)
            return False
        
        self.audio_stats['total_audio_requests'] += 1
        
        audio_request = {
            'text': message,
            'callback': callback,
            'timestamp': time.time(),
            'custom': True
        }
        
        try:
            if synchronous:
                self._process_audio_request(audio_request)
                return True
            else:
                self.audio_queue.put(audio_request, timeout=0.1)
                return True
                
        except queue.Full:
            self.logger.warning("Audio queue full, dropping custom message")
            self.audio_stats['failed_audio_outputs'] += 1
            if callback:
                callback(False, 0.0)
            return False
        except Exception as e:
            self.logger.error(f"Failed to queue custom audio: {e}")
            self.audio_stats['failed_audio_outputs'] += 1
            self.audio_stats['last_audio_error'] = str(e)
            if callback:
                callback(False, 0.0)
            return False
    
    def is_audio_available(self) -> bool:
        """
        Check if audio functionality is available.
        
        Returns:
            True if audio is available and enabled, False otherwise
        """
        return self.enable_audio and AUDIO_AVAILABLE and self.tts_engine is not None
    
    def get_audio_statistics(self) -> Dict[str, Any]:
        """
        Get audio system statistics.
        
        Returns:
            Dictionary containing audio statistics
        """
        stats = self.audio_stats.copy()
        
        # Calculate additional metrics
        total_requests = stats['total_audio_requests']
        if total_requests > 0:
            stats['success_rate'] = stats['successful_audio_outputs'] / total_requests
            stats['failure_rate'] = stats['failed_audio_outputs'] / total_requests
        else:
            stats['success_rate'] = 0.0
            stats['failure_rate'] = 0.0
        
        # Timing statistics
        if stats['audio_generation_times']:
            stats['average_generation_time'] = np.mean(stats['audio_generation_times'])
            stats['max_generation_time'] = np.max(stats['audio_generation_times'])
            stats['min_generation_time'] = np.min(stats['audio_generation_times'])
        else:
            stats['average_generation_time'] = 0.0
            stats['max_generation_time'] = 0.0
            stats['min_generation_time'] = 0.0
        
        # System status
        stats['audio_available'] = self.is_audio_available()
        stats['audio_enabled'] = self.enable_audio
        stats['pyttsx3_available'] = AUDIO_AVAILABLE
        stats['queue_size'] = self.audio_queue.qsize()
        
        return stats
    
    def set_voice_properties(self, rate: Optional[int] = None, volume: Optional[float] = None):
        """
        Update voice properties.
        
        Args:
            rate: Speech rate (words per minute)
            volume: Voice volume (0.0 to 1.0)
        """
        if not self.tts_engine:
            return
        
        try:
            if rate is not None:
                self.voice_rate = max(50, min(300, rate))  # Reasonable bounds
                self.tts_engine.setProperty('rate', self.voice_rate)
            
            if volume is not None:
                self.voice_volume = max(0.0, min(1.0, volume))
                self.tts_engine.setProperty('volume', self.voice_volume)
                
        except Exception as e:
            self.logger.error(f"Failed to update voice properties: {e}")
    
    def set_audio_format(self, format_string: str):
        """
        Set the audio format string.
        
        Args:
            format_string: Format string with {letter} placeholder
        """
        if '{letter}' in format_string:
            self.audio_format = format_string
        else:
            self.logger.warning("Audio format must contain {letter} placeholder")
    
    def enable_audio_feedback(self, enable: bool = True):
        """
        Enable or disable audio feedback.
        
        Args:
            enable: Whether to enable audio feedback
        """
        if enable and not AUDIO_AVAILABLE:
            self.logger.warning("Cannot enable audio: pyttsx3 not available")
            return
        
        self.enable_audio = enable
        
        if enable and not self.is_audio_thread_running:
            self._initialize_audio_system()
    
    def clear_audio_queue(self):
        """Clear pending audio requests."""
        while not self.audio_queue.empty():
            try:
                self.audio_queue.get_nowait()
            except queue.Empty:
                break
    
    def shutdown(self):
        """Shutdown the audio system and cleanup resources."""
        self.is_audio_thread_running = False
        
        # Signal shutdown to audio thread
        try:
            self.audio_queue.put(None, timeout=1.0)
        except queue.Full:
            pass
        
        # Wait for thread to finish
        if self.audio_thread and self.audio_thread.is_alive():
            self.audio_thread.join(timeout=2.0)
        
        # Cleanup TTS engine
        if self.tts_engine:
            try:
                self.tts_engine.stop()
            except:
                pass
            self.tts_engine = None
        
        self.logger.info("Audio feedback system shutdown complete")


class FeedbackSystem:

    """
    Comprehensive feedback system for displaying prediction results.
    
    This class handles:
    - Visual prediction display with letter and confidence score
    - Accuracy score indicator with proper formatting
    - Result history tracking
    - Display customization and styling
    """
    
    def __init__(self, 
                 display_duration: float = 3.0,
                 confidence_threshold: float = 0.5,
                 high_confidence_threshold: float = 0.8):
        """
        Initialize the feedback system.
        
        Args:
            display_duration: How long to display results (seconds)
            confidence_threshold: Minimum confidence for valid predictions
            high_confidence_threshold: Threshold for high confidence indicators
        """
        self.display_duration = display_duration
        self.confidence_threshold = confidence_threshold
        self.high_confidence_threshold = high_confidence_threshold
        
        # Display state
        self.current_result = None
        self.display_start_time = None
        self.is_displaying = False
        
        # Result history
        self.result_history = []
        self.max_history = 50
        
        # Display customization
        self.display_config = {
            'font': cv2.FONT_HERSHEY_SIMPLEX,
            'font_scale': 2.0,
            'thickness': 3,
            'letter_color': (0, 255, 0),  # Green for letter
            'confidence_color': (255, 255, 0),  # Yellow for confidence
            'low_confidence_color': (0, 165, 255),  # Orange for low confidence
            'background_color': (0, 0, 0),  # Black background
            'text_background_alpha': 0.7,
            'margin': 20,
            'line_spacing': 60
        }
        
        # Performance tracking
        self.feedback_stats = {
            'total_predictions': 0,
            'high_confidence_predictions': 0,
            'low_confidence_predictions': 0,
            'average_confidence': 0.0,
            'display_times': []
        }
    
    def display_prediction_result(self, 
                                predicted_letter: str, 
                                confidence_score: float,
                                processing_time: Optional[float] = None,
                                additional_info: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Display prediction result with letter and confidence score.
        
        Args:
            predicted_letter: The predicted alphabet letter
            confidence_score: Confidence score (0-1)
            processing_time: Time taken for prediction (optional)
            additional_info: Additional information to display (optional)
            
        Returns:
            Dictionary with display information and formatting details
        """
        # Create result object
        result = {
            'letter': predicted_letter,
            'confidence': confidence_score,
            'processing_time': processing_time,
            'timestamp': datetime.now(),
            'additional_info': additional_info or {},
            'is_high_confidence': confidence_score >= self.high_confidence_threshold,
            'is_valid_confidence': confidence_score >= self.confidence_threshold
        }
        
        # Update display state
        self.current_result = result
        self.display_start_time = time.time()
        self.is_displaying = True
        
        # Add to history
        self._add_to_history(result)
        
        # Update statistics
        self._update_statistics(result)
        
        # Create display information
        display_info = self._create_display_info(result)
        
        return display_info
    
    def _create_display_info(self, result: Dict[str, Any]) -> Dict[str, Any]:
        """
        Create formatted display information for the result.
        
        Args:
            result: Result dictionary
            
        Returns:
            Display information with formatting details
        """
        letter = result['letter']
        confidence = result['confidence']
        
        # Format confidence as percentage
        confidence_percent = confidence * 100
        
        # Determine confidence level and styling
        if result['is_high_confidence']:
            confidence_level = "HIGH"
            confidence_color = self.display_config['confidence_color']
            letter_color = self.display_config['letter_color']
        elif result['is_valid_confidence']:
            confidence_level = "MEDIUM"
            confidence_color = self.display_config['confidence_color']
            letter_color = self.display_config['letter_color']
        else:
            confidence_level = "LOW"
            confidence_color = self.display_config['low_confidence_color']
            letter_color = self.display_config['low_confidence_color']
        
        # Create main display text
        main_text = f"Letter: {letter}"
        confidence_text = f"Confidence: {confidence_percent:.1f}%"
        level_text = f"Level: {confidence_level}"
        
        # Add processing time if available
        timing_text = ""
        if result['processing_time'] is not None:
            timing_text = f"Time: {result['processing_time']:.3f}s"
        
        # Create display information
        display_info = {
            'main_text': main_text,
            'confidence_text': confidence_text,
            'level_text': level_text,
            'timing_text': timing_text,
            'letter': letter,
            'confidence_percent': confidence_percent,
            'confidence_level': confidence_level,
            'letter_color': letter_color,
            'confidence_color': confidence_color,
            'is_high_confidence': result['is_high_confidence'],
            'is_valid_confidence': result['is_valid_confidence'],
            'timestamp': result['timestamp'],
            'display_duration': self.display_duration
        }
        
        # Add additional info if present
        if result['additional_info']:
            display_info['additional_info'] = result['additional_info']
        
        return display_info
    
    def render_on_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Render the current prediction result on a video frame.
        
        Args:
            frame: Input video frame (BGR format)
            
        Returns:
            Frame with prediction result overlay
        """
        if not self.is_displaying or self.current_result is None:
            return frame
        
        # Check if display duration has expired
        if time.time() - self.display_start_time > self.display_duration:
            self.is_displaying = False
            self.current_result = None
            return frame
        
        # Create display info
        display_info = self._create_display_info(self.current_result)
        
        # Render on frame
        rendered_frame = self._render_result_overlay(frame, display_info)
        
        return rendered_frame
    
    def _render_result_overlay(self, frame: np.ndarray, display_info: Dict[str, Any]) -> np.ndarray:
        """
        Render result overlay on the frame.
        
        Args:
            frame: Input frame
            display_info: Display information dictionary
            
        Returns:
            Frame with overlay
        """
        overlay_frame = frame.copy()
        h, w = frame.shape[:2]
        
        # Configuration
        font = self.display_config['font']
        font_scale = self.display_config['font_scale']
        thickness = self.display_config['thickness']
        margin = self.display_config['margin']
        line_spacing = self.display_config['line_spacing']
        
        # Calculate text positions (top-right corner)
        texts = [
            (display_info['main_text'], display_info['letter_color']),
            (display_info['confidence_text'], display_info['confidence_color']),
            (display_info['level_text'], display_info['confidence_color'])
        ]
        
        # Add timing text if available
        if display_info['timing_text']:
            texts.append((display_info['timing_text'], (255, 255, 255)))
        
        # Calculate text sizes and positions
        text_positions = []
        max_width = 0
        
        for i, (text, color) in enumerate(texts):
            text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
            max_width = max(max_width, text_size[0])
            
            # Position from top-right
            x = w - text_size[0] - margin
            y = margin + (i + 1) * line_spacing
            
            text_positions.append((text, color, (x, y), text_size))
        
        # Draw background rectangle
        if text_positions:
            bg_x1 = w - max_width - margin * 2
            bg_y1 = margin
            bg_x2 = w - margin
            bg_y2 = margin + len(texts) * line_spacing + margin
            
            # Create semi-transparent background
            overlay = overlay_frame.copy()
            cv2.rectangle(overlay, (bg_x1, bg_y1), (bg_x2, bg_y2), 
                         self.display_config['background_color'], -1)
            
            # Blend with original frame
            alpha = self.display_config['text_background_alpha']
            overlay_frame = cv2.addWeighted(overlay_frame, 1 - alpha, overlay, alpha, 0)
        
        # Draw text
        for text, color, (x, y), text_size in text_positions:
            cv2.putText(overlay_frame, text, (x, y), font, font_scale, color, thickness)
        
        # Add confidence indicator (colored border)
        border_color = display_info['confidence_color']
        border_thickness = 5
        
        if display_info['is_high_confidence']:
            # Green border for high confidence
            cv2.rectangle(overlay_frame, (0, 0), (w-1, h-1), (0, 255, 0), border_thickness)
        elif display_info['is_valid_confidence']:
            # Yellow border for medium confidence
            cv2.rectangle(overlay_frame, (0, 0), (w-1, h-1), (0, 255, 255), border_thickness)
        else:
            # Orange border for low confidence
            cv2.rectangle(overlay_frame, (0, 0), (w-1, h-1), (0, 165, 255), border_thickness)
        
        return overlay_frame
    
    def create_result_image(self, 
                          width: int = 400, 
                          height: int = 300,
                          background_color: Tuple[int, int, int] = (50, 50, 50)) -> Optional[np.ndarray]:
        """
        Create a standalone result image for display.
        
        Args:
            width: Image width
            height: Image height
            background_color: Background color (BGR)
            
        Returns:
            Result image or None if no current result
        """
        if not self.current_result:
            return None
        
        # Create blank image
        img = np.full((height, width, 3), background_color, dtype=np.uint8)
        
        # Create display info
        display_info = self._create_display_info(self.current_result)
        
        # Configuration for standalone image
        font = cv2.FONT_HERSHEY_SIMPLEX
        
        # Large letter display
        letter = display_info['letter']
        letter_font_scale = 4.0
        letter_thickness = 6
        
        # Get letter text size
        letter_size = cv2.getTextSize(letter, font, letter_font_scale, letter_thickness)[0]
        letter_x = (width - letter_size[0]) // 2
        letter_y = height // 2 - 20
        
        # Draw letter
        cv2.putText(img, letter, (letter_x, letter_y), font, letter_font_scale, 
                   display_info['letter_color'], letter_thickness)
        
        # Confidence information
        conf_text = f"{display_info['confidence_percent']:.1f}%"
        conf_font_scale = 1.5
        conf_thickness = 3
        
        conf_size = cv2.getTextSize(conf_text, font, conf_font_scale, conf_thickness)[0]
        conf_x = (width - conf_size[0]) // 2
        conf_y = letter_y + 80
        
        cv2.putText(img, conf_text, (conf_x, conf_y), font, conf_font_scale, 
                   display_info['confidence_color'], conf_thickness)
        
        # Confidence level
        level_text = display_info['confidence_level']
        level_font_scale = 1.0
        level_thickness = 2
        
        level_size = cv2.getTextSize(level_text, font, level_font_scale, level_thickness)[0]
        level_x = (width - level_size[0]) // 2
        level_y = conf_y + 50
        
        cv2.putText(img, level_text, (level_x, level_y), font, level_font_scale, 
                   display_info['confidence_color'], level_thickness)
        
        return img
    
    def get_current_result(self) -> Optional[Dict[str, Any]]:
        """
        Get the current prediction result.
        
        Returns:
            Current result dictionary or None
        """
        if self.is_displaying and self.current_result:
            return self.current_result.copy()
        return None
    
    def get_result_history(self, limit: Optional[int] = None) -> list:
        """
        Get prediction result history.
        
        Args:
            limit: Maximum number of results to return
            
        Returns:
            List of result dictionaries
        """
        if limit is None:
            return self.result_history.copy()
        return self.result_history[-limit:].copy()
    
    def clear_display(self):
        """Clear the current display."""
        self.is_displaying = False
        self.current_result = None
        self.display_start_time = None
    
    def clear_history(self):
        """Clear the result history."""
        self.result_history.clear()
        self._reset_statistics()
    
    def _add_to_history(self, result: Dict[str, Any]):
        """Add result to history with size limit."""
        self.result_history.append(result.copy())
        
        # Maintain history size limit
        if len(self.result_history) > self.max_history:
            self.result_history.pop(0)
    
    def _update_statistics(self, result: Dict[str, Any]):
        """Update feedback statistics."""
        self.feedback_stats['total_predictions'] += 1
        
        if result['is_high_confidence']:
            self.feedback_stats['high_confidence_predictions'] += 1
        elif not result['is_valid_confidence']:
            self.feedback_stats['low_confidence_predictions'] += 1
        
        # Update average confidence
        total = self.feedback_stats['total_predictions']
        current_avg = self.feedback_stats['average_confidence']
        new_confidence = result['confidence']
        
        self.feedback_stats['average_confidence'] = (
            (current_avg * (total - 1) + new_confidence) / total
        )
        
        # Track display timing
        if result['processing_time'] is not None:
            self.feedback_stats['display_times'].append(result['processing_time'])
            
            # Keep only recent timing data
            if len(self.feedback_stats['display_times']) > 100:
                self.feedback_stats['display_times'].pop(0)
    
    def _reset_statistics(self):
        """Reset feedback statistics."""
        self.feedback_stats = {
            'total_predictions': 0,
            'high_confidence_predictions': 0,
            'low_confidence_predictions': 0,
            'average_confidence': 0.0,
            'display_times': []
        }
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get feedback system statistics.
        
        Returns:
            Statistics dictionary
        """
        stats = self.feedback_stats.copy()
        
        # Calculate additional metrics
        total = stats['total_predictions']
        if total > 0:
            stats['high_confidence_rate'] = stats['high_confidence_predictions'] / total
            stats['low_confidence_rate'] = stats['low_confidence_predictions'] / total
            stats['medium_confidence_rate'] = 1.0 - stats['high_confidence_rate'] - stats['low_confidence_rate']
        else:
            stats['high_confidence_rate'] = 0.0
            stats['low_confidence_rate'] = 0.0
            stats['medium_confidence_rate'] = 0.0
        
        # Timing statistics
        if stats['display_times']:
            stats['average_processing_time'] = np.mean(stats['display_times'])
            stats['max_processing_time'] = np.max(stats['display_times'])
            stats['min_processing_time'] = np.min(stats['display_times'])
        else:
            stats['average_processing_time'] = 0.0
            stats['max_processing_time'] = 0.0
            stats['min_processing_time'] = 0.0
        
        return stats
    
    def update_display_config(self, config_updates: Dict[str, Any]):
        """
        Update display configuration.
        
        Args:
            config_updates: Dictionary of configuration updates
        """
        self.display_config.update(config_updates)
    
    def set_display_duration(self, duration: float):
        """
        Set the display duration for results.
        
        Args:
            duration: Display duration in seconds
        """
        self.display_duration = max(0.5, duration)  # Minimum 0.5 seconds
    
    def set_confidence_thresholds(self, 
                                 confidence_threshold: float,
                                 high_confidence_threshold: float):
        """
        Set confidence thresholds for display styling.
        
        Args:
            confidence_threshold: Minimum confidence for valid predictions
            high_confidence_threshold: Threshold for high confidence indicators
        """
        self.confidence_threshold = max(0.0, min(1.0, confidence_threshold))
        self.high_confidence_threshold = max(self.confidence_threshold, 
                                           min(1.0, high_confidence_threshold))
    
    def is_currently_displaying(self) -> bool:
        """
        Check if currently displaying a result.
        
        Returns:
            True if displaying, False otherwise
        """
        if not self.is_displaying:
            return False
        
        # Check if display duration has expired
        if time.time() - self.display_start_time > self.display_duration:
            self.is_displaying = False
            self.current_result = None
            return False
        
        return True
    
    def get_display_info(self) -> Optional[Dict[str, Any]]:
        """
        Get current display information for external rendering.
        
        Returns:
            Display information dictionary or None
        """
        if not self.is_currently_displaying():
            return None
        
        return self._create_display_info(self.current_result)


class StreamlitFeedbackRenderer:
    """
    Specialized renderer for Streamlit applications.
    Provides Streamlit-compatible display methods for prediction results.
    """
    
    def __init__(self, feedback_system: FeedbackSystem):
        """
        Initialize Streamlit renderer.
        
        Args:
            feedback_system: FeedbackSystem instance to render
        """
        self.feedback_system = feedback_system
    
    def render_current_result(self) -> Optional[Dict[str, Any]]:
        """
        Render current result for Streamlit display.
        
        Returns:
            Streamlit-compatible display data or None
        """
        display_info = self.feedback_system.get_display_info()
        if not display_info:
            return None
        
        # Create Streamlit-compatible data
        streamlit_data = {
            'letter': display_info['letter'],
            'confidence': display_info['confidence_percent'],
            'confidence_level': display_info['confidence_level'],
            'is_high_confidence': display_info['is_high_confidence'],
            'is_valid_confidence': display_info['is_valid_confidence'],
            'timestamp': display_info['timestamp'].strftime('%H:%M:%S'),
            'color_class': self._get_color_class(display_info),
            'display_text': display_info['main_text'],
            'confidence_text': display_info['confidence_text'],
            'level_text': display_info['level_text']
        }
        
        if display_info.get('timing_text'):
            streamlit_data['timing_text'] = display_info['timing_text']
        
        return streamlit_data
    
    def _get_color_class(self, display_info: Dict[str, Any]) -> str:
        """Get CSS color class based on confidence level."""
        if display_info['is_high_confidence']:
            return 'high-confidence'
        elif display_info['is_valid_confidence']:
            return 'medium-confidence'
        else:
            return 'low-confidence'
    
    def get_history_for_display(self, limit: int = 10) -> list:
        """
        Get formatted history for Streamlit display.
        
        Args:
            limit: Maximum number of results
            
        Returns:
            List of formatted results
        """
        history = self.feedback_system.get_result_history(limit)
        
        formatted_history = []
        for result in reversed(history):  # Most recent first
            formatted_result = {
                'letter': result['letter'],
                'confidence': result['confidence'] * 100,
                'timestamp': result['timestamp'].strftime('%H:%M:%S'),
                'is_high_confidence': result['is_high_confidence'],
                'is_valid_confidence': result['is_valid_confidence']
            }
            
            if result.get('processing_time'):
                formatted_result['processing_time'] = result['processing_time']
            
            formatted_history.append(formatted_result)
        
        return formatted_history
    
    def get_statistics_for_display(self) -> Dict[str, Any]:
        """
        Get formatted statistics for Streamlit display.
        
        Returns:
            Formatted statistics dictionary
        """
        stats = self.feedback_system.get_statistics()
        
        # Format for display
        formatted_stats = {
            'Total Predictions': stats['total_predictions'],
            'Average Confidence': f"{stats['average_confidence'] * 100:.1f}%",
            'High Confidence Rate': f"{stats['high_confidence_rate'] * 100:.1f}%",
            'Medium Confidence Rate': f"{stats['medium_confidence_rate'] * 100:.1f}%",
            'Low Confidence Rate': f"{stats['low_confidence_rate'] * 100:.1f}%"
        }
        
        if stats['average_processing_time'] > 0:
            formatted_stats['Average Processing Time'] = f"{stats['average_processing_time']:.3f}s"
            formatted_stats['Max Processing Time'] = f"{stats['max_processing_time']:.3f}s"
        
        return formatted_stats