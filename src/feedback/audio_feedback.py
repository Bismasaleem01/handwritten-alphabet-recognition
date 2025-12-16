"""
Audio feedback module for the Air Alphabet Recognition System.
Provides text-to-speech functionality for prediction results with proper error handling.
"""

import threading
import time
import queue
import logging
from typing import Optional, Dict, Any, Callable, List
from datetime import datetime
import os
import sys

# Try to import pyttsx3 for text-to-speech
try:
    import pyttsx3
    TTS_AVAILABLE = True
except ImportError:
    TTS_AVAILABLE = False
    pyttsx3 = None

# Try to import pygame for audio playback (alternative)
try:
    import pygame
    PYGAME_AVAILABLE = True
except ImportError:
    PYGAME_AVAILABLE = False
    pygame = None


class AudioFeedbackSystem:
    """
    Comprehensive audio feedback system for alphabet prediction results.
    
    This class handles:
    - Text-to-speech functionality for "You wrote [letter]" format
    - Audio output synchronization with visual results
    - Fallback mechanism for audio system failures
    - Support for all 52 alphabet variations (A-Z, a-z)
    """
    
    def __init__(self, 
                 voice_rate: int = 200,
                 voice_volume: float = 0.9,
                 enable_audio: bool = True,
                 fallback_on_error: bool = True):
        """
        Initialize the audio feedback system.
        
        Args:
            voice_rate: Speech rate (words per minute)
            voice_volume: Voice volume (0.0 to 1.0)
            enable_audio: Whether to enable audio output
            fallback_on_error: Whether to continue without audio on errors
        """
        self.voice_rate = voice_rate
        self.voice_volume = voice_volume
        self.enable_audio = enable_audio
        self.fallback_on_error = fallback_on_error
        
        # Audio system state
        self.tts_engine = None
        self.audio_available = False
        self.audio_queue = queue.Queue()
        self.audio_thread = None
        self.is_running = False
        
        # Audio statistics
        self.audio_stats = {
            'total_audio_requests': 0,
            'successful_audio_outputs': 0,
            'failed_audio_outputs': 0,
            'average_audio_delay': 0.0,
            'audio_delays': []
        }
        
        # Error tracking
        self.last_error = None
        self.error_count = 0
        self.max_consecutive_errors = 5
        
        # Initialize audio system
        self._initialize_audio_system()
        
        # Start audio processing thread
        if self.audio_available and self.enable_audio:
            self._start_audio_thread()
    
    def _initialize_audio_system(self):
        """Initialize the text-to-speech engine."""
        if not self.enable_audio:
            return
        
        try:
            if TTS_AVAILABLE:
                self.tts_engine = pyttsx3.init()
                
                # Configure voice properties
                self.tts_engine.setProperty('rate', self.voice_rate)
                self.tts_engine.setProperty('volume', self.voice_volume)
                
                # Try to set a clear voice
                voices = self.tts_engine.getProperty('voices')
                if voices:
                    # Prefer female voice if available, otherwise use first available
                    for voice in voices:
                        if 'female' in voice.name.lower() or 'zira' in voice.name.lower():
                            self.tts_engine.setProperty('voice', voice.id)
                            break
                    else:
                        # Use first available voice
                        self.tts_engine.setProperty('voice', voices[0].id)
                
                self.audio_available = True
                print("✅ Text-to-speech engine initialized successfully")
                
            else:
                print("⚠️  pyttsx3 not available, audio feedback disabled")
                self.audio_available = False
                
        except Exception as e:
            print(f"❌ Failed to initialize audio system: {e}")
            self.audio_available = False
            self.last_error = str(e)
            
            if not self.fallback_on_error:
                raise
    
    def _start_audio_thread(self):
        """Start the audio processing thread."""
        if self.audio_thread and self.audio_thread.is_alive():
            return
        
        self.is_running = True
        self.audio_thread = threading.Thread(target=self._audio_worker, daemon=True)
        self.audio_thread.start()
    
    def _audio_worker(self):
        """Audio processing worker thread."""
        while self.is_running:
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
                print(f"❌ Audio worker error: {e}")
                self.error_count += 1
                self.last_error = str(e)
                
                # Stop audio system if too many consecutive errors
                if self.error_count >= self.max_consecutive_errors:
                    print(f"⚠️  Too many audio errors ({self.error_count}), disabling audio")
                    self.audio_available = False
                    break
    
    def _process_audio_request(self, request: Dict[str, Any]):
        """Process a single audio request."""
        try:
            start_time = time.time()
            
            text = request['text']
            callback = request.get('callback')
            
            # Generate speech
            if self.tts_engine and self.audio_available:
                self.tts_engine.say(text)
                self.tts_engine.runAndWait()
                
                # Calculate timing
                audio_delay = time.time() - start_time
                
                # Update statistics
                self.audio_stats['successful_audio_outputs'] += 1
                self.audio_stats['audio_delays'].append(audio_delay)
                
                # Update average delay
                delays = self.audio_stats['audio_delays']
                self.audio_stats['average_audio_delay'] = sum(delays) / len(delays)
                
                # Keep only recent delays (last 50)
                if len(delays) > 50:
                    self.audio_stats['audio_delays'] = delays[-50:]
                
                # Reset error count on success
                self.error_count = 0
                
                # Call callback if provided
                if callback:
                    callback(True, audio_delay)
                
            else:
                raise Exception("TTS engine not available")
                
        except Exception as e:
            print(f"❌ Audio processing failed: {e}")
            self.audio_stats['failed_audio_outputs'] += 1
            self.error_count += 1
            self.last_error = str(e)
            
            # Call callback with error
            callback = request.get('callback')
            if callback:
                callback(False, 0.0)
    
    def speak_prediction_result(self, 
                              predicted_letter: str,
                              confidence_score: Optional[float] = None,
                              callback: Optional[Callable[[bool, float], None]] = None) -> bool:
        """
        Generate audio feedback for prediction result.
        
        Args:
            predicted_letter: The predicted alphabet letter
            confidence_score: Optional confidence score
            callback: Optional callback function (success: bool, delay: float)
            
        Returns:
            True if audio request was queued successfully, False otherwise
        """
        if not self.enable_audio or not self.audio_available:
            if callback:
                callback(False, 0.0)
            return False
        
        # Update statistics
        self.audio_stats['total_audio_requests'] += 1
        
        # Create audio text in required format: "You wrote [letter]"
        audio_text = f"You wrote {predicted_letter}"
        
        # Add confidence information if provided and high enough
        if confidence_score is not None and confidence_score >= 0.8:
            confidence_percent = int(confidence_score * 100)
            audio_text += f" with {confidence_percent} percent confidence"
        
        # Create audio request
        audio_request = {
            'text': audio_text,
            'letter': predicted_letter,
            'confidence': confidence_score,
            'timestamp': datetime.now(),
            'callback': callback
        }
        
        try:
            # Queue audio request
            self.audio_queue.put(audio_request, timeout=0.1)
            return True
            
        except queue.Full:
            print("⚠️  Audio queue full, skipping audio feedback")
            self.audio_stats['failed_audio_outputs'] += 1
            if callback:
                callback(False, 0.0)
            return False
    
    def speak_custom_message(self, 
                           message: str,
                           callback: Optional[Callable[[bool, float], None]] = None) -> bool:
        """
        Speak a custom message.
        
        Args:
            message: Text message to speak
            callback: Optional callback function
            
        Returns:
            True if audio request was queued successfully, False otherwise
        """
        if not self.enable_audio or not self.audio_available:
            if callback:
                callback(False, 0.0)
            return False
        
        self.audio_stats['total_audio_requests'] += 1
        
        audio_request = {
            'text': message,
            'timestamp': datetime.now(),
            'callback': callback
        }
        
        try:
            self.audio_queue.put(audio_request, timeout=0.1)
            return True
        except queue.Full:
            print("⚠️  Audio queue full, skipping custom message")
            self.audio_stats['failed_audio_outputs'] += 1
            if callback:
                callback(False, 0.0)
            return False
    
    def test_audio_system(self) -> Dict[str, Any]:
        """
        Test the audio system functionality.
        
        Returns:
            Test results dictionary
        """
        test_results = {
            'audio_available': self.audio_available,
            'tts_engine_available': self.tts_engine is not None,
            'pyttsx3_available': TTS_AVAILABLE,
            'test_successful': False,
            'test_message': '',
            'error': None
        }
        
        if not self.audio_available:
            test_results['test_message'] = 'Audio system not available'
            return test_results
        
        try:
            # Test with a simple message
            test_message = "Audio system test"
            
            # Create a synchronous test
            test_complete = threading.Event()
            test_success = [False]  # Use list for mutable reference
            
            def test_callback(success: bool, delay: float):
                test_success[0] = success
                test_complete.set()
            
            # Queue test message
            success = self.speak_custom_message(test_message, test_callback)
            
            if success:
                # Wait for completion (with timeout)
                if test_complete.wait(timeout=5.0):
                    test_results['test_successful'] = test_success[0]
                    test_results['test_message'] = 'Audio test completed'
                else:
                    test_results['test_message'] = 'Audio test timed out'
            else:
                test_results['test_message'] = 'Failed to queue audio test'
                
        except Exception as e:
            test_results['error'] = str(e)
            test_results['test_message'] = f'Audio test failed: {e}'
        
        return test_results
    
    def test_all_letters(self, callback: Optional[Callable[[str, bool], None]] = None) -> bool:
        """
        Test audio output for all 52 alphabet variations.
        
        Args:
            callback: Optional callback for each letter (letter: str, success: bool)
            
        Returns:
            True if test was started successfully
        """
        if not self.audio_available:
            return False
        
        # All alphabet variations (A-Z, a-z)
        letters = []
        
        # Uppercase letters
        for i in range(26):
            letters.append(chr(ord('A') + i))
        
        # Lowercase letters  
        for i in range(26):
            letters.append(chr(ord('a') + i))
        
        # Test each letter
        for letter in letters:
            def letter_callback(success: bool, delay: float, test_letter=letter):
                if callback:
                    callback(test_letter, success)
            
            self.speak_prediction_result(letter, callback=letter_callback)
            time.sleep(0.1)  # Small delay between letters
        
        return True
    
    def get_audio_statistics(self) -> Dict[str, Any]:
        """
        Get audio system statistics.
        
        Returns:
            Statistics dictionary
        """
        stats = self.audio_stats.copy()
        
        # Calculate success rate
        total = stats['total_audio_requests']
        if total > 0:
            stats['success_rate'] = stats['successful_audio_outputs'] / total
            stats['failure_rate'] = stats['failed_audio_outputs'] / total
        else:
            stats['success_rate'] = 0.0
            stats['failure_rate'] = 0.0
        
        # Add system status
        stats['audio_available'] = self.audio_available
        stats['tts_engine_available'] = self.tts_engine is not None
        stats['audio_enabled'] = self.enable_audio
        stats['error_count'] = self.error_count
        stats['last_error'] = self.last_error
        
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
                self.voice_rate = rate
                self.tts_engine.setProperty('rate', rate)
            
            if volume is not None:
                self.voice_volume = max(0.0, min(1.0, volume))
                self.tts_engine.setProperty('volume', self.voice_volume)
                
        except Exception as e:
            print(f"⚠️  Failed to update voice properties: {e}")
    
    def enable_audio_output(self, enable: bool = True):
        """
        Enable or disable audio output.
        
        Args:
            enable: Whether to enable audio output
        """
        self.enable_audio = enable
        
        if enable and not self.audio_available:
            # Try to reinitialize audio system
            self._initialize_audio_system()
            if self.audio_available:
                self._start_audio_thread()
    
    def clear_audio_queue(self):
        """Clear the audio queue."""
        try:
            while not self.audio_queue.empty():
                self.audio_queue.get_nowait()
        except queue.Empty:
            pass
    
    def shutdown(self):
        """Shutdown the audio system."""
        self.is_running = False
        
        # Signal audio thread to stop
        try:
            self.audio_queue.put(None, timeout=1.0)
        except queue.Full:
            pass
        
        # Wait for audio thread to finish
        if self.audio_thread and self.audio_thread.is_alive():
            self.audio_thread.join(timeout=2.0)
        
        # Cleanup TTS engine
        if self.tts_engine:
            try:
                self.tts_engine.stop()
            except:
                pass
            self.tts_engine = None
        
        self.audio_available = False
    
    def __del__(self):
        """Cleanup on destruction."""
        self.shutdown()


class SynchronizedFeedbackSystem:
    """
    Synchronized feedback system that coordinates visual and audio feedback.
    Ensures proper synchronization between visual results and audio output.
    """
    
    def __init__(self, 
                 visual_feedback_system,
                 audio_feedback_system: AudioFeedbackSystem,
                 sync_delay: float = 0.1):
        """
        Initialize synchronized feedback system.
        
        Args:
            visual_feedback_system: Visual feedback system instance
            audio_feedback_system: Audio feedback system instance
            sync_delay: Delay between visual and audio feedback (seconds)
        """
        self.visual_feedback = visual_feedback_system
        self.audio_feedback = audio_feedback_system
        self.sync_delay = sync_delay
        
        # Synchronization tracking
        self.sync_stats = {
            'total_synchronized_outputs': 0,
            'successful_synchronizations': 0,
            'audio_failures': 0,
            'visual_failures': 0
        }
    
    def provide_synchronized_feedback(self, 
                                    predicted_letter: str,
                                    confidence_score: float,
                                    processing_time: Optional[float] = None,
                                    additional_info: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Provide synchronized visual and audio feedback.
        
        Args:
            predicted_letter: The predicted alphabet letter
            confidence_score: Confidence score (0-1)
            processing_time: Time taken for prediction
            additional_info: Additional information
            
        Returns:
            Feedback result dictionary
        """
        self.sync_stats['total_synchronized_outputs'] += 1
        
        feedback_result = {
            'letter': predicted_letter,
            'confidence': confidence_score,
            'visual_success': False,
            'audio_success': False,
            'sync_successful': False,
            'timestamp': datetime.now()
        }
        
        try:
            # Provide visual feedback first
            visual_info = self.visual_feedback.display_prediction_result(
                predicted_letter=predicted_letter,
                confidence_score=confidence_score,
                processing_time=processing_time,
                additional_info=additional_info
            )
            
            feedback_result['visual_success'] = True
            feedback_result['visual_info'] = visual_info
            
        except Exception as e:
            print(f"❌ Visual feedback failed: {e}")
            self.sync_stats['visual_failures'] += 1
            feedback_result['visual_error'] = str(e)
        
        # Add small delay for synchronization
        if self.sync_delay > 0:
            time.sleep(self.sync_delay)
        
        # Provide audio feedback
        audio_success = [False]  # Use list for mutable reference
        
        def audio_callback(success: bool, delay: float):
            audio_success[0] = success
            feedback_result['audio_success'] = success
            feedback_result['audio_delay'] = delay
            
            if not success:
                self.sync_stats['audio_failures'] += 1
        
        try:
            audio_queued = self.audio_feedback.play_letter_feedback(
                letter=predicted_letter,
                callback=audio_callback
            )
            
            feedback_result['audio_queued'] = audio_queued
            
        except Exception as e:
            print(f"❌ Audio feedback failed: {e}")
            self.sync_stats['audio_failures'] += 1
            feedback_result['audio_error'] = str(e)
        
        # Determine overall success
        feedback_result['sync_successful'] = (
            feedback_result['visual_success'] and 
            (feedback_result.get('audio_queued', False) or not self.audio_feedback.enable_audio)
        )
        
        if feedback_result['sync_successful']:
            self.sync_stats['successful_synchronizations'] += 1
        
        return feedback_result
    
    def get_synchronization_statistics(self) -> Dict[str, Any]:
        """Get synchronization statistics."""
        stats = self.sync_stats.copy()
        
        # Calculate rates
        total = stats['total_synchronized_outputs']
        if total > 0:
            stats['sync_success_rate'] = stats['successful_synchronizations'] / total
            stats['audio_failure_rate'] = stats['audio_failures'] / total
            stats['visual_failure_rate'] = stats['visual_failures'] / total
        else:
            stats['sync_success_rate'] = 0.0
            stats['audio_failure_rate'] = 0.0
            stats['visual_failure_rate'] = 0.0
        
        # Add component statistics
        stats['audio_stats'] = self.audio_feedback.get_audio_statistics()
        stats['visual_stats'] = self.visual_feedback.get_statistics()
        
        return stats