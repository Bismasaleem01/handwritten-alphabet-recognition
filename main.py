"""
Air Alphabet Recognition System - Main Application Entry Point

This is the main entry point for the Air Alphabet Recognition System.
Run this file to start the Streamlit application.
"""

import streamlit as st
import cv2
import numpy as np
import sys
import os
import time
from typing import Optional, Dict, Any, Tuple
import threading
import queue

# Add src directory to Python path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

# Import application components
try:
    from hand_detector import HandDetector
    from modules.trajectory_tracker import TrajectoryTracker
    from modules.image_preprocessor import ImagePreprocessor
    from models.alphabet_classifier import AlphabetClassifier
    from feedback.feedback_system import FeedbackSystem, StreamlitFeedbackRenderer
    from feedback.audio_feedback import AudioFeedbackSystem, SynchronizedFeedbackSystem
    COMPONENTS_AVAILABLE = True
except ImportError as e:
    COMPONENTS_AVAILABLE = False
    st.error(f"Some components are not available: {e}")


class AirAlphabetApp:
    """Main Streamlit application class for Air Alphabet Recognition."""
    
    def __init__(self):
        """Initialize the application."""
        self.initialize_session_state()
        self.setup_components()
    
    def initialize_session_state(self):
        """Initialize Streamlit session state variables."""
        if 'camera_active' not in st.session_state:
            st.session_state.camera_active = False
        
        if 'recording_trajectory' not in st.session_state:
            st.session_state.recording_trajectory = False
        
        if 'last_prediction' not in st.session_state:
            st.session_state.last_prediction = None
        
        if 'prediction_history' not in st.session_state:
            st.session_state.prediction_history = []
        
        if 'performance_stats' not in st.session_state:
            st.session_state.performance_stats = {
                'total_predictions': 0,
                'average_confidence': 0.0,
                'session_start_time': time.time()
            }
    
    def setup_components(self):
        """Initialize application components."""
        if not COMPONENTS_AVAILABLE:
            return
        
        try:
            # Initialize core components
            self.hand_detector = HandDetector()
            self.trajectory_tracker = TrajectoryTracker(max_points=1000, min_distance_threshold=2.0)
            self.image_preprocessor = ImagePreprocessor()
            
            # Initialize feedback systems
            self.visual_feedback = FeedbackSystem(display_duration=3.0)
            self.audio_feedback = AudioFeedbackSystem(enable_audio=True)
            self.sync_feedback = SynchronizedFeedbackSystem(
                visual_feedback_system=self.visual_feedback,
                audio_feedback_system=self.audio_feedback
            )
            self.streamlit_renderer = StreamlitFeedbackRenderer(self.visual_feedback)
            
            # Try to load trained model
            self.classifier = AlphabetClassifier()
            try:
                self.classifier.load_model('models/trained_alphabet_model.h5')
                self.model_loaded = True
            except:
                self.model_loaded = False
                
        except Exception as e:
            st.error(f"Failed to initialize components: {e}")
            self.model_loaded = False
    
    def create_main_layout(self):
        """Create the main application layout."""
        st.set_page_config(
            page_title="Air Alphabet Recognition",
            page_icon="✋",
            layout="wide",
            initial_sidebar_state="expanded"
        )
        
        # Main title and description
        st.title("🖐️ Air Alphabet Recognition System")
        st.markdown("Write alphabets in the air using your fingertip!")
        
        # Create main columns
        col1, col2 = st.columns([2, 1])
        
        with col1:
            self.create_camera_section()
        
        with col2:
            self.create_control_panel()
            self.create_results_section()
        
        # Create performance monitoring section
        if st.session_state.camera_active:
            self.create_performance_section()
        
        # Create sidebar
        self.create_sidebar()
    
    def create_camera_section(self):
        """Create the camera feed section."""
        st.subheader("📹 Camera Feed")
        
        # Camera feed placeholder
        camera_placeholder = st.empty()
        
        # Camera controls
        col1, col2, col3 = st.columns([1, 1, 1])
        
        with col1:
            if st.button("🎥 Start Camera", disabled=st.session_state.camera_active):
                st.session_state.camera_active = True
                st.rerun()
        
        with col2:
            if st.button("⏹️ Stop Camera", disabled=not st.session_state.camera_active):
                st.session_state.camera_active = False
                st.session_state.recording_trajectory = False
                self.cleanup_camera()
                st.rerun()
        
        with col3:
            camera_status = "🟢 Active" if st.session_state.camera_active else "🔴 Inactive"
            st.write(f"Status: {camera_status}")
        
        # Display camera feed or placeholder
        if st.session_state.camera_active and COMPONENTS_AVAILABLE:
            self.display_camera_feed(camera_placeholder)
        else:
            with camera_placeholder.container():
                st.info("📷 Camera feed will appear here when started")
                # Show placeholder image
                placeholder_img = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.putText(placeholder_img, "Camera Feed", (200, 240), 
                           cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3)
                st.image(placeholder_img, channels="BGR", width=640)
    
    def create_control_panel(self):
        """Create the control panel section."""
        st.subheader("🎮 Controls")
        
        # Recording status
        recording_status = "🔴 Recording" if st.session_state.recording_trajectory else "⚪ Ready"
        st.write(f"Trajectory Status: {recording_status}")
        
        # Main control buttons
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("✍️ Start Writing", 
                        disabled=not st.session_state.camera_active or st.session_state.recording_trajectory):
                st.session_state.recording_trajectory = True
                if COMPONENTS_AVAILABLE:
                    self.trajectory_tracker.clear_trajectory()
                st.success("Started recording trajectory!")
                st.rerun()
        
        with col2:
            if st.button("🛑 Stop & Detect", 
                        disabled=not st.session_state.recording_trajectory,
                        type="primary"):
                st.session_state.recording_trajectory = False
                if COMPONENTS_AVAILABLE:
                    self.process_trajectory()
                st.rerun()
        
        # Clear trajectory button
        if st.button("🗑️ Clear Trajectory"):
            if COMPONENTS_AVAILABLE:
                self.trajectory_tracker.clear_trajectory()
            st.info("Trajectory cleared!")
        
        # Model status
        st.divider()
        st.subheader("🤖 Model Status")
        
        if COMPONENTS_AVAILABLE and self.model_loaded:
            st.success("✅ Model loaded and ready")
        elif COMPONENTS_AVAILABLE:
            st.warning("⚠️ Model not loaded - predictions unavailable")
            if st.button("🔄 Try Load Model"):
                try:
                    self.classifier.load_model('models/trained_alphabet_model.h5')
                    self.model_loaded = True
                    st.success("Model loaded successfully!")
                    st.rerun()
                except Exception as e:
                    st.error(f"Failed to load model: {e}")
        else:
            st.error("❌ Components not available")
    
    def create_results_section(self):
        """Create the results display section."""
        st.divider()
        st.subheader("📊 Results")
        
        # Current prediction display
        if st.session_state.last_prediction:
            pred = st.session_state.last_prediction
            
            # Large letter display
            st.markdown(f"### Predicted Letter: **{pred['letter']}**")
            
            # Confidence score with color coding
            confidence = pred['confidence']
            if confidence >= 0.8:
                st.success(f"Confidence: {confidence:.1%} (High)")
            elif confidence >= 0.6:
                st.warning(f"Confidence: {confidence:.1%} (Medium)")
            else:
                st.error(f"Confidence: {confidence:.1%} (Low)")
            
            # Processing time
            if 'processing_time' in pred:
                st.info(f"Processing Time: {pred['processing_time']:.3f}s")
            
            # Timestamp
            st.caption(f"Detected at: {pred['timestamp']}")
        
        else:
            st.info("No predictions yet. Write a letter and click 'Stop & Detect'!")
        
        # Prediction history
        if st.session_state.prediction_history:
            st.divider()
            st.subheader("📜 Recent Predictions")
            
            # Show last 5 predictions
            recent_predictions = st.session_state.prediction_history[-5:]
            
            for i, pred in enumerate(reversed(recent_predictions)):
                with st.expander(f"{pred['letter']} - {pred['confidence']:.1%}", expanded=(i == 0)):
                    col1, col2 = st.columns(2)
                    with col1:
                        st.write(f"**Letter:** {pred['letter']}")
                        st.write(f"**Confidence:** {pred['confidence']:.1%}")
                    with col2:
                        if 'processing_time' in pred:
                            st.write(f"**Time:** {pred['processing_time']:.3f}s")
                        st.write(f"**When:** {pred['timestamp']}")
    
    def create_sidebar(self):
        """Create the sidebar with settings and statistics."""
        with st.sidebar:
            st.header("⚙️ Settings")
            
            # Audio settings
            st.subheader("🔊 Audio Feedback")
            audio_enabled = st.checkbox("Enable Audio Feedback", value=True)
            
            if audio_enabled and COMPONENTS_AVAILABLE:
                voice_rate = st.slider("Voice Rate (WPM)", 100, 300, 200)
                voice_volume = st.slider("Voice Volume", 0.0, 1.0, 0.9, 0.1)
                
                if hasattr(self, 'audio_feedback'):
                    self.audio_feedback.set_voice_properties(rate=voice_rate, volume=voice_volume)
                    self.audio_feedback.enable_audio_output(audio_enabled)
            
            # Trajectory settings
            st.subheader("✏️ Trajectory Settings")
            if COMPONENTS_AVAILABLE and hasattr(self, 'trajectory_tracker'):
                max_points = st.slider("Max Trajectory Points", 500, 2000, 1000)
                min_distance = st.slider("Min Distance Threshold", 1.0, 5.0, 2.0, 0.1)
                
                # Update trajectory tracker settings
                self.trajectory_tracker.max_points = max_points
                self.trajectory_tracker.min_distance_threshold = min_distance
            
            # Real-time performance monitoring
            st.divider()
            st.subheader("⚡ Real-time Performance")
            
            if st.session_state.camera_active:
                current_fps = st.session_state.get('current_fps', 0)
                fps_color = "normal" if current_fps >= 15 else "inverse"
                st.metric("Current FPS", f"{current_fps}", delta=f"Target: 15+")
                
                # Performance indicator
                if current_fps >= 15:
                    st.success("✅ Performance: Excellent")
                elif current_fps >= 10:
                    st.warning("⚠️ Performance: Good")
                else:
                    st.error("❌ Performance: Poor")
                
                # Trajectory stats
                if hasattr(self, 'trajectory_tracker'):
                    point_count = self.trajectory_tracker.get_trajectory_length()
                    st.metric("Trajectory Points", point_count)
            else:
                st.info("Start camera to see performance metrics")
            
            # Session statistics
            st.divider()
            st.subheader("📈 Session Statistics")
            
            stats = st.session_state.performance_stats
            st.metric("Total Predictions", stats['total_predictions'])
            
            if stats['total_predictions'] > 0:
                st.metric("Average Confidence", f"{stats['average_confidence']:.1%}")
            
            session_time = time.time() - stats['session_start_time']
            st.metric("Session Duration", f"{session_time/60:.1f} min")
            
            # System information
            st.divider()
            st.subheader("ℹ️ System Info")
            st.write(f"**Components:** {'✅ Available' if COMPONENTS_AVAILABLE else '❌ Unavailable'}")
            if COMPONENTS_AVAILABLE and hasattr(self, 'model_loaded'):
                st.write(f"**Model:** {'✅ Loaded' if self.model_loaded else '❌ Not Loaded'}")
    
    def display_camera_feed(self, placeholder):
        """Display real-time camera feed with hand detection and trajectory overlay."""
        # Initialize camera session state
        if 'camera_initialized' not in st.session_state:
            st.session_state.camera_initialized = False
            st.session_state.camera_cap = None
            st.session_state.fps_counter = 0
            st.session_state.fps_start_time = time.time()
            st.session_state.current_fps = 0
        
        try:
            # Initialize camera if not already done
            if not st.session_state.camera_initialized:
                st.session_state.camera_cap = cv2.VideoCapture(0)
                if st.session_state.camera_cap.isOpened():
                    # Set camera properties for better performance
                    st.session_state.camera_cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                    st.session_state.camera_cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                    st.session_state.camera_cap.set(cv2.CAP_PROP_FPS, 30)
                    st.session_state.camera_initialized = True
                else:
                    placeholder.error("❌ Could not open camera")
                    return
            
            # Process real-time video frames
            if st.session_state.camera_cap and st.session_state.camera_cap.isOpened():
                ret, frame = st.session_state.camera_cap.read()
                
                if not ret:
                    placeholder.error("❌ Failed to read from camera")
                    return
                
                # Flip frame horizontally for mirror effect
                frame = cv2.flip(frame, 1)
                
                # Process frame with hand detection and trajectory tracking
                frame = self.process_frame_realtime(frame)
                
                # Add performance overlay
                self.add_performance_overlay(frame)
                
                # Display frame
                placeholder.image(frame, channels="BGR", width=640)
                
                # Update FPS counter
                self.update_fps_counter()
                
                # Auto-refresh for real-time processing
                if st.session_state.camera_active:
                    time.sleep(0.033)  # ~30 FPS target
                    st.rerun()
            
        except Exception as e:
            placeholder.error(f"Camera error: {e}")
            self.cleanup_camera()
    
    def process_frame_realtime(self, frame):
        """Process a single frame with hand detection and trajectory tracking."""
        processed_frame = frame.copy()
        
        # Hand detection and tracking
        if hasattr(self, 'hand_detector'):
            hands = self.hand_detector.detect_hands(processed_frame)
            
            if hands and len(hands) > 0:
                first_hand = hands[0]
                
                if self.hand_detector.is_hand_present(first_hand):
                    # Get fingertip position
                    fingertip_pos = self.hand_detector.get_fingertip_position(first_hand, processed_frame.shape)
                    
                    # Add to trajectory if recording
                    if st.session_state.recording_trajectory and fingertip_pos:
                        success = self.trajectory_tracker.add_point(fingertip_pos[0], fingertip_pos[1])
                        
                        # Visual feedback for successful point addition
                        if success:
                            cv2.circle(processed_frame, fingertip_pos, 8, (0, 255, 0), -1)
                    
                    # Draw hand landmarks
                    processed_frame = self.hand_detector.draw_landmarks(processed_frame, hands)
                    
                    # Highlight fingertip
                    if fingertip_pos:
                        cv2.circle(processed_frame, fingertip_pos, 12, (255, 0, 0), 3)
        
        # Draw trajectory overlay
        if hasattr(self, 'trajectory_tracker'):
            processed_frame = self.trajectory_tracker.draw_trajectory(processed_frame)
        
        # Add status overlay
        self.add_status_overlay(processed_frame)
        
        return processed_frame
    
    def update_fps_counter(self):
        """Update FPS counter for performance monitoring."""
        st.session_state.fps_counter += 1
        current_time = time.time()
        
        # Calculate FPS every second
        if current_time - st.session_state.fps_start_time >= 1.0:
            st.session_state.current_fps = st.session_state.fps_counter
            st.session_state.fps_counter = 0
            st.session_state.fps_start_time = current_time
    
    def add_performance_overlay(self, frame):
        """Add performance information overlay to the frame."""
        height, width = frame.shape[:2]
        
        # FPS display
        fps_text = f"FPS: {st.session_state.current_fps}"
        cv2.putText(frame, fps_text, (width - 120, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        # Performance indicator
        fps_color = (0, 255, 0) if st.session_state.current_fps >= 15 else (0, 165, 255)
        cv2.circle(frame, (width - 30, 50), 8, fps_color, -1)
    
    def cleanup_camera(self):
        """Clean up camera resources."""
        if st.session_state.get('camera_cap'):
            st.session_state.camera_cap.release()
            st.session_state.camera_initialized = False
            st.session_state.camera_cap = None
    
    def add_status_overlay(self, frame):
        """Add comprehensive status information overlay to the frame."""
        height, width = frame.shape[:2]
        
        # Recording status with enhanced visual feedback
        if st.session_state.recording_trajectory:
            # Animated recording indicator
            blink = int(time.time() * 3) % 2  # Blink every ~0.33 seconds
            if blink:
                cv2.putText(frame, "● RECORDING", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                cv2.circle(frame, (width - 30, 30), 10, (0, 0, 255), -1)
            else:
                cv2.putText(frame, "○ RECORDING", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (100, 100, 100), 2)
        else:
            cv2.putText(frame, "READY", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # Trajectory information
        if hasattr(self, 'trajectory_tracker'):
            point_count = self.trajectory_tracker.get_trajectory_length()
            
            # Point count with color coding
            point_color = (0, 255, 0) if point_count > 10 else (0, 165, 255) if point_count > 0 else (255, 255, 255)
            cv2.putText(frame, f"Points: {point_count}", (10, height - 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, point_color, 2)
            
            # Trajectory quality indicator
            if point_count > 0:
                quality = "Good" if point_count >= 20 else "Fair" if point_count >= 10 else "Low"
                quality_color = (0, 255, 0) if quality == "Good" else (0, 165, 255) if quality == "Fair" else (0, 0, 255)
                cv2.putText(frame, f"Quality: {quality}", (10, height - 20), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, quality_color, 2)
        
        # Hand detection status
        cv2.putText(frame, "Hand Detection: Active", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Instructions overlay
        if not st.session_state.recording_trajectory:
            cv2.putText(frame, "Click 'Start Writing' to begin", (10, height - 80), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        else:
            cv2.putText(frame, "Write your letter, then click 'Stop & Detect'", (10, height - 80), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    
    def process_trajectory(self):
        """Process the recorded trajectory and make prediction."""
        if not COMPONENTS_AVAILABLE or not self.model_loaded:
            st.error("Cannot process trajectory - components or model not available")
            return
        
        try:
            # Get trajectory
            trajectory = self.trajectory_tracker.get_trajectory()
            
            if len(trajectory) < 10:
                st.warning("Trajectory too short - please write a longer letter")
                return
            
            # Convert to image
            trajectory_image = self.image_preprocessor.trajectory_to_image(trajectory)
            
            # Make prediction
            start_time = time.time()
            predicted_letter, confidence = self.classifier.predict(trajectory_image)
            processing_time = time.time() - start_time
            
            # Create prediction result
            prediction_result = {
                'letter': predicted_letter,
                'confidence': confidence,
                'processing_time': processing_time,
                'timestamp': time.strftime("%H:%M:%S"),
                'trajectory_length': len(trajectory)
            }
            
            # Update session state
            st.session_state.last_prediction = prediction_result
            st.session_state.prediction_history.append(prediction_result)
            
            # Update statistics
            stats = st.session_state.performance_stats
            stats['total_predictions'] += 1
            
            # Update average confidence
            total_conf = stats['average_confidence'] * (stats['total_predictions'] - 1) + confidence
            stats['average_confidence'] = total_conf / stats['total_predictions']
            
            # Provide feedback
            if hasattr(self, 'sync_feedback'):
                self.sync_feedback.provide_synchronized_feedback(
                    predicted_letter=predicted_letter,
                    confidence_score=confidence,
                    processing_time=processing_time
                )
            
            # Clear trajectory
            self.trajectory_tracker.clear_trajectory()
            
            st.success(f"Detected: {predicted_letter} ({confidence:.1%} confidence)")
            
        except Exception as e:
            st.error(f"Prediction failed: {e}")
    
    def create_performance_section(self):
        """Create real-time performance monitoring section."""
        st.divider()
        st.subheader("📊 Real-time Performance Monitor")
        
        # Performance metrics in columns
        perf_col1, perf_col2, perf_col3, perf_col4 = st.columns(4)
        
        with perf_col1:
            current_fps = st.session_state.get('current_fps', 0)
            fps_delta = f"+{current_fps - 15}" if current_fps >= 15 else f"{current_fps - 15}"
            st.metric("FPS", current_fps, delta=fps_delta)
        
        with perf_col2:
            if hasattr(self, 'trajectory_tracker'):
                point_count = self.trajectory_tracker.get_trajectory_length()
                st.metric("Trajectory Points", point_count)
            else:
                st.metric("Trajectory Points", 0)
        
        with perf_col3:
            recording_status = "Recording" if st.session_state.recording_trajectory else "Ready"
            st.metric("Status", recording_status)
        
        with perf_col4:
            # Calculate processing efficiency
            efficiency = min(100, (current_fps / 30) * 100) if current_fps > 0 else 0
            st.metric("Efficiency", f"{efficiency:.0f}%")
        
        # Performance indicators
        if current_fps >= 15:
            st.success("🟢 Real-time processing performance is optimal (15+ FPS)")
        elif current_fps >= 10:
            st.warning("🟡 Real-time processing performance is acceptable (10-14 FPS)")
        elif current_fps > 0:
            st.error("🔴 Real-time processing performance is below target (<10 FPS)")
        else:
            st.info("⚪ Performance monitoring active - processing frames...")
        
        # Real-time trajectory visualization info
        if st.session_state.recording_trajectory and hasattr(self, 'trajectory_tracker'):
            trajectory_stats = self.trajectory_tracker.get_trajectory_statistics()
            
            st.write("**Trajectory Analysis:**")
            traj_col1, traj_col2 = st.columns(2)
            
            with traj_col1:
                st.write(f"• Duration: {trajectory_stats['duration']:.2f}s")
                st.write(f"• Total Distance: {trajectory_stats['total_distance']:.1f}px")
            
            with traj_col2:
                st.write(f"• Avg Velocity: {trajectory_stats['average_velocity']:.1f}px/s")
                if trajectory_stats['bounds']:
                    bounds = trajectory_stats['bounds']
                    width = bounds[2] - bounds[0]
                    height = bounds[3] - bounds[1]
                    st.write(f"• Size: {width}×{height}px")
    
    def run(self):
        """Run the main application."""
        # Register cleanup function
        import atexit
        atexit.register(self.cleanup_camera)
        
        self.create_main_layout()


def main():
    """Main application entry point."""
    app = AirAlphabetApp()
    app.run()


if __name__ == "__main__":
    main()