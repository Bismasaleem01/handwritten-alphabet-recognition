# Air Alphabet Recognition System

A real-time gesture-based application that captures fingertip movements to recognize air-written English alphabets using computer vision and deep learning.

## Features

- Real-time hand tracking using MediaPipe
- Air alphabet writing recognition (A-Z, a-z)
- CNN-based classification
- Multi-modal feedback (visual, audio, numerical)
- Interactive Streamlit interface

## Installation

1. Clone the repository
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

Run the main application:
```bash
streamlit run main.py
```

## Project Structure

```
├── main.py                 # Main application entry point
├── requirements.txt        # Python dependencies
├── README.md              # Project documentation
├── src/                   # Source code
│   ├── modules/           # Core system modules
│   ├── models/            # CNN models and data structures
│   ├── data/              # Data processing utilities
│   ├── utils/             # Helper functions and configuration
│   └── hand_detector.py   # Existing hand detection module
├── models/                # Trained model storage
├── data/                  # Training data and datasets
└── logs/                  # Application logs and metrics
```

## Requirements

- Python 3.8+
- Camera (minimum 720p, 15 FPS)
- 4GB RAM minimum
- Audio output device (speakers/headphones)

## Development

The system is built using:
- **MediaPipe Hands** for real-time hand detection
- **TensorFlow** for CNN classification
- **OpenCV** for video processing
- **Streamlit** for user interface
- **pyttsx3** for text-to-speech audio feedback