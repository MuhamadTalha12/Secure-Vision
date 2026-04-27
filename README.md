# 👁️‍🗨️ SecureVision - Real-Time Face Detection & Intruder Alert System

A real-time face detection and intruder alert system built with YOLO, Streamlit, and Google Gemini AI. SecureVision captures unique faces, prevents duplicate detections, generates AI-powered descriptions, and sounds alerts for potential intruders.

## ✨ Features

- **Real-Time Face Detection**: Uses YOLOv8 for fast and accurate face detection
- **Duplicate Prevention**: Smart face encoding comparison to avoid capturing the same person multiple times
- **AI-Powered Descriptions**: Generates detailed facial descriptions using Google Gemini AI
- **Audio Alerts**: Plays sound notifications when new faces are detected
- **Live Dashboard**: Interactive Streamlit interface with live camera feed
- **Export Functionality**: Save detection logs and descriptions to Excel
- **Local Storage**: All captured images and data stored securely on your device

## 🚀 Getting Started

### Prerequisites

- Python 3.8 or higher
- Webcam/Camera
- Google Gemini API key

### Installation

1. Clone the repository:
```bash
git clone https://github.com/MuhamadTalha12/Secure-Vision.git
cd Secure-Vision
```

2. Install required dependencies:
```bash
pip install -r requirements.txt
```

3. Install additional dependencies:
```bash
pip install ultralytics google-generativeai simpleaudio pandas openpyxl
```

### Configuration

1. Update the following paths in `face_app.py`:
   - `MODEL_PATH`: Path to your YOLO face detection model
   - `SAVE_DIR`: Directory where captured faces will be saved
   - `ALERT_SOUND`: Path to your alert sound file
   - `EXPORT_DIR`: Directory for exported Excel logs

2. Add your Google Gemini API key:
   - Replace `GEMINI_API_KEY` in the code with your actual API key
   - Get your API key from [Google AI Studio](https://makersuite.google.com/app/apikey)

### Running the Application

```bash
streamlit run face_app.py
```

The application will open in your default web browser at `http://localhost:8501`

## 📖 Usage

1. **Start Detection**: Click the "▶ Start Camera" button to begin real-time face detection
2. **View Captures**: Detected faces appear in the right panel with AI-generated descriptions
3. **Stop Detection**: Click the "■ Stop Camera" button to stop the camera feed
4. **Export Data**: Use the "📤 Export Logs to Excel" button to save all detection data

## 🛠️ Technologies Used

- **YOLOv8**: Face detection model
- **Streamlit**: Web interface framework
- **OpenCV**: Computer vision and image processing
- **face_recognition**: Face encoding and comparison
- **Google Gemini AI**: AI-powered face description generation
- **Pandas**: Data handling and Excel export
- **SimpleAudio**: Alert sound playback

## 📁 Project Structure

```
securevision/
├── face_app.py           # Main application file
├── face_detection.pt     # YOLO face detection model
├── requirements.txt      # Python dependencies
├── Shutter.wav          # Alert sound file
├── Sound.wav            # Additional sound file
└── captured_faces/      # Directory for saved face images (auto-created)
```

## 🔒 Privacy & Security

- All data is stored locally on your device
- No images or data are transmitted to external servers (except Gemini API for descriptions)
- Face encodings are kept in memory only during runtime

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 👨‍💻 Developer

**Muhammad Talha**

Final Year Project (FYP)

## ❓ FAQ

**Q: What is SecureVision?**  
A: It's a real-time face detection and alert system using YOLO + Streamlit.

**Q: Does it store data online?**  
A: No. All images and logs are saved locally on your device.

**Q: What is Gemini used for?**  
A: It generates detailed descriptions of each detected face, including mood, expression, and notable features.

**Q: Can I use my own YOLO model?**  
A: Yes! Simply update the `MODEL_PATH` variable to point to your custom model.

## 🐛 Known Issues

- Audio playback may fail on some systems without proper audio drivers
- Camera access requires appropriate permissions

## 🔮 Future Enhancements

- Multi-camera support
- Cloud storage integration
- Mobile app version
- Advanced analytics dashboard
- Email/SMS notifications

---

⭐ If you find this project useful, please consider giving it a star!
