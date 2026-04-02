# 🧠 Attention Drift Detector

An AI-powered real-time attention monitoring system that runs entirely in the browser.

## 🚀 Features
- Real-time blink detection using Eye Aspect Ratio (EAR) formula
- Gaze direction tracking using iris landmarks
- Head pose estimation using nose-to-face-center deviation
- Live alert feed with toast notifications
- Session history saved to localStorage
- Clean dark glassmorphism UI

## 🛠️ Tech Stack
- HTML, CSS, JavaScript
- Google MediaPipe FaceMesh (478 facial landmarks)
- Canvas API for visualization
- localStorage for session persistence

## ▶️ How to Run
1. Clone the repository
   git clone https://github.com/YOURUSERNAME/attention-drift-detector.git
2. Open the folder
   cd attention-drift-detector
3. Run local server
   npx serve .
4. Open Chrome and go to http://localhost:3000
5. Click Start and allow camera access

## 🧠 How It Works
- MediaPipe FaceMesh detects 478 facial landmarks in real-time
- EAR formula detects blinks by measuring eye openness
- Iris landmarks track gaze direction
- Nose position relative to face center estimates head pose
- Alerts fire when drift is detected for 15+ consecutive frames

## 💾 No installation needed
No Python, no backend, no API keys. Everything runs in the browser for free.