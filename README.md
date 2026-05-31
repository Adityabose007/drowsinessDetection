Markdown# SomnoGuard: Real-Time Drowsiness & Fatigue Detector

An interactive, safety-critical computer vision application designed to detect operator drowsiness, fatigue, and distraction in real time. Powered by **MediaPipe’s advanced Face Landmarker API** and **OpenCV**, this project calculates spatial eye and mouth ratios directly from 3D facial mesh structures to detect micro-sleeps, prolonged eyelid closures, and frequent yawning instantly.

Engineered with an algorithmic rule engine based on bio-behavioral metrics, the application tracks alertness levels and triggers visual and auditory warnings before critical fatigue-related incidents occur.

---

## 🚀 Features

* **Biometric Fatigue Analytics**: Monitored using precision tracking formulas:
    * **Eye Opening Metrics**: Computes vertical eyelid spacing against horizontal parameters to track blink duration and detect extended micro-sleep intervals.
    * **Yawn Frequency**: Continuously audits mouth opening structures to detect excessive yawning patterns.
* **Intelligent Warning Matrix**: Escalates seamlessly through 3 progressive alarm phases (`NORMAL`, `DISTRACTED`, and `DROWSY WARNING`).
* **Aesthetic Cyberpunk HUD**: Dynamically flashes neon tracking brackets and heads-up text prompts (e.g., changing from cool Green to flashing Red alerts).
* **Background Portrait Blur**: Real-time bokeh filtering that dynamically drops out background elements to optimize frame-processing isolation.
* **Fatigue Event Snapshotting**: Automatically logs and exports high-res `.jpg` captures of critical drowsiness events to disk for safety-compliance reviews.

---

## 🛠️ Tech Stack & Architecture

* **Core Language:** Python 3.10+
* **Inference Framework:** MediaPipe Tasks API (Face Landmarker Model Bundle)
* **Graphics Rendering Engine:** OpenCV (Open Source Computer Vision Library)
* **Matrix Compilations:** NumPy

The underlying architecture avoids the latency of massive temporal neural networks by running geometry algorithms on a facial mesh stream. It extracts coordinate distances across 6 specific eyelid landmarks and 4 inner-lip parameters to calculate metrics updated at sub-millisecond speeds.

---

## 📥 Installation & Setup

1. **Clone the Repository**
   ```bash
   git clone [https://github.com/yourusername/drowsiness-detector.git](https://github.com/yourusername/drowsiness-detector.git)
   cd drowsiness-detector
Install Core DependenciesBashpip install opencv-python mediapipe numpy
Download Model Weights Asset BundleThe application depends on the official Face Landmarker bundle file. Download it and place it directly into your root project workspace directory:Bash# Using wget terminal utility
wget -O face_landmarker.task [https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task)
🎮 How To Run & Interactive HotkeysLaunch the tracking pipeline via the master script structure:Bashpython drowsiness_detector.py
Once the video window initialises, use these keyboard hotkeys to manipulate features on the fly:KeyAction RoutineDescriptionESCExit ApplicationCleanly terminates hardware video capture threads and destroys window objects.bToggle Background BlurEmploys an alpha mask pass to heavily blur the background using a Gaussian filter.nToggle HUD UI ThemeAlternates between the glowing sci-fi overlay and standard minimalist boxes.cManual Event CaptureManually crops the target face from the clean raw array and outputs a snapshot to disk.📂 Project Structure OverviewPlaintext├── drowsiness_detector.py      # Main application source code
├── face_landmarker.task        # MediaPipe model asset bundle weights
├── captured_fatigue_events/   # Auto-generated crop folder for critical logs
│   ├── event_DROWSY_17149211.jpg
│   └── event_DISTRACTED_171492.jpg
└── README.md                  # Repository Documentation
📝 LicenseDistributed under the MIT License. See LICENSE for more information.
