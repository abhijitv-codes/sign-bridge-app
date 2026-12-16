# Sign Bridge App

![Sign Bridge App hand landmark diagram](docs/SignBridge-Cover.png)

A webcam-based Python application for fingerspelling and selected phrases. The browser sends frames to a local Flask server. MediaPipe extracts 21 hand landmarks, a Conv1D classifier predicts a label, and the browser can speak the assembled text.

[Read the case study](docs/SignBridge-Case-Study.pdf) · [Watch the illustrated overview](docs/SignBridge-Overview.mp4)

## Run on Windows
## 📸 Application Showcase

Explore the key features and user interface of SignBridge AI.

### 🏠 Homepage

The central dashboard provides access to live gesture
translation, interactive learning, gesture references
and technical documentation.

![Homepage](docs/Home%20page.png)

---

### 🎥 Real-Time Gesture Translator

A webcam-powered interface featuring gesture recognition,
adjustable confidence thresholds, prediction smoothing,
sentence construction and text-to-speech functionality.

![Live Translator](docs/live%20translator.png)

---

### 🎓 Interactive Learning & Practice

An interactive learning environment featuring real-time
hand landmark tracking, gesture validation, corrective
feedback, quizzes and gamified progress tracking.

![Gesture Practice](docs/gesture%20practice.png)

---

### 📚 Gesture Reference Library

A searchable collection of 43 gesture reference entries,
including alphabets, numbers and selected phrases,
with photographic examples and hand positioning tips.

![Gesture Reference](docs/gesture%20reference.png)

---

### ⚙️ About & System Architecture

An overview of the project's objectives, computer vision
approach, deep learning architecture and comparison with
traditional hardware-based recognition systems.

![About and Architecture](docs/About%20and%20Architecture.png)

---
From the repository root in PowerShell, with Python installed:

~~~powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe app.py
~~~

Open http://127.0.0.1:5000/ and select the translator. Allow camera access when requested. For a desktop window run the same Python command with desktop_app.py instead of app.py.

## Features and limits

- 43 configured labels covering letters, digits and seven phrases. Static handshapes cannot represent continuous ASL or reliably distinguish signs that require motion.
- Gesture reference, practice mode, browser speech output and a prediction API.
- Keep this development server local. Feedback and recorded samples are stored locally. Retraining changes model files and requires separate training data.

## Repository guide

- app.py and config.py define Flask routes and recognition settings.
- model/ contains preprocessing, prediction and training code.
- templates/ and static/ contain the interface.
- trained_model/ includes the Keras classifier, labels, training metrics and MediaPipe task file. Raw datasets, user feedback and webcam samples are excluded.
- docs/ contains portfolio materials. The video illustrates the workflow.

## Credits

Gesture reference images are from [ASL-HG by Md. Famidul Islam Pranto et al.](https://data.mendeley.com/datasets/j4y5w2c8w9/1) under CC BY 4.0. See [image credits](static/images/gestures/ATTRIBUTION.txt) for details. The hand detector uses [Google MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker).
