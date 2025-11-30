# YOLOv8 Real-Time Person Counting System

## Overview
This project uses **YOLOv8 Object Detection** to count people in real-time from a **webcam feed**.  
The system is optimized to run on **NVIDIA GPU (CUDA)** for high FPS performance.  
If CUDA is unavailable, it automatically falls back to **CPU mode**.

This application is a part of **Smart Surveillance** use cases in **5G Lab** environments.

---

## Key Features
 * Real-time object detection using **YOLOv8s**  
 * **Person-only filtering** (ignores other objects)  
 * Live **person count overlay**  
 * **Crowd threshold alert** displayed on frame  
 * **Smooth FPS performance** with frame resizing  
 * GPU acceleration with **FP16 precision**  
 * Automatically falls back to CPU if GPU unavailable  

---

## Technologies Used

YOLOv8 -> Person detection model 
OpenCV -> Video streaming & visualization 
PyTorch (CUDA) -> GPU acceleration 
NumPy -> Computation & processing 

---

## Project Structure
```
person_counter/
│
├── yolov8s.pt                # Pre-trained model (downloaded automatically)
├── smart_person_counter.py    # Main script (your provided code)
├── README.md                  # Project documentation
└── requirements.txt           # Python dependencies

````

---

##  Installation

### 1️⃣ Create Virtual Environment
```bash
python -m venv .venv
````

Activate:

**Windows:**

```bash
.\.venv\Scripts\activate
```

---

### 2️⃣ Install Dependencies

```bash
pip install ultralytics opencv-python torch torchvision torchaudio
```

---

## Run the System

```bash
python smart_person_counter.py
```

Exit anytime using:

```
Press 'q'
```

---

## Output Visualization

Display overlay includes:

| Display Element | Meaning                           |
| --------------- | --------------------------------- |
| Count           | Smooth number of detected persons |
| FPS             | Processing performance per frame  |
| Alert           | Triggered when threshold exceeded |

Example alert:

```
⚠ CROWD LIMIT EXCEEDED!
```

---

GPU mode enables:

* Faster YOLO inference
* Higher FPS
* Better real-time use in CCTV/5G systems

---

## Possible Enhancements

Future add-ons for Smart Crowd Analytics:

🔹 Entry/Exit direction tracking
🔹 Heatmap of crowd density
🔹 Risk score analytics
🔹 Audio alert on high risk
🔹 Logging for security analytics

---