import cv2
import time
import numpy as np
import torch
from ultralytics import YOLO
from collections import deque

MODEL = "yolov8s.pt"
CONF_THR = 0.45
IOU_THR = 0.5
PERSON_CLASS = 0
USE_GPU = True
SMOOTH_WINDOW = 5
ALERT_THRESHOLD = 1

# ---------- DEVICE SELECTION ----------
if USE_GPU and torch.cuda.is_available():
    device = "cuda"
    print("🚀 Using NVIDIA CUDA GPU:", torch.cuda.get_device_name(0))
else:
    device = "cpu"
    print("⚠ Using CPU")
    
# ---------- LOAD MODEL ----------
model = YOLO(MODEL)
model.to(device)

# Enable FP16 for faster inference
if device == "cuda":
    model.model.half()

predict_kwargs = dict(conf=CONF_THR, iou=IOU_THR, verbose=False, half=True)

# ---------- VIDEO ----------
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Cannot open webcam")

fps_time = time.time()
count_hist = deque(maxlen=SMOOTH_WINDOW)

print("Press 'q' to exit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Resize to improve FPS
    frame = cv2.resize(frame, (640, 480))
    vis = frame.copy()

    # GPU Inference using tracking (persistent IDs)
    results = model.track(vis, device=device, persist=True, **predict_kwargs)

    boxes = []
    r = results[0]

    for box in r.boxes:
        cls_id = int(box.cls)
        if cls_id != PERSON_CLASS:
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf)

        # ignore tiny boxes
        if (x2 - x1) < 10 or (y2 - y1) < 20:
            continue

        boxes.append((x1, y1, x2, y2, conf))

    # Drawing detections
    for (x1, y1, x2, y2, conf) in boxes:
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 200, 0), 2)
        cv2.putText(vis, f"{conf:.2f}", (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)

    # Smoothed count
    count_hist.append(len(boxes))
    smooth_count = int(sum(count_hist) / len(count_hist))

    cv2.putText(vis, f"Count: {smooth_count}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

    if smooth_count > ALERT_THRESHOLD:
        cv2.putText(vis, "⚠ CROWD LIMIT EXCEEDED!", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    # FPS Calculation
    fps = 1.0 / (time.time() - fps_time)
    fps_time = time.time()

    cv2.putText(vis, f"FPS: {fps:.1f}", (10, vis.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)

    cv2.imshow("YOLOv8 - GPU Optimized Person Detection", vis)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Closed!")