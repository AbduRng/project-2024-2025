#python deploy_realtime.py

import cv2
import numpy as np
import json
import os
import platform
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array

# Load Model and Classes

model = load_model("mask_detector_final.keras")

with open("class_indices.json", "r") as f:
    class_indices = json.load(f)

idx_to_class = {v: k for k, v in class_indices.items()}
print("Model and classes loaded:", idx_to_class)

# Beep Sound Function

def play_alert():
    system = platform.system()
    if system == "Windows":
        import winsound
        winsound.Beep(1000, 300)  # frequency=1000Hz, duration=300ms
    else:
        # Linux/Mac fallback
        os.system("play -nq -t alsa synth 0.3 sine 1000 >/dev/null 2>&1 || echo -e '\a'")

# Real-Time Detection

cap = cv2.VideoCapture(0)  # open webcam

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Preprocess frame
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img, (224, 224))
    img_array = img_to_array(img_resized) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Predict probabilities for all classes
    pred = model.predict(img_array, verbose=0)[0]

    # Pick top class
    label_idx = np.argmax(pred)
    label = idx_to_class[label_idx]
    confidence = pred[label_idx]

    # Bounding box (centered rectangle)
    h, w, _ = frame.shape
    box_size = min(h, w) // 2
    x1, y1 = (w - box_size) // 2, (h - box_size) // 2
    x2, y2 = x1 + box_size, y1 + box_size
    color = (0, 255, 0) if label == "with_mask" else (0, 0, 255)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    # Show top prediction
    cv2.putText(frame, f"{label} ({confidence*100:.1f}%)",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

    # Show all class probabilities
    y0, dy = 60, 25
    for i, (cls, idx) in enumerate(class_indices.items()):
        prob = pred[idx] * 100
        txt_color = (0, 255, 0) if cls == "with_mask" else (0, 0, 255)
        cv2.putText(frame, f"{cls}: {prob:.1f}%",
                    (10, y0 + i * dy), cv2.FONT_HERSHEY_SIMPLEX, 0.7, txt_color, 2)

    # Trigger alert if NOT wearing mask correctly
    if label != "with_mask":
        play_alert()

    # Show frame
    cv2.imshow("Real-Time Mask Detection", frame)

    # Quit with 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()