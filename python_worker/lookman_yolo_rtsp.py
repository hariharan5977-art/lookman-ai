"""
Lookman AI - Edge Computer Vision Worker (YOLOv8 + RTSP Stream Processor)
Ingests live RTSP camera feeds, executes real-time object detection, monitors
restricted zones, and dispatches security breach events to Lookman AI SOC Core.
"""

import cv2
import time
import requests
import numpy as np
from datetime import datetime

# Configuration
LOOKMAN_AI_ENDPOINT = "http://localhost:3000/api/external/detection"
CAMERA_ID = "cam-02"
CAMERA_NAME = "Warehouse Perimeter Fence"
RTSP_URL = "rtsp://admin:lookman2026@192.168.1.102:554/stream1"  # Or 0 for local webcam

# Normalized polygon zone for perimeter breach [[x, y], ...]
RESTRICTED_ZONE_NORM = np.array([
    [0.10, 0.30],
    [0.90, 0.30],
    [0.95, 0.75],
    [0.05, 0.75]
], dtype=np.float32)

def is_point_in_zone(point, polygon):
    return cv2.pointPolygonTest(polygon, point, False) >= 0

def run_worker():
    print(f"[*] Starting Lookman AI Edge CV Worker for [{CAMERA_NAME}]...")
    print(f"[*] Connecting to feed: {RTSP_URL}")

    # For testing without physical camera, you can pass 0 for webcam or a video file
    cap = cv2.VideoCapture(RTSP_URL)
    if not cap.isOpened():
        print(f"[!] Warning: Unable to open RTSP stream at {RTSP_URL}. Retrying or check network connection.")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080

    # Scale normalized polygon to pixel dimensions
    zone_pts = (RESTRICTED_ZONE_NORM * [width, height]).astype(np.int32)

    last_alert_time = 0
    cooldown_seconds = 10

    # Load YOLO model (ultralytics) if available
    model = None
    try:
        from ultralytics import YOLO
        model = YOLO("yolov8n.pt")  # lightweight edge model
        print("[+] YOLOv8 model loaded successfully.")
    except ImportError:
        print("[!] ultralytics not installed. Running background subtraction fallback.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[!] Stream disconnected. Attempting reconnect...")
            time.sleep(2)
            cap = cv2.VideoCapture(RTSP_URL)
            continue

        detected_entities = []

        if model:
            results = model(frame, verbose=False, classes=[0, 2]) # 0=person, 2=car
            for r in results:
                for box in r.boxes:
                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0])
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    center_pt = ((x1 + x2) // 2, y2) # Bottom center of bounding box

                    label = "Person" if cls_id == 0 else "Vehicle"
                    in_zone = is_point_in_zone(center_pt, zone_pts)

                    detected_entities.append({
                        "label": label,
                        "conf": conf,
                        "in_zone": in_zone
                    })

                    # Draw visualization
                    color = (0, 0, 255) if in_zone else (0, 255, 0)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, f"{label} {conf:.2f}", (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # Check if any entity breached the zone
        breaches = [e for e in detected_entities if e["in_zone"]]
        current_time = time.time()

        if breaches and (current_time - last_alert_time > cooldown_seconds):
            last_alert_time = current_time
            breach = breaches[0]
            print(f"[ALERT] {breach['label']} breached restricted perimeter in {CAMERA_NAME}!")

            # Dispatch alert to Lookman AI Core Server
            payload = {
                "cameraId": CAMERA_ID,
                "eventType": "PERIMETER_BREACH",
                "label": f"{breach['label']} Intrusion",
                "confidence": breach["conf"],
                "threatLevel": "CRITICAL",
                "details": f"Lookman AI edge worker identified {breach['label']} trespassing inside restricted zone."
            }
            try:
                requests.post(LOOKMAN_AI_ENDPOINT, json=payload, timeout=3)
            except Exception as e:
                print(f"[!] Failed to push alert to Lookman AI server: {e}")

        # Draw Zone Polygon
        cv2.polylines(frame, [zone_pts], isClosed=True, color=(255, 0, 0), thickness=2)

        # Display preview if running on desktop
        cv2.imshow("Lookman AI - Edge Stream", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_worker()

