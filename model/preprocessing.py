"""
Hand Landmark and Frame Preprocessing Module
Extracts, normalizes, and renders MediaPipe hand landmarks.
Supports both MediaPipe Tasks API (modern) and solutions API (legacy).
"""

import base64
import os
from pathlib import Path
import urllib.request
import cv2
import numpy as np
import config

# Standard 21 Hand Landmark skeletal connections
HAND_CONNECTIONS = [
    # Palm Base
    (0, 1), (0, 5), (5, 9), (9, 13), (13, 17), (0, 17),
    # Thumb
    (1, 2), (2, 3), (3, 4),
    # Index Finger
    (5, 6), (6, 7), (7, 8),
    # Middle Finger
    (9, 10), (10, 11), (11, 12),
    # Ring Finger
    (13, 14), (14, 15), (15, 16),
    # Pinky Finger
    (17, 18), (18, 19), (19, 20)
]

# Check for MediaPipe availability
try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    mp = None
    MEDIAPIPE_AVAILABLE = False


def ensure_hand_landmarker_model() -> Path:
    """
    Ensures that hand_landmarker.task model file is present.
    Downloads it from official Google repository if missing.
    """
    model_dir = config.MODEL_DIR
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = config.HAND_LANDMARKER_PATH

    if not model_path.exists():
        url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
        try:
            print("[*] Downloading MediaPipe hand_landmarker.task...")
            urllib.request.urlretrieve(url, model_path)
            print("[+] MediaPipe hand_landmarker.task downloaded successfully.")
        except Exception as e:
            print(f"[!] Warning downloading hand_landmarker.task: {e}")

    return model_path


def decode_base64_image(image_data: str) -> np.ndarray:
    """
    Decodes a base64 or Data URI string into an OpenCV BGR image array.
    """
    if "," in image_data:
        image_data = image_data.split(",", 1)[1]
    
    img_bytes = base64.b64decode(image_data)
    np_arr = np.frombuffer(img_bytes, np.uint8)
    image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    return image


def encode_image_to_base64(image: np.ndarray, quality: int = 85) -> str:
    """
    Encodes an OpenCV BGR image into a base64 JPEG Data URI string.
    """
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    _, buffer = cv2.imencode(".jpg", image, encode_param)
    b64_str = base64.b64encode(buffer).decode("utf-8")
    return f"data:image/jpeg;base64,{b64_str}"


def preprocess_frame_image(frame: np.ndarray, target_size=(224, 224)) -> np.ndarray:
    """
    Resizes image frame to target_size (224x224) and normalizes pixel values to [0, 1].
    """
    resized = cv2.resize(frame, target_size, interpolation=cv2.INTER_AREA)
    normalized = resized.astype(np.float32) / 255.0
    return normalized


def normalize_landmarks(raw_landmarks: list) -> np.ndarray:
    """
    Normalizes 21 3D hand landmarks:
    1. Translation invariance: center coordinates around the wrist landmark (index 0).
    2. Scale invariance: normalize by the maximum euclidean distance from the wrist.
    
    Returns:
        np.ndarray of shape (21, 3) with dtype float32.
    """
    if len(raw_landmarks) != 21:
        raise ValueError(f"Expected 21 hand landmarks, received {len(raw_landmarks)}")

    # Extract coordinates as numpy array: shape (21, 3)
    coords = np.array([[pt["x"], pt["y"], pt["z"]] for pt in raw_landmarks], dtype=np.float32)

    # Landmark 0 is the wrist root
    wrist = coords[0]

    # Shift wrist to origin (0, 0, 0)
    relative_coords = coords - wrist

    # Compute maximum euclidean distance from the wrist to any landmark
    distances = np.linalg.norm(relative_coords, axis=1)
    max_dist = np.max(distances)

    if max_dist < 1e-6:
        max_dist = 1.0

    # Scale normalize
    normalized_coords = relative_coords / max_dist
    return normalized_coords


def draw_hand_skeleton(image: np.ndarray, raw_landmarks: list) -> np.ndarray:
    """
    Draws hand landmark joints and connecting bones on an OpenCV frame
    using a high-contrast modern cyan/sky-blue aesthetic.
    """
    h, w, _ = image.shape
    pixel_points = []

    for lm in raw_landmarks:
        px = int(lm["x"] * w)
        py = int(lm["y"] * h)
        pixel_points.append((px, py))

    # Draw connecting bone lines
    for start_idx, end_idx in HAND_CONNECTIONS:
        if start_idx < len(pixel_points) and end_idx < len(pixel_points):
            pt1 = pixel_points[start_idx]
            pt2 = pixel_points[end_idx]
            cv2.line(image, pt1, pt2, (255, 200, 0), 2, cv2.LINE_AA)  # Cyan/Sky-Blue in BGR

    # Draw joint nodes
    for i, pt in enumerate(pixel_points):
        # Larger circle for fingertip and wrist
        radius = 5 if i in (0, 4, 8, 12, 16, 20) else 3
        color = (0, 140, 255) if i in (0, 4, 8, 12, 16, 20) else (255, 255, 255)
        cv2.circle(image, pt, radius + 1, (20, 20, 20), -1, cv2.LINE_AA)
        cv2.circle(image, pt, radius, color, -1, cv2.LINE_AA)

    return image


def extract_landmarks_from_frame(frame: np.ndarray, hands_detector):
    """
    Processes a BGR OpenCV image frame with MediaPipe Hand Landmarker.
    
    Returns:
        (raw_landmarks, normalized_landmarks, annotated_frame, hand_detected)
    """
    if frame is None or hands_detector is None:
        return None, None, frame, False

    annotated_frame = frame.copy()
    h, w, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    detected_landmarks = None

    # Handle modern MediaPipe Tasks API (vision.HandLandmarker)
    if hasattr(hands_detector, "detect"):
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        detection_result = hands_detector.detect(mp_image)
        if detection_result.hand_landmarks and len(detection_result.hand_landmarks) > 0:
            detected_landmarks = detection_result.hand_landmarks[0]

    # Handle legacy MediaPipe Solutions API (mp.solutions.hands.Hands)
    elif hasattr(hands_detector, "process"):
        results = hands_detector.process(rgb_frame)
        if results.multi_hand_landmarks and len(results.multi_hand_landmarks) > 0:
            detected_landmarks = results.multi_hand_landmarks[0].landmark

    if detected_landmarks is None:
        return None, None, annotated_frame, False

    # Extract 21 landmark dictionary
    raw_landmarks = []
    for lm in detected_landmarks:
        raw_landmarks.append({
            "x": float(lm.x),
            "y": float(lm.y),
            "z": float(getattr(lm, "z", 0.0))
        })

    # Render hand skeleton onto preview frame
    draw_hand_skeleton(annotated_frame, raw_landmarks)

    # Compute translation & scale normalized tensor (21, 3)
    normalized_landmarks = normalize_landmarks(raw_landmarks)

    return raw_landmarks, normalized_landmarks, annotated_frame, True
