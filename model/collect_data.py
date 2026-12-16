"""
Dataset Collection Utility: Collect Hand Gesture Samples via Webcam
Allows users to record custom labeled sign language gestures using MediaPipe.
"""

import argparse
import os
import pickle
import sys
import time
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np

import config
from model.preprocessing import extract_landmarks_from_frame, normalize_landmarks

try:
    import mediapipe as mp
    mp_hands = mp.solutions.hands
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    MEDIAPIPE_AVAILABLE = False


def append_samples_to_dataset(new_samples: list, gesture_label: str):
    """
    Appends real webcam samples to the separate webcam training file.
    """
    config.DATASET_DIR.mkdir(parents=True, exist_ok=True)
    existing_data = []
    existing_labels = []

    if config.WEBCAM_DATA_PICKLE_PATH.exists():
        try:
            with open(config.WEBCAM_DATA_PICKLE_PATH, "rb") as f:
                content = pickle.load(f)
                if isinstance(content, dict) and "data" in content and "labels" in content:
                    existing_data = content["data"]
                    existing_labels = content["labels"]
        except Exception as e:
            print(f"[!] Warning reading existing webcam dataset: {e}")

    # Add new samples
    for sample in new_samples:
        existing_data.append(sample.tolist() if isinstance(sample, np.ndarray) else sample)
        existing_labels.append(gesture_label)

    with open(config.WEBCAM_DATA_PICKLE_PATH, "wb") as f:
        pickle.dump({"data": existing_data, "labels": existing_labels, "source": "webcam"}, f)

    print(f"\n[+] Saved {len(new_samples)} webcam samples for '{gesture_label}'. Total webcam samples: {len(existing_data)}")


def run_data_collector(gesture_label: str, target_samples: int = 100, camera_id: int = 0):
    """
    Launches an interactive OpenCV webcam window to record hand landmark samples.
    """
    if not MEDIAPIPE_AVAILABLE:
        print("[!] Error: MediaPipe is required to collect landmark data.")
        return

    hands_detector = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.5
    )

    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        print(f"[!] Error: Could not open camera {camera_id}.")
        return

    print("=" * 60)
    print(f"  DATA COLLECTION FOR GESTURE: '{gesture_label}'")
    print(f"  Target Samples: {target_samples}")
    print("=" * 60)
    print("Instructions:")
    print("  - Position your hand in the camera frame.")
    print("  - Press 's' to START recording.")
    print("  - Press 'q' to QUIT at any time.")
    print("=" * 60)

    recording = False
    collected_samples = []
    countdown = 3
    countdown_start = None

    while cap.isOpened() and len(collected_samples) < target_samples:
        ret, frame = cap.read()
        if not ret:
            print("[!] Error reading frame from camera.")
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        # Extract landmarks
        raw_landmarks, norm_landmarks, annotated, detected = extract_landmarks_from_frame(frame, hands_detector)

        # Overlay UI Information
        color = (0, 255, 0) if detected else (0, 0, 255)
        status_text = "Hand Detected" if detected else "No Hand"
        cv2.putText(annotated, f"Status: {status_text}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.putText(annotated, f"Gesture: {gesture_label}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 200, 0), 2)
        cv2.putText(annotated, f"Collected: {len(collected_samples)} / {target_samples}", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        # Handle recording states
        if not recording:
            cv2.putText(annotated, "Press 's' to START Recording | 'q' to Cancel", (20, h - 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        else:
            if countdown_start is not None and time.time() - countdown_start < countdown:
                remaining = int(countdown - (time.time() - countdown_start)) + 1
                cv2.putText(annotated, f"Get Ready: {remaining}...", (w // 2 - 120, h // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 165, 255), 3)
            else:
                cv2.putText(annotated, "RECORDING SAMPLES...", (20, h - 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                if detected and norm_landmarks is not None:
                    collected_samples.append(norm_landmarks)
                    time.sleep(0.04)  # Small delay between frames

        cv2.imshow("Hand Gesture Data Collector", annotated)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("s") and not recording:
            recording = True
            countdown_start = time.time()
        elif key == ord("q"):
            print("[!] Collection aborted by user.")
            break

    cap.release()
    cv2.destroyAllWindows()

    if collected_samples:
        append_samples_to_dataset(collected_samples, gesture_label)
        print("[+] Collection complete!")
        print("[*] To train the model with new data, run: python model/train.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Collect hand gesture samples for dataset.")
    parser.add_argument("--gesture", type=str, default="Hello", help="Gesture label name")
    parser.add_argument("--samples", type=int, default=100, help="Number of samples to record")
    parser.add_argument("--camera", type=int, default=0, help="Webcam device ID (default: 0)")
    args = parser.parse_args()

    run_data_collector(args.gesture, args.samples, args.camera)
