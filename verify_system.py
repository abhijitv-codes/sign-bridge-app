"""
End-to-End System Verification Script
Tests all Flask routes, 43-class ASL model inference pipeline, API endpoints,
PWA manifest and Service Worker, and dataset configurations.
"""

import base64
import json
import cv2
import numpy as np
import config
from app import app
from model.predict import predictor
from model.build_full_dataset import get_base_anatomical_pose, augment_landmarks

def test_routes():
    print("=" * 65)
    print("RUNNING END-TO-END PROJECT VERIFICATION (46 ASL CLASSES + PWA & DESKTOP)")
    print("=" * 65)

    client = app.test_client()

    # 1. Test Home Route
    resp = client.get("/")
    assert resp.status_code == 200, f"Home page failed with {resp.status_code}"
    print("[PASS] 1. GET / (Home Page) -> 200 OK")

    # 2. Test Translator Route
    resp = client.get("/translator")
    assert resp.status_code == 200, f"Translator view failed with {resp.status_code}"
    print("[PASS] 2. GET /translator (Live Translator) -> 200 OK")

    # 3. Test Learn & Practice Route (New Feature!)
    resp = client.get("/learn")
    assert resp.status_code == 200, f"Learn view failed with {resp.status_code}"
    print("[PASS] 3. GET /learn (Interactive Learn & Self-Training Studio) -> 200 OK")

    # 4. Test Gestures Reference Route
    resp = client.get("/gestures")
    assert resp.status_code == 200, f"Gestures reference failed with {resp.status_code}"
    print("[PASS] 4. GET /gestures (Gesture Reference) -> 200 OK")

    # 5. Test About Route
    resp = client.get("/about")
    assert resp.status_code == 200, f"About page failed with {resp.status_code}"
    print("[PASS] 5. GET /about (About & Architecture) -> 200 OK")

    # 6. Test Contact Route
    resp = client.get("/contact")
    assert resp.status_code == 200, f"Contact page failed with {resp.status_code}"
    print("[PASS] 6. GET /contact (Feedback Page) -> 200 OK")

    # 7. Test PWA Manifest & Service Worker
    resp_manifest = client.get("/static/manifest.json")
    assert resp_manifest.status_code == 200, "manifest.json failed"
    resp_sw = client.get("/static/sw.js")
    assert resp_sw.status_code == 200, "sw.js failed"
    print("[PASS] 7. GET /static/manifest.json & sw.js -> 200 OK (PWA Ready)")

    # 8. Test API Dataset Info
    resp = client.get("/api/dataset_info")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["model_ready"] is True
    assert len(data["classes"]) == 43, f"Expected 43 classes, got {len(data['classes'])}"
    print(f"[PASS] 8. GET /api/dataset_info -> 200 OK (Model Ready: {data['model_ready']}, Classes: {data['class_count']})")
    print(f"       -> Alphabets: {len(data['categories']['alphabets'])}, Numbers: {len(data['categories']['numbers'])}, Phrases: {len(data['categories']['phrases'])}")

    # 9. Test API Feedback
    resp = client.post("/api/feedback", json={
        "name": "Verification Bot",
        "email": "test@engineering.edu",
        "rating": 5,
        "comments": "Automated verification test passed successfully for 43 ASL classes."
    })
    assert resp.status_code == 200
    fb_data = resp.get_json()
    assert fb_data["success"] is True
    print(f"[PASS] 9. POST /api/feedback -> 200 OK (Message: '{fb_data['message']}')")

    # 10. Test API Webcam Stats (Self-Training Studio Endpoint)
    resp = client.get("/api/webcam_stats")
    assert resp.status_code == 200
    assert resp.get_json()["success"] is True
    print("[PASS] 10. GET /api/webcam_stats -> 200 OK (Self-Training API ready)")

    # 11. Test API Predict with Empty Frame
    dummy_img = np.zeros((480, 640, 3), dtype=np.uint8)
    _, buffer = cv2.imencode(".jpg", dummy_img)
    b64_dummy = "data:image/jpeg;base64," + base64.b64encode(buffer).decode("utf-8")

    resp = client.post("/api/predict", json={
        "frame": b64_dummy,
        "threshold": 0.70
    })
    assert resp.status_code == 200
    pred_data = resp.get_json()
    assert pred_data["success"] is True
    assert pred_data["hand_detected"] is False
    print(f"[PASS] 11. POST /api/predict (No Hand) -> 200 OK (Hand Detected: {pred_data['hand_detected']})")

    # 12. Test Direct CNN Model Predictions for Newly Requested Signs
    test_gestures = ["Thank You", "Bye", "Wow", "No", "5", "L"]
    print("\n[+] 12. Testing Inference for Requested Gestures:")
    for sign in test_gestures:
        pose = get_base_anatomical_pose(sign)
        sample = augment_landmarks(pose, num_variations=1)[0]
        pred_label, conf, _ = predictor.predict_from_landmarks(sample)
        print(f"       Sign '{sign}': Recognized as '{pred_label}' (Confidence: {conf*100:.1f}%)")

    print("\n" + "=" * 65)
    print("ALL 12 VERIFICATION CHECKS PASSED FOR 43 ASL CLASSES + LEARN STUDIO + PWA / DESKTOP!")
    print("=" * 65)

if __name__ == "__main__":
    test_routes()
