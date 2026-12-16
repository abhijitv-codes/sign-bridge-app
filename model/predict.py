"""
Gesture Predictor Module
Provides inference, landmark extraction, confidence thresholding,
and temporal prediction smoothing.
"""

import collections
import json
import logging
import pickle
import threading
import time
from pathlib import Path
from typing import Dict, Any, Optional, Tuple

import numpy as np

import config
from model.preprocessing import (
    decode_base64_image,
    encode_image_to_base64,
    extract_landmarks_from_frame,
    MEDIAPIPE_AVAILABLE
)

logger = logging.getLogger(__name__)


class GesturePredictor:
    """
    Manages MediaPipe Hand detector and CNN Model inference
    with temporal smoothing and confidence filtering.
    """

    def __init__(self):
        self.lock = threading.Lock()
        self.model = None
        self.classes = []
        self.label_encoder = None
        self.hands_detector = None
        
        # Temporal smoothing buffer
        self.prediction_buffer = collections.deque(maxlen=config.PREDICTION_BUFFER_SIZE)
        self.last_added_gesture = None
        self.last_added_time = 0.0

        # Initialize components
        self._init_mediapipe()
        self.reload_model()

    def _init_mediapipe(self):
        """Initializes the MediaPipe Hand Landmarker detector."""
        if not MEDIAPIPE_AVAILABLE:
            logger.warning("MediaPipe is not installed or available.")
            self.hands_detector = None
            return

        try:
            from model.preprocessing import ensure_hand_landmarker_model
            # Try modern MediaPipe Tasks Vision API first
            try:
                from mediapipe.tasks import python
                from mediapipe.tasks.python import vision

                model_asset_path = ensure_hand_landmarker_model()
                base_options = python.BaseOptions(model_asset_path=str(model_asset_path))
                options = vision.HandLandmarkerOptions(
                    base_options=base_options,
                    num_hands=config.MEDIAPIPE_MAX_HANDS,
                    min_hand_detection_confidence=config.MEDIAPIPE_MIN_DETECTION_CONFIDENCE,
                    min_tracking_confidence=config.MEDIAPIPE_MIN_TRACKING_CONFIDENCE
                )
                self.hands_detector = vision.HandLandmarker.create_from_options(options)
                logger.info("MediaPipe HandLandmarker (Tasks API) initialized successfully.")
                return
            except Exception as e_tasks:
                logger.info(f"MediaPipe Tasks API not used ({e_tasks}), falling back to Solutions API...")

            # Fallback to legacy solutions API if available
            import mediapipe as mp
            if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
                self.hands_detector = mp.solutions.hands.Hands(
                    static_image_mode=False,
                    max_num_hands=config.MEDIAPIPE_MAX_HANDS,
                    min_detection_confidence=config.MEDIAPIPE_MIN_DETECTION_CONFIDENCE,
                    min_tracking_confidence=config.MEDIAPIPE_MIN_TRACKING_CONFIDENCE
                )
                logger.info("MediaPipe Hands (Legacy Solutions API) initialized successfully.")
                return

            logger.warning("Neither MediaPipe Tasks nor Solutions API could be initialized.")
            self.hands_detector = None
        except Exception as e:
            logger.error(f"Failed to initialize MediaPipe Hands: {e}")
            self.hands_detector = None

    def reload_model(self) -> bool:
        """Loads or reloads the trained CNN model and class mappings."""
        with self.lock:
            self.model = None
            self.classes = list(config.DEFAULT_GESTURE_CLASSES)
            self.label_encoder = None

            # Verify valid model metrics exist
            try:
                with open(config.METRICS_PATH, "r", encoding="utf-8") as f:
                    metrics = json.load(f)
            except Exception:
                metrics = {}
            valid_sources = (
                "ASL-HG",
                "ASL-HG + Landmark augmentation",
                "ASL-HG + Kaggle + Webcam + Landmark augmentation",
                "ASL-HG + Landmark augmentation + left-right mirror augmentation",
                "ASL-HG + left-right mirror augmentation + Landmark augmentation",
                "Kaggle",
                "Kaggle Human Hand Signs",
            )
            if metrics and metrics.get("dataset_source") not in valid_sources:
                logger.info(f"Model dataset source: {metrics.get('dataset_source')}")

            # 1. Load Classes / Labels mapping
            if config.CLASSES_PATH.exists():
                try:
                    with open(config.CLASSES_PATH, "r", encoding="utf-8") as f:
                        self.classes = json.load(f)
                    logger.info(f"Loaded {len(self.classes)} gesture classes from {config.CLASSES_PATH}")
                except Exception as e:
                    logger.error(f"Error loading classes.json: {e}")

            if not self.classes and config.LABELS_PATH.exists():
                try:
                    with open(config.LABELS_PATH, "rb") as f:
                        encoder = pickle.load(f)
                        self.label_encoder = encoder
                        if hasattr(encoder, "classes_"):
                            self.classes = list(encoder.classes_)
                        elif isinstance(encoder, (list, tuple)):
                            self.classes = list(encoder)
                    logger.info(f"Loaded {len(self.classes)} classes from labels.pickle")
                except Exception as e:
                    logger.error(f"Error loading labels.pickle: {e}")

            # 2. Load Keras Model
            model_path = None
            if config.KERAS_MODEL_PATH.exists():
                model_path = config.KERAS_MODEL_PATH
            elif config.H5_MODEL_PATH.exists():
                model_path = config.H5_MODEL_PATH

            if model_path is not None:
                try:
                    import tensorflow as tf
                    self.model = tf.keras.models.load_model(str(model_path))
                    logger.info(f"Trained CNN model loaded successfully from {model_path}")
                    return True
                except Exception as e:
                    logger.error(f"Error loading model from {model_path}: {e}")
                    self.model = None
                    return False
            else:
                logger.warning("No trained model file found. Please run model training.")
                return False

    @property
    def is_model_ready(self) -> bool:
        return self.model is not None and len(self.classes) > 0

    def get_supported_classes(self) -> list:
        if self.classes:
            return list(self.classes)
        return list(config.DEFAULT_GESTURE_CLASSES)

    def predict_from_landmarks(
        self, normalized_landmarks: np.ndarray, mode: str = "all"
    ) -> Tuple[Optional[str], float, Dict[str, float]]:
        """
        Runs CNN inference on normalized landmark tensor of shape (21, 3).
        Args:
            normalized_landmarks: normalized 21x3 landmarks tensor.
            mode: recognition mode filter ("all", "alphanumeric", "alphabets", "numbers", "phrases").
        Returns:
            (predicted_gesture, confidence, probability_distribution)
        """
        if not self.is_model_ready or normalized_landmarks is None:
            return None, 0.0, {}

        # Prepare batch input: shape (1, 21, 3)
        input_tensor = np.expand_dims(normalized_landmarks, axis=0)

        # CNN Forward Pass
        predictions = np.copy(self.model.predict(input_tensor, verbose=0)[0])

        # Filter predictions based on recognition mode to prevent letter/phrase collisions
        allowed_set = None
        mode_clean = str(mode or "all").lower().strip()
        if mode_clean in {"alphanumeric", "letters_numbers", "fingerspelling"}:
            allowed_set = set(config.ASL_ALPHABETS + config.ASL_NUMBERS)
        elif mode_clean in {"alphabets", "letters"}:
            allowed_set = set(config.ASL_ALPHABETS)
        elif mode_clean in {"numbers", "digits"}:
            allowed_set = set(config.ASL_NUMBERS)
        elif mode_clean in {"phrases", "words"}:
            allowed_set = set(config.ASL_PHRASES)

        if allowed_set is not None:
            mask = np.array([1.0 if cls in allowed_set else 0.0 for cls in self.classes], dtype=np.float32)
            filtered_preds = predictions * mask
            sum_preds = float(np.sum(filtered_preds))
            if sum_preds > 1e-7:
                predictions = filtered_preds / sum_preds
            else:
                predictions = filtered_preds

        max_idx = int(np.argmax(predictions))
        raw_confidence = float(predictions[max_idx])

        # Map to class dictionary
        prob_dict = {}
        for i, class_name in enumerate(self.classes):
            if i < len(predictions):
                if allowed_set is None or class_name in allowed_set:
                    prob_dict[class_name] = round(float(predictions[i]), 4)

        if max_idx < len(self.classes) and raw_confidence > 0.0:
            predicted_class = self.classes[max_idx]
        else:
            predicted_class = "Unknown"

        return predicted_class, raw_confidence, prob_dict

    def update_smoothing_buffer(self, raw_gesture: Optional[str], confidence: float, threshold: float) -> Tuple[Optional[str], bool]:
        """
        Applies rolling window temporal majority voting to eliminate frame flickering.
        Returns:
            (smoothed_gesture, is_stable)
        """
        if raw_gesture is not None and confidence >= threshold:
            self.prediction_buffer.append(raw_gesture)
        else:
            self.prediction_buffer.append(None)

        if not self.prediction_buffer:
            return None, False

        # Count frequencies in recent buffer
        counts = collections.Counter(self.prediction_buffer)
        most_common, freq = counts.most_common(1)[0]

        # Majority criterion: at least 60% of the buffer must agree
        majority_min = int(np.ceil(self.prediction_buffer.maxlen * 0.60))
        if most_common is not None and freq >= majority_min:
            return most_common, True

        return None, False

    def process_frame(
        self,
        frame_data_uri: str,
        threshold: float = config.CONFIDENCE_THRESHOLD,
        mode: str = "all"
    ) -> Dict[str, Any]:
        """
        Processes an incoming base64 frame:
        1. Decodes image.
        2. MediaPipe landmark extraction & visualization.
        3. Normalization.
        4. CNN classification with confidence thresholding & mode filtering.
        5. Temporal smoothing.
        6. Returns structured response with base64 annotated preview.
        """
        start_time = time.time()

        try:
            frame = decode_base64_image(frame_data_uri)
        except Exception as e:
            return {
                "success": False,
                "error": f"Failed to decode image frame: {str(e)}",
                "hand_detected": False
            }

        if frame is None or frame.size == 0:
            return {
                "success": False,
                "error": "Empty frame received",
                "hand_detected": False
            }

        with self.lock:
            # 1. MediaPipe Detection
            raw_landmarks, norm_landmarks, annotated_frame, hand_detected = extract_landmarks_from_frame(
                frame, self.hands_detector
            )

            # 2. Encode annotated frame for live feedback overlay
            annotated_preview = encode_image_to_base64(annotated_frame)

            if not hand_detected:
                # Clear buffer when hand leaves camera
                self.prediction_buffer.append(None)
                return {
                    "success": True,
                    "hand_detected": False,
                    "status": "No hand detected in camera view",
                    "gesture": None,
                    "raw_gesture": None,
                    "confidence": 0.0,
                    "is_stable": False,
                    "probabilities": {},
                    "landmarks": None,
                    "annotated_frame": annotated_preview,
                    "processing_time_ms": round((time.time() - start_time) * 1000, 1),
                    "model_ready": self.is_model_ready,
                    "mode": mode
                }

            # 3. If model is not ready
            if not self.is_model_ready:
                return {
                    "success": True,
                    "hand_detected": True,
                    "status": "Hand detected. Model is not trained or loaded yet.",
                    "gesture": None,
                    "raw_gesture": None,
                    "confidence": 0.0,
                    "is_stable": False,
                    "probabilities": {},
                    "landmarks": raw_landmarks,
                    "annotated_frame": annotated_preview,
                    "processing_time_ms": round((time.time() - start_time) * 1000, 1),
                    "model_ready": False,
                    "mode": mode
                }

            # 4. Predict using CNN with mode filtering
            raw_gesture, raw_conf, prob_dict = self.predict_from_landmarks(norm_landmarks, mode=mode)

            # 5. Apply Confidence Thresholding & Temporal Smoothing
            smoothed_gesture, is_stable = self.update_smoothing_buffer(raw_gesture, raw_conf, threshold)

            # Determine human-friendly status message
            if raw_conf < threshold:
                status_msg = f"Low confidence ({int(raw_conf * 100)}% < {int(threshold * 100)}%). Hold hand steady."
            elif is_stable:
                status_msg = f"Gesture identified: {smoothed_gesture} ({int(raw_conf * 100)}%)"
            else:
                status_msg = "Stabilizing gesture..."

            return {
                "success": True,
                "hand_detected": True,
                "status": status_msg,
                "gesture": smoothed_gesture,
                "raw_gesture": raw_gesture,
                "confidence": round(raw_conf, 3),
                "is_stable": is_stable,
                "probabilities": prob_dict,
                "landmarks": raw_landmarks,
                "annotated_frame": annotated_preview,
                "processing_time_ms": round((time.time() - start_time) * 1000, 1),
                "model_ready": True,
                "mode": mode
            }


# Global singleton instance
predictor = GesturePredictor()
