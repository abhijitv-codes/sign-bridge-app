"""Flask application for the static ASL-HG handshape classifier."""

import datetime
import json
import logging
import os
import threading
from pathlib import Path

from flask import Flask, render_template, request, jsonify

import config
from model.predict import predictor
from model.preprocessing import normalize_landmarks

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s in %(module)s: %(message)s"
)
logger = logging.getLogger(__name__)

# Initialize Flask application
app = Flask(__name__)
app.config["SECRET_KEY"] = config.SECRET_KEY
FEEDBACK_FILE = config.USER_DATA_DIR / "feedback.json"


def get_full_gesture_catalog():
    """Returns the static ASL gesture reference entries."""
    catalog = []

    # 1. ASL Alphabets (A - Z)
    alphabet_guides = {
        "A": ("Fist with thumb resting upright along the index finger side", "Hold thumb vertically along the side of the fist"),
        "B": ("Four fingers held straight up and together, thumb folded flat across palm", "Keep fingers straight and firmly closed together"),
        "C": ("All five fingers and thumb curved to form a clear 'C' arc", "Form an open semicircular shape facing the camera"),
        "D": ("Index finger pointing straight up, thumb touching middle, ring, pinky tips forming an 'O'", "Keep index strictly vertical"),
        "E": ("All four fingertips curled down touching the thumb tip", "Bend all finger knuckles in tightly"),
        "F": ("Index and thumb tips touching forming a circle, other three fingers extended straight up", "Spread the three upright fingers cleanly"),
        "G": ("Index finger pointing horizontally forward with thumb parallel to it", "Hold hand sideways with index and thumb pointing forward"),
        "H": ("Index and middle fingers extended horizontally forward together, thumb alongside", "Keep index and middle fingers touching horizontally"),
        "I": ("Pinky finger pointing straight up, other fingers curled into fist with thumb across", "Extend pinky vertically while keeping fist tight"),
        "J": ("Pinky finger extended while tracing a J-shaped movement", "Trace the full J with your pinky; a still photo shows only part of the letter"),
        "K": ("Index finger pointing straight up, middle angled slightly forward, thumb resting on middle knuckle", "Form a 'V' and rest thumb between fingers"),
        "L": ("Index finger pointing straight up and thumb extended perpendicular at 90 degrees forming an 'L'", "Ensure clear right angle between index and thumb"),
        "M": ("Fist with thumb tucked beneath index, middle, and ring fingers (three knuckles over thumb)", "Rest thumb under three fingers"),
        "N": ("Fist with thumb tucked beneath index and middle fingers (two knuckles over thumb)", "Rest thumb under two fingers"),
        "O": ("All fingertips and thumb tip touching to form a circular 'O' shape", "Curve all fingers so tips meet thumb cleanly"),
        "P": ("'K' handshape pointed downwards", "Angle the 'K' sign downwards toward the table"),
        "Q": ("'G' handshape pointed downwards", "Point index and thumb downwards"),
        "R": ("Index and middle fingers crossed over each other, other fingers curled into fist", "Cross middle finger over index finger"),
        "S": ("Tight solid fist with thumb wrapped across the front of the fingers", "Wrap thumb firmly over knuckles"),
        "T": ("Fist with thumb tucked between index and middle fingers (one knuckle over thumb)", "Tuck thumb head between index and middle"),
        "U": ("Index and middle fingers held straight up and together, thumb over ring and pinky", "Keep index and middle fingers touching vertically"),
        "V": ("Index and middle fingers held straight up in a separated 'V' shape (Peace sign)", "Separate index and middle fingers cleanly"),
        "W": ("Index, middle, and ring fingers extended upright and spread, thumb folded over pinky", "Spread all three middle fingers in a 'W'"),
        "X": ("Index finger bent into a hook shape, other fingers curled into fist", "Bend index middle knuckle into a hook"),
        "Y": ("Thumb and pinky extended fully outward, middle three fingers folded into palm", "Extend both thumb and pinky wide"),
        "Z": ("Index finger extended while tracing a Z-shaped movement", "Draw the full Z path; a still photo shows only part of the letter")
    }

    for letter, (pos, tip) in alphabet_guides.items():
        catalog.append({
            "name": letter,
            "category": "Alphabet",
            "description": f"American Sign Language letter '{letter}'",
            "hand_position": pos,
            "tips": tip
        })

    # 2. ASL Numbers (0 - 9)
    number_guides = {
        "0": ("All fingertips touching thumb tip forming a closed circle ('O' shape)", "Keep finger tips and thumb tip meeting cleanly"),
        "1": ("Index finger pointing straight up, other fingers curled into fist", "Hold index finger vertically"),
        "2": ("Index and middle fingers extended upright in a 'V' shape", "Separate index and middle fingers"),
        "3": ("Thumb, index, and middle fingers extended, ring and pinky curled into palm", "Remember in ASL counting, 3 includes thumb, index, middle"),
        "4": ("Four fingers (index, middle, ring, pinky) extended upright, thumb folded across palm", "Keep four fingers upright and thumb tucked"),
        "5": ("Open flat palm, all five fingers spread and extended upright", "Spread all five fingers wide"),
        "6": ("Pinky tip touching thumb tip, other three fingers (index, middle, ring) extended upright", "Pinky touches thumb tip in ASL 6"),
        "7": ("Ring fingertip touching thumb tip, other three fingers extended upright", "Ring finger touches thumb tip"),
        "8": ("Middle fingertip touching thumb tip, other three fingers extended upright", "Middle finger touches thumb tip"),
        "9": ("Index fingertip touching thumb tip ('F' handshape), other three fingers extended upright", "Index touches thumb tip")
    }

    for num, (pos, tip) in number_guides.items():
        catalog.append({
            "name": num,
            "category": "Number",
            "description": f"ASL Counting Number '{num}'",
            "hand_position": pos,
            "tips": tip
        })

    # 3. Core Phrases & Words
    phrase_guides = {
        "Hello": ("Open flat palm facing camera with fingers upright and slightly spread", "Hold hand at face level with palm forward"),
        "Thank You": ("Flat open palm with fingers together moving outward from chin", "Keep fingers flat and together"),
        "Bye": ("Open hand facing camera with fingers upright and spread, waving gently side to side", "Hold palm forward with fingers tilted comfortably"),
        "Wow": ("Open hand with all 5 fingers spread wide and curved forward in expressive astonishment", "Spread all five fingers wide and arch slightly forward"),
        "No": ("Index and middle fingers extended forward and tapping/pinching against thumb tip", "Bring index and middle down to meet thumb"),
        "I Love You": ("Thumb, index, and pinky extended fully outward; middle and ring curled into palm", "ASL ILY combines I, L, and Y handshapes"),
        "Help": ("Closed fist with thumb upright held steady", "Keep thumb pointing vertically upwards")
    }

    for phrase, (pos, tip) in phrase_guides.items():
        catalog.append({
            "name": phrase,
            "category": "Phrase",
            "description": f"Common communication sign: '{phrase}'",
            "hand_position": pos,
            "tips": tip
        })

    for gesture in catalog:
        if gesture["category"] not in {"Alphabet", "Number"}:
            continue
        # This app's single-hand model represents 0 with the same one-handed
        # O shape, so show O rather than ASL-HG's two-handed zero exemplar.
        image_stem = "O" if gesture["name"] == "0" else gesture["name"]
        image_name = f"{image_stem}.gif"
        image_path = config.BASE_DIR / "static" / "images" / "gestures" / image_name
        if image_path.is_file():
            gesture["reference_image"] = f"images/gestures/{image_name}"
        if gesture["name"] in {"J", "Z"}:
            gesture["requires_motion"] = True

    return catalog


def get_gesture_categories(classes):
    """Return UI categories restricted to classes supported by the active model."""
    supported = set(classes)
    return {
        "alphabets": [label for label in config.ASL_ALPHABETS if label in supported],
        "numbers": [label for label in config.ASL_NUMBERS if label in supported],
        "phrases": [label for label in config.ASL_PHRASES if label in supported]
    }


# ==========================================
# PAGE ROUTES
# ==========================================

@app.route("/")
def index():
    """Home page route."""
    categories = get_gesture_categories(predictor.get_supported_classes())
    return render_template(
        "index.html",
        page_title="Home",
        supported_gestures=predictor.get_supported_classes(),
        model_ready=predictor.is_model_ready,
        alphabets_count=len(categories["alphabets"]),
        numbers_count=len(categories["numbers"]),
        phrases_count=len(categories["phrases"])
    )


@app.route("/translator")
def translator_view():
    """Live Hand Gesture to Speech Translator dashboard."""
    categories = get_gesture_categories(predictor.get_supported_classes())
    metrics = {}
    if config.METRICS_PATH.exists():
        try:
            with open(config.METRICS_PATH, "r", encoding="utf-8") as f:
                metrics = json.load(f)
        except Exception:
            metrics = {}

    return render_template(
        "translator.html",
        page_title="Live Translator",
        supported_gestures=predictor.get_supported_classes(),
        categories=categories,
        model_ready=predictor.is_model_ready,
        confidence_threshold=int(config.CONFIDENCE_THRESHOLD * 100),
        metrics=metrics
    )


@app.route("/learn")
def learn_view():
    """Interactive Sign Language Tutor, Practice & Self-Training Studio."""
    supported = predictor.get_supported_classes()
    categories = get_gesture_categories(supported)
    catalog = get_full_gesture_catalog()
    catalog_map = {item["name"]: item for item in catalog}

    webcam_counts = {}
    if config.WEBCAM_DATA_PICKLE_PATH.exists():
        try:
            import pickle
            with open(config.WEBCAM_DATA_PICKLE_PATH, "rb") as f:
                wdata = pickle.load(f)
                for lbl in wdata.get("labels", []):
                    webcam_counts[lbl] = webcam_counts.get(lbl, 0) + 1
        except Exception:
            pass

    return render_template(
        "learn.html",
        page_title="Learn & Practice Signs",
        supported_gestures=supported,
        categories=categories,
        catalog_map=catalog_map,
        webcam_counts=webcam_counts,
        model_ready=predictor.is_model_ready
    )


@app.route("/gestures")
def gestures_reference():
    """Gesture Reference & Guidelines page."""
    supported = predictor.get_supported_classes()
    supported_set = set(supported)
    catalog = [item for item in get_full_gesture_catalog() if item["name"] in supported_set]
    categories = get_gesture_categories(supported)
    return render_template(
        "gestures.html",
        page_title="Gesture Reference",
        gestures=catalog,
        categories=categories,
        supported_gestures=supported
    )


@app.route("/about")
def about_project():
    """About Project documentation page."""
    return render_template(
        "about.html",
        page_title="About Project",
        total_classes=len(config.DEFAULT_GESTURE_CLASSES)
    )


@app.route("/contact")
def contact_page():
    """Contact & Feedback page."""
    return render_template(
        "contact.html",
        page_title="Contact & Feedback"
    )


# ==========================================
# REST API ENDPOINTS
# ==========================================

@app.route("/api/predict", methods=["POST"])
def api_predict():
    """Receives camera frame (base64 Data URI) and runs CNN classification."""
    data = request.get_json(silent=True) or {}
    frame_data = data.get("frame")
    threshold = float(data.get("threshold", config.CONFIDENCE_THRESHOLD))
    mode = str(data.get("mode", "all")).strip().lower()

    if not frame_data:
        return jsonify({
            "success": False,
            "error": "No image frame received in request"
        }), 400

    result = predictor.process_frame(frame_data, threshold=threshold, mode=mode)
    
    # Add category tag
    if result.get("gesture"):
        result["category"] = config.get_gesture_category(result["gesture"])
    elif result.get("raw_gesture"):
        result["category"] = config.get_gesture_category(result["raw_gesture"])
    else:
        result["category"] = None

    return jsonify(result)


@app.route("/api/dataset_info", methods=["GET"])
def api_dataset_info():
    """Returns metadata about the loaded model, classes, and categories."""
    metrics = {}
    if config.METRICS_PATH.exists():
        try:
            with open(config.METRICS_PATH, "r", encoding="utf-8") as f:
                metrics = json.load(f)
        except Exception:
            pass

    return jsonify({
        "model_ready": predictor.is_model_ready,
        "classes": predictor.get_supported_classes(),
        "class_count": len(predictor.get_supported_classes()),
        "categories": get_gesture_categories(predictor.get_supported_classes()),
        "metrics": metrics,
        "confidence_threshold": config.CONFIDENCE_THRESHOLD,
        "prediction_buffer_size": config.PREDICTION_BUFFER_SIZE
    })


@app.route("/api/feedback", methods=["POST"])
def api_feedback():
    """Stores user feedback with validation."""
    data = request.get_json(silent=True) or {}
    name = data.get("name", "").strip()
    email = data.get("email", "").strip()
    rating = data.get("rating")
    comments = data.get("comments", "").strip()

    if not name or not email or not comments:
        return jsonify({
            "success": False,
            "error": "Please fill in all required fields (Name, Email, Comments)."
        }), 400

    feedback_entry = {
        "id": int(datetime.datetime.now().timestamp()),
        "timestamp": datetime.datetime.now().isoformat(),
        "name": name,
        "email": email,
        "rating": rating,
        "comments": comments
    }

    existing_feedback = []
    if FEEDBACK_FILE.exists():
        try:
            with open(FEEDBACK_FILE, "r", encoding="utf-8") as f:
                existing_feedback = json.load(f)
        except Exception:
            existing_feedback = []

    existing_feedback.append(feedback_entry)
    with open(FEEDBACK_FILE, "w", encoding="utf-8") as f:
        json.dump(existing_feedback, f, indent=2)

    return jsonify({
        "success": True,
        "message": "Thank you for your valuable feedback!"
    })


@app.route("/api/record_samples", methods=["POST"])
def api_record_samples():
    """Extracts MediaPipe landmarks from webcam frames and appends to webcam training dataset."""
    import pickle
    import numpy as np
    from model.preprocessing import decode_base64_image, extract_landmarks_from_frame

    data = request.get_json(silent=True) or {}
    label = data.get("label", "").strip()
    frames = data.get("frames", [])

    if not label:
        return jsonify({"success": False, "error": "Gesture label is required"}), 400
    if not frames:
        return jsonify({"success": False, "error": "No frames provided"}), 400

    detector = predictor.hands_detector
    valid_samples = []

    for frame_b64 in frames:
        img = decode_base64_image(frame_b64)
        if img is None:
            continue
        _, normalized, _, detected = extract_landmarks_from_frame(img, detector)
        if detected and normalized is not None:
            valid_samples.append(normalized.astype(np.float32))

    if not valid_samples:
        return jsonify({
            "success": False,
            "error": "No hand was clearly detected in the recorded frames. Please position your hand in view and try again."
        }), 400

    existing_data, existing_labels = [], []
    if config.WEBCAM_DATA_PICKLE_PATH.exists():
        try:
            with open(config.WEBCAM_DATA_PICKLE_PATH, "rb") as f:
                content = pickle.load(f)
                existing_data = list(content.get("data", []))
                existing_labels = list(content.get("labels", []))
        except Exception:
            pass

    for s in valid_samples:
        existing_data.append(s.tolist() if isinstance(s, np.ndarray) else s)
        existing_labels.append(label)

    config.DATASET_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.WEBCAM_DATA_PICKLE_PATH, "wb") as f:
        pickle.dump({"data": existing_data, "labels": existing_labels, "source": "webcam"}, f)

    return jsonify({
        "success": True,
        "recorded_count": len(valid_samples),
        "total_for_class": existing_labels.count(label),
        "total_webcam_samples": len(existing_data),
        "message": f"Successfully captured {len(valid_samples)} samples for '{label}'!"
    })


@app.route("/api/webcam_stats", methods=["GET"])
def api_webcam_stats():
    """Returns sample counts of recorded webcam gestures."""
    import pickle
    counts = {}
    total = 0
    if config.WEBCAM_DATA_PICKLE_PATH.exists():
        try:
            with open(config.WEBCAM_DATA_PICKLE_PATH, "rb") as f:
                content = pickle.load(f)
                for lbl in content.get("labels", []):
                    counts[lbl] = counts.get(lbl, 0) + 1
                    total += 1
        except Exception:
            pass
    return jsonify({
        "success": True,
        "counts": counts,
        "total_samples": total
    })


@app.route("/api/retrain", methods=["POST"])
def api_retrain():
    """Triggers background retraining of model and reloads predictor."""
    if not config.DATA_PICKLE_PATH.exists() and not config.ASL_HG_LANDMARKS_PATH.exists():
        return jsonify({
            "success": False,
            "message": "Dataset not found. Build unified dataset first."
        }), 400

    def _train_worker():
        try:
            from model.build_full_dataset import build_unified_dataset
            from model.train import train_gesture_model
            logger.info("Rebuilding unified dataset with recorded webcam samples...")
            build_unified_dataset()
            logger.info("Background model training triggered...")
            train_gesture_model(epochs=25)
            predictor.reload_model()
            logger.info("Extended ASL Model retrained and reloaded successfully.")
        except Exception as e:
            logger.error(f"Error during background training: {e}")

    thread = threading.Thread(target=_train_worker, daemon=True)
    thread.start()

    return jsonify({
        "success": True,
        "message": "Model training started in background. The system will update automatically when complete."
    })


if __name__ == "__main__":
    logger.info(f"Starting Sign Language Translator Server on http://{config.FLASK_HOST}:{config.FLASK_PORT}")
    app.run(
        host=config.FLASK_HOST,
        port=config.FLASK_PORT,
        debug=config.FLASK_DEBUG
    )
