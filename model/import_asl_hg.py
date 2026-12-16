"""Extract MediaPipe hand landmarks from the downloaded ASL-HG image folders."""

import argparse
import pickle
import re
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
import config
from model.preprocessing import ensure_hand_landmarker_model, extract_landmarks_from_frame

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLIT_NAMES = {
    "train": "train", "training": "train",
    "test": "test", "testing": "test",
    "val": "validation", "valid": "validation", "validation": "validation"
}
EXCLUDED_CLASSES = {"J", "Z", "0"}
IMPORT_MIN_DETECTION_CONFIDENCE = 0.50


def normalize_class_folder(folder_name: str):
    """Convert common class-folder names (A, class_A, letter-A) to a label."""
    value = folder_name.strip().upper()
    value = re.sub(r"^(CLASS|LETTER|SIGN)[\s_-]*", "", value)
    return value if value in set(config.ASL_ALPHABETS + config.ASL_NUMBERS + ["0", "J", "Z"]) else None


def label_for_image(image_path: Path, input_root: Path):
    try:
        parents = image_path.relative_to(input_root).parents
    except ValueError:
        parents = image_path.parents
    for parent in parents:
        label = normalize_class_folder(parent.name)
        if label:
            return label
    return None


def split_for_image(image_path: Path, input_root: Path):
    try:
        parts = image_path.relative_to(input_root).parts[:-1]
    except ValueError:
        parts = image_path.parts[:-1]
    for part in parts:
        split = SPLIT_NAMES.get(part.strip().lower())
        if split:
            return split
    return ""


def create_detector():
    """Prefer the MediaPipe Tasks image API and fall back to Solutions."""
    try:
        import mediapipe as mp
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision

        model_path = ensure_hand_landmarker_model()
        options = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=1,
            min_hand_detection_confidence=IMPORT_MIN_DETECTION_CONFIDENCE
        )
        return vision.HandLandmarker.create_from_options(options)
    except Exception as task_error:
        try:
            import mediapipe as mp
            if not hasattr(mp, "solutions") or not hasattr(mp.solutions, "hands"):
                raise RuntimeError("MediaPipe Solutions API is unavailable")
            return mp.solutions.hands.Hands(
                static_image_mode=True,
                max_num_hands=1,
                min_detection_confidence=IMPORT_MIN_DETECTION_CONFIDENCE
            )
        except Exception as legacy_error:
            raise RuntimeError(
                f"Could not initialize MediaPipe. Tasks API: {task_error}; Solutions API: {legacy_error}"
            ) from legacy_error


def import_images(input_root: Path, output_path: Path):
    if not input_root.exists():
        raise FileNotFoundError(
            f"ASL-HG image folder not found: {input_root}\n"
            "Download ASL_Raw_Images.zip from Mendeley and extract the class folders there."
        )

    image_paths = sorted(
        path for path in input_root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not image_paths:
        raise FileNotFoundError(f"No image files found under {input_root}")

    detector = create_detector()
    samples, labels, source_paths, splits = [], [], [], []
    counts = {name: 0 for name in config.DEFAULT_GESTURE_CLASSES}
    skipped = {"unlabeled": 0, "unsupported_class": 0, "unreadable": 0, "no_hand": 0}

    try:
        for index, image_path in enumerate(image_paths, start=1):
            label = label_for_image(image_path, input_root)
            if label is None:
                skipped["unlabeled"] += 1
                continue
            if label in EXCLUDED_CLASSES:
                skipped["unsupported_class"] += 1
                continue

            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                skipped["unreadable"] += 1
                continue
            _, normalized, _, detected = extract_landmarks_from_frame(image, detector)
            if not detected or normalized is None:
                skipped["no_hand"] += 1
                continue

            samples.append(normalized.astype(np.float32))
            labels.append(label)
            source_paths.append(str(image_path.relative_to(input_root)))
            splits.append(split_for_image(image_path, input_root))
            counts[label] += 1

            if index % 250 == 0:
                print(f"[*] Scanned {index}/{len(image_paths)} images; imported {len(samples)}.", flush=True)
    finally:
        if hasattr(detector, "close"):
            detector.close()

    required_classes = set(config.DEFAULT_GESTURE_CLASSES) - EXCLUDED_CLASSES
    missing = [name for name, count in counts.items() if count == 0 and name in required_classes]
    if missing:
        raise ValueError(
            "No hand landmarks were imported for these required classes: " + ", ".join(missing)
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "data": np.asarray(samples, dtype=np.float32),
        "labels": labels,
        "source_paths": source_paths,
        "splits": splits,
        "source": "ASL-HG"
    }
    with open(output_path, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"[+] Imported {len(samples)} real ASL-HG images into {output_path}")
    print("[*] Per-class samples:")
    for label in sorted(counts):
        print(f"    {label}: {counts[label]}")
    print("[*] Skipped:", skipped)
    print("[*] J and Z are excluded because they require movement; source 0 is excluded because it uses two hands.")
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert ASL-HG images into hand landmarks.")
    parser.add_argument("--input", type=Path, default=config.ASL_HG_DIR,
                        help="Extracted ASL-HG image folder (default: dataset/asl_hg)")
    parser.add_argument("--output", type=Path, default=config.ASL_HG_LANDMARKS_PATH,
                        help="Output landmark file (default: dataset/asl_hg_landmarks.pickle)")
    args = parser.parse_args()
    import_images(args.input, args.output)
