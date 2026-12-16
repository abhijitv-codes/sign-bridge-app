"""
Kaggle and Human Photo Dataset Importer for ASL Hand Landmarks.
Processes real human hand photographs (from Kaggle, Mendeley, or custom image folders),
runs MediaPipe hand landmark detection on each frame, normalizes 3D coordinates,
and packages them into pickle format for CNN training.
"""

import argparse
import os
import pickle
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.append(str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
import config
from model.preprocessing import ensure_hand_landmarker_model, extract_landmarks_from_frame, normalize_landmarks

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def canonicalize_label(folder_or_filename: str) -> Optional[str]:
    """
    Normalizes a folder or file name into a canonical ASL class name.
    Supports single letters (A-Z), numbers (0-9), and phrases (thanku, bye, stop, please, wow, etc.).
    """
    name = folder_or_filename.strip().lower()
    # Strip prefix like "class_", "letter_", "sign_", "sample_"
    cleaned = re.sub(r"^(class|letter|sign|sample|digit)[\s_-]*", "", name)
    
    # Check aliases first
    if cleaned in config.GESTURE_ALIASES:
        return config.GESTURE_ALIASES[cleaned]
    
    # Check if single letter A-Z
    if len(cleaned) == 1 and cleaned.upper() in config.ASL_ALPHABETS:
        return cleaned.upper()
    
    # Check if single digit 0-9
    if cleaned in config.ASL_NUMBERS:
        return cleaned
    
    # Check phrases with case-insensitive match
    for phrase in config.ASL_PHRASES:
        # compare without spaces/underscores
        norm_p = phrase.lower().replace(" ", "").replace("_", "")
        norm_c = cleaned.replace(" ", "").replace("_", "")
        if norm_c == norm_p:
            return phrase
            
    # Check uppercase directly
    upper = folder_or_filename.strip().upper()
    if upper in config.DEFAULT_GESTURE_CLASSES:
        return upper
        
    return None

def create_detector():
    """Initializes the MediaPipe hand landmarker."""
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    
    model_path = ensure_hand_landmarker_model()
    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.50
    )
    return vision.HandLandmarker.create_from_options(options)

def import_kaggle_dataset(
    input_dir: Path,
    output_path: Path = config.KAGGLE_LANDMARKS_PATH,
    max_per_class: int = 500
) -> Dict[str, Any]:
    """
    Scans a Kaggle dataset directory of human hand images, extracts 21 3D landmarks,
    and saves to pickle.
    """
    input_path = Path(input_dir)
    if not input_path.exists():
        raise FileNotFoundError(
            f"Kaggle image directory not found: {input_path}\n"
            "Please create the directory and place your Kaggle dataset images there.\n"
            "Supported structure: dataset/kaggle/<class_name>/image_001.jpg"
        )
    
    print(f"[*] Scanning {input_path} for human hand sign images...")
    image_paths = sorted([
        p for p in input_path.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ])
    
    if not image_paths:
        raise FileNotFoundError(f"No image files found under {input_path}")
        
    print(f"[*] Found {len(image_paths)} total image files. Initializing MediaPipe detector...")
    detector = create_detector()
    
    samples = []
    labels = []
    source_paths = []
    counts: Dict[str, int] = {cls: 0 for cls in config.DEFAULT_GESTURE_CLASSES}
    skipped = {"unlabeled": 0, "max_reached": 0, "no_hand": 0, "corrupt": 0}
    
    try:
        for idx, img_path in enumerate(image_paths, start=1):
            # Determine class from parent folder name
            folder_label = canonicalize_label(img_path.parent.name)
            if not folder_label:
                # Try image file name itself
                folder_label = canonicalize_label(img_path.stem.split("_")[0])
                
            if not folder_label:
                skipped["unlabeled"] += 1
                continue
                
            if counts.get(folder_label, 0) >= max_per_class:
                skipped["max_reached"] += 1
                continue
                
            image = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if image is None:
                skipped["corrupt"] += 1
                continue
                
            _, normalized, _, detected = extract_landmarks_from_frame(image, detector)
            if not detected or normalized is None:
                skipped["no_hand"] += 1
                continue
                
            samples.append(normalized.astype(np.float32))
            labels.append(folder_label)
            source_paths.append(str(img_path.relative_to(input_path)))
            counts[folder_label] += 1
            
            if len(samples) % 100 == 0:
                print(f"[*] Processed {len(samples)} valid human hand samples across classes...", flush=True)
    finally:
        if hasattr(detector, "close"):
            detector.close()
            
    print(f"\n[+] Processing Complete!")
    print(f"    Total Valid Samples: {len(samples)}")
    print(f"    Classes Captured: {sum(1 for c in counts.values() if c > 0)} / {len(counts)}")
    print(f"    Skipped Breakdown: {skipped}")
    
    if not samples:
        raise ValueError("No valid hand landmarks could be extracted from the images.")
        
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "data": np.asarray(samples, dtype=np.float32),
        "labels": labels,
        "source_paths": source_paths,
        "source": "Kaggle Human Hand Signs"
    }
    with open(output_path, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        
    print(f"[+] Kaggle landmark dataset successfully saved to {output_path}")
    return payload

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract MediaPipe landmarks from Kaggle ASL image datasets.")
    parser.add_argument("--input", type=Path, default=config.KAGGLE_DATASET_DIR,
                        help="Path to folder containing Kaggle ASL images (default: dataset/kaggle)")
    parser.add_argument("--output", type=Path, default=config.KAGGLE_LANDMARKS_PATH,
                        help="Output pickle file path (default: dataset/kaggle_landmarks.pickle)")
    parser.add_argument("--max-per-class", type=int, default=500,
                        help="Maximum landmark samples per class (default: 500)")
    args = parser.parse_args()
    
    import_kaggle_dataset(args.input, args.output, args.max_per_class)
