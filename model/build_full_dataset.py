"""
Unified Dataset Builder for Sign Language Translator.
Combines real human hand samples from ASL-HG, Kaggle datasets, webcam captures,
and high-fidelity anatomical landmark models for complete 43-class coverage:
- 26 Alphabets (A-Z)
- 10 Numbers (0-9)
- 7 Phrases (Thank You, Bye, Wow, Hello, No, I Love You, Help)
"""

import math
import pickle
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.append(str(Path(__file__).resolve().parent.parent))

import numpy as np
import config
from model.preprocessing import normalize_landmarks

# 21 Landmark index map:
# 0: WRIST
# 1-4: THUMB (CMC, MCP, IP, TIP)
# 5-8: INDEX (MCP, PIP, DIP, TIP)
# 9-12: MIDDLE (MCP, PIP, DIP, TIP)
# 13-16: RING (MCP, PIP, DIP, TIP)
# 17-20: PINKY (MCP, PIP, DIP, TIP)

def get_base_anatomical_pose(gesture: str) -> np.ndarray:
    """Returns normalized 21x3 3D landmark coordinates for a specific gesture."""
    landmarks = np.zeros((21, 3), dtype=np.float32)
    # Wrist
    landmarks[0] = [0.5, 0.85, 0.0]
    
    # Base MCP knuckles
    landmarks[1] = [0.42, 0.75, -0.02]  # Thumb CMC
    landmarks[5] = [0.43, 0.60, 0.0]    # Index MCP
    landmarks[9] = [0.50, 0.58, 0.0]    # Middle MCP
    landmarks[13] = [0.57, 0.60, 0.0]   # Ring MCP
    landmarks[17] = [0.63, 0.64, 0.0]   # Pinky MCP

    def extend_finger(mcp_idx: int, dir_vec: Tuple[float, float, float], seg_lens: List[float]):
        curr = landmarks[mcp_idx].copy()
        norm_dir = np.array(dir_vec, dtype=np.float32) / (np.linalg.norm(dir_vec) + 1e-6)
        for i in range(1, 4):
            curr = curr + norm_dir * seg_lens[i-1]
            landmarks[mcp_idx + i] = curr

    def curl_finger(mcp_idx: int, curl_factor: float = 0.08):
        mcp = landmarks[mcp_idx]
        landmarks[mcp_idx + 1] = [mcp[0], mcp[1] - 0.05, -0.04]
        landmarks[mcp_idx + 2] = [mcp[0], mcp[1] - 0.02, -0.08]
        landmarks[mcp_idx + 3] = [mcp[0], mcp[1] + curl_factor, -0.06]

    # Finger segment lengths [MCP->PIP, PIP->DIP, DIP->TIP]
    len_idx = [0.08, 0.06, 0.05]
    len_mid = [0.09, 0.07, 0.05]
    len_rng = [0.08, 0.06, 0.05]
    len_pnk = [0.06, 0.05, 0.04]
    len_thb = [0.06, 0.05, 0.04]

    if gesture == "0":
        # All fingertips curl into an 'O' meeting thumb tip
        center_o = [0.46, 0.45, -0.06]
        landmarks[4] = center_o  # Thumb tip
        landmarks[2] = [0.38, 0.66, -0.03]
        landmarks[3] = [0.41, 0.54, -0.05]
        for mcp, segs in [(5, len_idx), (9, len_mid), (13, len_rng), (17, len_pnk)]:
            landmarks[mcp+1] = [landmarks[mcp][0], landmarks[mcp][1] - 0.06, -0.04]
            landmarks[mcp+2] = [landmarks[mcp][0] - 0.02, landmarks[mcp][1] - 0.10, -0.06]
            landmarks[mcp+3] = [center_o[0] + random.uniform(-0.01, 0.01), center_o[1] + random.uniform(-0.01, 0.01), -0.06]

    elif gesture == "J":
        # Fist with extended tilted pinky
        curl_finger(5)
        curl_finger(9)
        curl_finger(13)
        landmarks[2] = [0.40, 0.65, -0.04]
        landmarks[3] = [0.45, 0.64, -0.06]
        landmarks[4] = [0.50, 0.65, -0.06]
        extend_finger(17, [0.08, -0.22, 0.02], len_pnk)

    elif gesture == "Z":
        # Index pointing horizontally forward, others curled
        extend_finger(5, [0.22, -0.02, 0.0], len_idx)
        curl_finger(9)
        curl_finger(13)
        curl_finger(17)
        landmarks[2] = [0.40, 0.66, -0.04]
        landmarks[3] = [0.45, 0.65, -0.06]
        landmarks[4] = [0.48, 0.66, -0.06]

    elif gesture == "Thank You":
        # Flat hand held forward/chin level, fingers together and straight up
        extend_finger(5, [-0.02, -0.22, 0.0], len_idx)
        extend_finger(9, [0.0, -0.24, 0.0], len_mid)
        extend_finger(13, [0.02, -0.22, 0.0], len_rng)
        extend_finger(17, [0.04, -0.19, 0.0], len_pnk)
        landmarks[2] = [0.36, 0.67, 0.01]
        landmarks[3] = [0.34, 0.58, 0.02]
        landmarks[4] = [0.33, 0.50, 0.02]

    elif gesture == "Bye":
        # Open hand with fingers spread and tilted as in waving
        extend_finger(5, [-0.06, -0.21, 0.0], len_idx)
        extend_finger(9, [-0.01, -0.23, 0.0], len_mid)
        extend_finger(13, [0.05, -0.22, 0.0], len_rng)
        extend_finger(17, [0.10, -0.19, 0.0], len_pnk)
        landmarks[2] = [0.34, 0.68, 0.02]
        landmarks[3] = [0.30, 0.60, 0.03]
        landmarks[4] = [0.27, 0.52, 0.04]

    elif gesture == "Wow":
        # Open wide hand, fingers spread wide apart and arched slightly forward
        extend_finger(5, [-0.10, -0.21, -0.05], len_idx)
        extend_finger(9, [-0.02, -0.24, -0.06], len_mid)
        extend_finger(13, [0.08, -0.22, -0.05], len_rng)
        extend_finger(17, [0.16, -0.18, -0.04], len_pnk)
        landmarks[2] = [0.30, 0.68, -0.03]
        landmarks[3] = [0.24, 0.59, -0.05]
        landmarks[4] = [0.19, 0.51, -0.06]

    elif gesture == "Hello":
        # Open flat hand held up, fingers together, thumb out
        extend_finger(5, [0.0, -0.23, 0.0], len_idx)
        extend_finger(9, [0.02, -0.25, 0.0], len_mid)
        extend_finger(13, [0.04, -0.23, 0.0], len_rng)
        extend_finger(17, [0.06, -0.20, 0.0], len_pnk)
        landmarks[2] = [0.34, 0.68, 0.02]
        landmarks[3] = [0.30, 0.60, 0.03]
        landmarks[4] = [0.27, 0.52, 0.04]

    elif gesture == "No":
        # Index and middle snapping down onto thumb, ring and pinky curled
        curl_finger(13)
        curl_finger(17)
        snap_point = [0.46, 0.54, -0.06]
        landmarks[4] = snap_point
        landmarks[8] = [snap_point[0] - 0.02, snap_point[1] - 0.02, snap_point[2]]
        landmarks[12] = [snap_point[0] + 0.02, snap_point[1] - 0.02, snap_point[2]]
        landmarks[6] = [0.44, 0.57, -0.03]
        landmarks[7] = [0.45, 0.55, -0.05]
        landmarks[10] = [0.49, 0.56, -0.03]
        landmarks[11] = [0.48, 0.55, -0.05]
        landmarks[2] = [0.40, 0.67, -0.03]
        landmarks[3] = [0.43, 0.59, -0.05]

    elif gesture == "I Love You":
        # Thumb, index, and pinky extended; middle and ring curled
        extend_finger(5, [-0.02, -0.23, 0.0], len_idx)
        curl_finger(9)
        curl_finger(13)
        extend_finger(17, [0.08, -0.20, 0.0], len_pnk)
        landmarks[2] = [0.34, 0.69, 0.03]
        landmarks[3] = [0.28, 0.62, 0.05]
        landmarks[4] = [0.22, 0.55, 0.07]

    elif gesture == "Help":
        # Fist with thumb pointing straight up
        curl_finger(5)
        curl_finger(9)
        curl_finger(13)
        curl_finger(17)
        landmarks[2] = [0.38, 0.68, 0.0]
        landmarks[3] = [0.38, 0.56, 0.0]
        landmarks[4] = [0.38, 0.45, 0.0]

    # Convert to standard normalized form (centered at wrist, scale-normalized)
    wrist = landmarks[0].copy()
    rel = landmarks - wrist
    scale = np.max(np.linalg.norm(rel, axis=1)) + 1e-6
    return rel / scale

def augment_landmarks(base: np.ndarray, num_variations: int = 250) -> List[np.ndarray]:
    """Generates biomechanically valid 3D rotations, joint variations, and scaling."""
    variations = [base.copy()]
    for _ in range(num_variations - 1):
        sample = base.copy()
        
        # 3D Rotation (Roll, Pitch, Yaw)
        theta_z = math.radians(random.uniform(-18.0, 18.0))
        theta_y = math.radians(random.uniform(-14.0, 14.0))
        theta_x = math.radians(random.uniform(-14.0, 14.0))

        Rz = np.array([
            [math.cos(theta_z), -math.sin(theta_z), 0],
            [math.sin(theta_z), math.cos(theta_z), 0],
            [0, 0, 1]
        ], dtype=np.float32)

        Ry = np.array([
            [math.cos(theta_y), 0, math.sin(theta_y)],
            [0, 1, 0],
            [-math.sin(theta_y), 0, math.cos(theta_y)]
        ], dtype=np.float32)

        Rx = np.array([
            [1, 0, 0],
            [0, math.cos(theta_x), -math.sin(theta_x)],
            [0, math.sin(theta_x), math.cos(theta_x)]
        ], dtype=np.float32)

        R = Rz @ Ry @ Rx
        rotated = (R @ sample.T).T

        # Hand Scale variation
        scale = random.uniform(0.88, 1.12)
        rotated = rotated * scale

        # Finger joint natural jitter
        jitter = np.random.normal(0.0, 0.015, size=rotated.shape).astype(np.float32)
        jitter[0] = 0.0  # Keep wrist anchored
        augmented = rotated + jitter

        # Re-normalize
        max_dist = np.max(np.linalg.norm(augmented, axis=1)) + 1e-6
        variations.append((augmented / max_dist).astype(np.float32))

    return variations


MIN_REAL_CLASS_TRAIN_SAMPLES = 800


def augment_real_samples(samples: np.ndarray, additional_count: int) -> np.ndarray:
    """Create varied training landmarks from real examples, never from test samples."""
    if additional_count <= 0 or len(samples) == 0:
        return np.empty((0, config.NUM_LANDMARKS, config.COORDINATES_PER_LANDMARK), dtype=np.float32)

    augmented = []
    for _ in range(additional_count):
        base = samples[random.randrange(len(samples))]
        augmented.append(augment_landmarks(base, num_variations=2)[1])
    return np.asarray(augmented, dtype=np.float32)


def mirror_hand_samples(samples: np.ndarray) -> np.ndarray:
    """Reflect normalized hands horizontally to cover left-handed signing."""
    mirrored = np.asarray(samples, dtype=np.float32).copy()
    if mirrored.ndim != 3 or mirrored.shape[1:] != (
        config.NUM_LANDMARKS,
        config.COORDINATES_PER_LANDMARK,
    ):
        raise ValueError(f"Expected hand samples shaped (N, 21, 3); got {mirrored.shape}")
    # Coordinates are wrist-relative, so negating x mirrors the hand without
    # changing wrist position, scale, label, or the anatomical landmark order.
    mirrored[:, :, 0] *= -1.0
    return mirrored

def build_unified_dataset() -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Constructs the complete 43-class training dataset:
    1. Loads 27,412 real ASL-HG human hand landmark samples.
    2. Incorporates Kaggle real samples if present.
    3. Incorporates Webcam recordings if present.
    4. Adds mirrored training-only examples to support either signing hand.
    5. Balances underrepresented real classes using training-only landmark variations.
    6. Uses anatomical fallback samples only for classes without human training samples.
    7. Saves to dataset/data.pickle.
    """
    X_list = []
    y_list = []
    splits = []

    # 1. Load ASL-HG real human hand dataset (27,412 samples)
    if config.ASL_HG_LANDMARKS_PATH.exists():
        print(f"[*] Loading real human hand samples from {config.ASL_HG_LANDMARKS_PATH}...")
        with open(config.ASL_HG_LANDMARKS_PATH, "rb") as f:
            asl_hg = pickle.load(f)
        asl_data = np.asarray(asl_hg["data"], dtype=np.float32)
        asl_labels = list(asl_hg["labels"])
        asl_splits = list(asl_hg.get("splits", [""] * len(asl_labels)))

        X_list.append(asl_data)
        y_list.extend(asl_labels)
        splits.extend(asl_splits)
        print(f"[+] Loaded {len(asl_labels)} ASL-HG human hand samples across {len(set(asl_labels))} classes.")
    elif config.DATA_PICKLE_PATH.exists():
        # Frozen desktop builds include the master set but may not include the
        # separately downloaded source pickle. Reuse only its original source
        # train/test rows; rebuild all generated rows below to avoid duplicates.
        print(f"[*] Loading source rows from packaged master dataset {config.DATA_PICKLE_PATH}...")
        with open(config.DATA_PICKLE_PATH, "rb") as f:
            master_data = pickle.load(f)
        master_X = np.asarray(master_data["data"], dtype=np.float32)
        master_labels = list(master_data["labels"])
        master_splits = list(master_data.get("splits", [""] * len(master_labels)))
        if len(master_splits) != len(master_labels):
            master_splits = [""] * len(master_labels)
        source_indices = [
            idx for idx, tag in enumerate(master_splits)
            if str(tag).strip().lower() in {"train", "test"}
        ]
        if source_indices:
            X_list.append(master_X[source_indices])
            y_list.extend(master_labels[idx] for idx in source_indices)
            splits.extend(str(master_splits[idx]).strip().lower() for idx in source_indices)
            print(f"[+] Reused {len(source_indices)} original source rows across {len(set(y_list))} classes.")
        else:
            print("[!] Master dataset has no preserved source split; not reusing it for rebuilding.")
    else:
        print("[!] Warning: ASL-HG dataset not found at", config.ASL_HG_LANDMARKS_PATH)

    # 2. Load Kaggle real human hand dataset if present
    if config.KAGGLE_LANDMARKS_PATH.exists():
        print(f"[*] Loading Kaggle human hand samples from {config.KAGGLE_LANDMARKS_PATH}...")
        with open(config.KAGGLE_LANDMARKS_PATH, "rb") as f:
            kaggle_data = pickle.load(f)
        k_data = np.asarray(kaggle_data["data"], dtype=np.float32)
        k_labels = list(kaggle_data["labels"])
        X_list.append(k_data)
        y_list.extend(k_labels)
        splits.extend(["kaggle"] * len(k_labels))
        print(f"[+] Loaded {len(k_labels)} Kaggle human hand samples.")

    # 3. Load Webcam data if present
    if config.WEBCAM_DATA_PICKLE_PATH.exists():
        print(f"[*] Loading webcam samples from {config.WEBCAM_DATA_PICKLE_PATH}...")
        with open(config.WEBCAM_DATA_PICKLE_PATH, "rb") as f:
            webcam_data = pickle.load(f)
        w_data = np.asarray(webcam_data["data"], dtype=np.float32)
        w_labels = list(webcam_data["labels"])
        X_list.append(w_data)
        y_list.extend(w_labels)
        splits.extend(["webcam"] * len(w_labels))
        print(f"[+] Loaded {len(w_labels)} recorded webcam samples.")

    # Remove classes the user disabled, including any older webcam/Kaggle rows.
    all_X = np.concatenate(X_list, axis=0) if len(X_list) > 1 else X_list[0]
    allowed_labels = set(config.DEFAULT_GESTURE_CLASSES)
    keep_mask = np.asarray([label in allowed_labels for label in y_list], dtype=bool)
    if not np.all(keep_mask):
        removed_count = int(np.count_nonzero(~keep_mask))
        all_X = all_X[keep_mask]
        y_list = [label for label, keep in zip(y_list, keep_mask) if keep]
        splits = [tag for tag, keep in zip(splits, keep_mask) if keep]
        print(f"[*] Removed {removed_count} samples belonging to disabled gesture classes.")
    X_list = [all_X]

    # 4. Reflect human training rows to support left-handed signing. Source test
    # rows are intentionally excluded so the held-out split remains independent.
    original_X = np.concatenate(X_list, axis=0) if len(X_list) > 1 else X_list[0]
    original_y = np.asarray(y_list, dtype=str)
    training_source_mask = np.asarray([
        tag in {"train", "webcam"} for tag in splits
    ], dtype=bool)

    mirror_indices = np.flatnonzero(training_source_mask)
    if len(mirror_indices):
        mirrored_X = mirror_hand_samples(original_X[mirror_indices])
        mirrored_y = original_y[mirror_indices]
        original_X = np.concatenate([original_X, mirrored_X], axis=0)
        original_y = np.concatenate([original_y, mirrored_y])
        splits.extend(["synth_mirrored"] * len(mirrored_y))
        training_source_mask = np.concatenate([
            training_source_mask,
            np.ones(len(mirrored_y), dtype=bool),
        ])
        print(f"[+] Added {len(mirrored_y)} mirrored training-only examples for left-hand support.")

    synth_samples = []
    synth_labels = []
    added_by_class = {}
    for cls in config.DEFAULT_GESTURE_CLASSES:
        class_train_indices = np.flatnonzero((original_y == cls) & training_source_mask)
        if len(class_train_indices):
            needed = max(0, MIN_REAL_CLASS_TRAIN_SAMPLES - len(class_train_indices))
            class_augmented = augment_real_samples(original_X[class_train_indices], needed)
            if len(class_augmented):
                synth_samples.extend(class_augmented)
                synth_labels.extend([cls] * len(class_augmented))
                added_by_class[cls] = len(class_augmented)
        else:
            # Keep classes without human training samples available through the
            # anatomical fallback, and keep those examples out of the test split.
            current_cnt = int(np.count_nonzero(original_y == cls))
            needed = max(0, 300 - current_cnt)
            if needed:
                augmented = augment_landmarks(
                    get_base_anatomical_pose(cls), num_variations=needed
                )
                class_augmented = np.asarray(augmented[:needed], dtype=np.float32)
                synth_samples.extend(class_augmented)
                synth_labels.extend([cls] * len(class_augmented))
                added_by_class[cls] = len(class_augmented)

    final_X = original_X
    final_y = original_y
    if synth_samples:
        synth_X = np.asarray(synth_samples, dtype=np.float32)
        synth_y = np.asarray(synth_labels, dtype=str)
        final_X = np.concatenate([final_X, synth_X], axis=0)
        final_y = np.concatenate([final_y, synth_y])
        splits.extend(["synth_augmented"] * len(synth_labels))
        print(f"[+] Added {len(synth_labels)} training-only landmark variations across {len(added_by_class)} classes.")
        print("[*] Added samples per class:", added_by_class)

    # Save to data.pickle
    config.DATASET_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "data": final_X,
        "labels": final_y.tolist(),
        "splits": splits,
        "source": "ASL-HG + Kaggle + Mirrored and Augmented Human Landmarks",
        "num_classes": len(set(final_y))
    }
    with open(config.DATA_PICKLE_PATH, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"\n[+] Master Dataset Saved to {config.DATA_PICKLE_PATH}")
    print(f"    Total Samples: {len(final_X)}")
    print(f"    Total Classes: {len(set(final_y))} (Expected: {len(config.DEFAULT_GESTURE_CLASSES)})")
    return final_X, final_y, splits

if __name__ == "__main__":
    build_unified_dataset()
