"""
Train the 1D CNN ASL Gesture & Sign Language Classifier.
Trained on real human hand landmarks (ASL-HG, Kaggle) and verified anatomical hand models,
covering 43 classes:
- 26 Alphabets (A-Z)
- 10 Numbers (0-9)
- 7 Phrases (Thank You, Bye, Wow, Hello, No, I Love You, Help)
"""

import datetime
import json
import pickle
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import numpy as np
import config

def _read_sample_file(path: Path):
    with open(path, "rb") as f:
        content = pickle.load(f)
    if not isinstance(content, dict) or "data" not in content or "labels" not in content:
        raise ValueError(f"Unsupported dataset format in {path}")

    data = np.asarray(content["data"], dtype=np.float32)
    labels = np.asarray(content["labels"], dtype=str)
    if data.ndim != 3 or data.shape[1:] != (config.NUM_LANDMARKS, config.COORDINATES_PER_LANDMARK):
        raise ValueError(f"Expected landmark data shaped (N, 21, 3) in {path}; got {data.shape}")
    if len(data) != len(labels):
        raise ValueError(f"Sample and label counts do not match in {path}")
    if not np.isfinite(data).all():
        raise ValueError(f"Non-finite landmark values found in {path}")
    return content, data, labels


def load_training_data():
    """Load unified dataset containing ASL-HG human hand data, Kaggle data, and extended gestures."""
    if not config.DATA_PICKLE_PATH.exists():
        from model.build_full_dataset import build_unified_dataset
        print("[*] Unified dataset not found. Generating now...")
        build_unified_dataset()

    content, X, y = _read_sample_file(config.DATA_PICKLE_PATH)
    split_tags = list(content.get("splits", [""] * len(y)))
    if len(split_tags) != len(y):
        split_tags = [""] * len(y)

    # Filter to only allowed default gesture classes
    allowed = set(config.DEFAULT_GESTURE_CLASSES)
    keep = np.asarray([label in allowed for label in y], dtype=bool)
    X, y = X[keep], y[keep]
    split_tags = [tag for tag, should_keep in zip(split_tags, keep) if should_keep]

    present = set(y.tolist())
    print(f"[*] Loaded {len(X)} total landmark samples across {len(present)} classes.")
    return X, y, split_tags


def _split_indices(labels: np.ndarray, split_tags: list, seed: int = 42):
    """Preserve source train/test splits and keep generated samples in training."""
    rng = np.random.default_rng(seed)
    train_idx, test_idx = [], []

    labels = np.asarray(labels)
    tags = [str(tag).strip().lower() for tag in split_tags]
    if len(tags) != len(labels):
        tags = [""] * len(labels)

    has_source_split = any(tag in {"train", "test"} for tag in tags)
    unique_labels = sorted(set(labels.tolist()))
    for label in unique_labels:
        indices = np.flatnonzero(labels == label)

        if not has_source_split:
            rng.shuffle(indices)
            if len(indices) < 2:
                train_idx.extend(indices.tolist())
                continue
            n_test = max(1, int(round(len(indices) * 0.15)))
            test_idx.extend(indices[:n_test].tolist())
            train_idx.extend(indices[n_test:].tolist())
            continue

        tagged_train = [idx for idx in indices if tags[idx] in {
            "train", "webcam", "synth_augmented", "synth_mirrored"
        }]
        tagged_test = [idx for idx in indices if tags[idx] == "test"]
        unassigned = [idx for idx in indices if tags[idx] not in {
            "train", "test", "webcam", "synth_augmented", "synth_mirrored"
        }]

        # Hold out a small stratified slice of new Kaggle/webcam samples, while
        # keeping synthetic variations out of the evaluation set.
        rng.shuffle(unassigned)
        if len(unassigned) >= 2:
            n_extra_test = max(1, int(round(len(unassigned) * 0.15)))
            tagged_test.extend(unassigned[:n_extra_test])
            tagged_train.extend(unassigned[n_extra_test:])
        else:
            tagged_train.extend(unassigned)

        # A class with a single sample cannot be evaluated and trained at once.
        # Prefer keeping it in the training set so the output class is learnable.
        if not tagged_train and tagged_test:
            tagged_test.sort()
            tagged_train.append(tagged_test.pop())

        train_idx.extend(tagged_train)
        test_idx.extend(tagged_test)

    return np.asarray(train_idx), np.asarray(test_idx), np.asarray([], dtype=int)


def _split_validation_indices(train_idx: np.ndarray, labels: np.ndarray, ratio=0.1, seed=43):
    """Class-balanced validation slice from training set."""
    rng = np.random.default_rng(seed)
    fit_idx, validation_idx = [], []
    for label in sorted(set(labels[train_idx].tolist())):
        candidates = np.asarray([
            idx for idx in train_idx if labels[idx] == label
        ], dtype=int)
        rng.shuffle(candidates)
        if len(candidates) < 2:
            fit_idx.extend(candidates.tolist())
            continue
        n_val = max(1, int(round(len(candidates) * ratio)))
        validation_idx.extend(candidates[:n_val].tolist())
        fit_idx.extend(candidates[n_val:].tolist())

    return np.asarray(fit_idx, dtype=int), np.asarray(validation_idx, dtype=int)


def build_cnn_model(input_shape=(21, 3), num_classes=46):
    """Build the 1D CNN architecture optimized for 21-point 3D hand landmark coordinates."""
    import tensorflow as tf
    from tensorflow.keras import layers, models

    model = models.Sequential([
        layers.Input(shape=input_shape, name="landmarks_input"),
        layers.Conv1D(64, kernel_size=3, padding="same", activation="relu"),
        layers.Dropout(0.2),
        layers.Conv1D(128, kernel_size=3, padding="same", activation="relu"),
        layers.MaxPooling1D(pool_size=2),
        layers.Dropout(0.2),
        layers.Conv1D(256, kernel_size=3, padding="same", activation="relu"),
        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation="softmax", name="gesture_output")
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


def train_gesture_model(epochs: int = 25, batch_size: int = 64):
    """Trains the 1D CNN gesture model on the unified dataset."""
    import tensorflow as tf

    X, y_raw, split_tags = load_training_data()
    unique_classes = sorted(set(y_raw.tolist()))
    class_to_idx = {name: idx for idx, name in enumerate(unique_classes)}
    y_indices = np.asarray([class_to_idx[name] for name in y_raw], dtype=np.int32)
    y_one_hot = tf.keras.utils.to_categorical(y_indices, num_classes=len(unique_classes))

    has_source_split = (
        len(split_tags) == len(y_raw)
        and any(str(tag).strip().lower() in {"train", "test"} for tag in split_tags)
    )
    train_idx, test_idx, _ = _split_indices(y_raw, split_tags)
    train_idx, validation_idx = _split_validation_indices(train_idx, y_raw, ratio=0.1)

    X_train, y_train = X[train_idx], y_one_hot[train_idx]
    X_test, y_test = X[test_idx], y_one_hot[test_idx]
    X_val, y_val = X[validation_idx], y_one_hot[validation_idx]

    print(f"[*] Training on {len(X_train)} samples, Validating on {len(X_val)} samples, Testing on {len(X_test)} samples.")
    print(f"[*] Classes to train: {len(unique_classes)} ({unique_classes[:10]} ... {unique_classes[-5:]})")

    model = build_cnn_model(
        input_shape=(config.NUM_LANDMARKS, config.COORDINATES_PER_LANDMARK),
        num_classes=len(unique_classes)
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=6, restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5, verbose=1
        )
    ]

    # Compute class weights for dataset balance
    class_counts = np.bincount(y_indices[train_idx], minlength=len(unique_classes))
    class_weight = {
        cls_idx: float(len(train_idx) / (len(unique_classes) * max(1, count)))
        for cls_idx, count in enumerate(class_counts)
    }

    history = model.fit(
        x=X_train,
        y=y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=1
    )

    eval_loss, eval_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\n[+] Held-out Test Accuracy: {eval_acc * 100:.2f}%; Loss: {eval_loss:.4f}")

    test_predictions = model.predict(X_test, verbose=0)
    X_test_mirrored = X[test_idx].copy()
    X_test_mirrored[:, :, 0] *= -1.0
    mirror_loss, mirror_acc = model.evaluate(X_test_mirrored, y_test, verbose=0)
    mirror_predictions = model.predict(X_test_mirrored, verbose=0)
    print(f"[+] Mirrored held-out accuracy: {mirror_acc * 100:.2f}%; Loss: {mirror_loss:.4f}")

    true_indices = np.argmax(y_test, axis=1)
    predicted_indices = np.argmax(test_predictions, axis=1)
    mirror_predicted_indices = np.argmax(mirror_predictions, axis=1)
    per_class_metrics = {}
    for class_idx, class_name in enumerate(unique_classes):
        class_mask = true_indices == class_idx
        sample_count = int(np.count_nonzero(class_mask))
        if sample_count:
            predicted_counts = np.bincount(
                predicted_indices[class_mask], minlength=len(unique_classes)
            )
            predicted_counts[class_idx] = 0
            confused_indices = np.argsort(predicted_counts)[::-1]
            top_confusions = [
                {"class": unique_classes[idx], "count": int(predicted_counts[idx])}
                for idx in confused_indices[:3]
                if predicted_counts[idx] > 0
            ]
            class_accuracy = float(np.mean(predicted_indices[class_mask] == class_idx))
        else:
            top_confusions = []
            class_accuracy = None
        per_class_metrics[class_name] = {
            "test_samples": sample_count,
            "accuracy": round(class_accuracy, 4) if class_accuracy is not None else None,
            "mirrored_accuracy": (
                round(float(np.mean(mirror_predicted_indices[class_mask] == class_idx)), 4)
                if sample_count else None
            ),
            "top_confusions": top_confusions,
        }

    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.save(str(config.KERAS_MODEL_PATH))
    try:
        model.save(str(config.H5_MODEL_PATH))
    except Exception:
        pass

    with open(config.CLASSES_PATH, "w", encoding="utf-8") as f:
        json.dump(unique_classes, f, indent=2)
    with open(config.LABELS_PATH, "wb") as f:
        pickle.dump(unique_classes, f)

    categories = {
        "alphabets": [cls for cls in unique_classes if cls in config.ASL_ALPHABETS],
        "numbers": [cls for cls in unique_classes if cls in config.ASL_NUMBERS],
        "phrases": [cls for cls in unique_classes if cls in config.ASL_PHRASES]
    }

    source_tags = {str(tag).strip().lower() for tag in split_tags}
    source_components = []
    if source_tags & {"train", "test"}:
        source_components.append("ASL-HG")
    if "kaggle" in source_tags:
        source_components.append("Kaggle")
    if "webcam" in source_tags:
        source_components.append("Webcam")
    if "synth_augmented" in source_tags:
        source_components.append("Landmark augmentation")
    if "synth_mirrored" in source_tags:
        source_components.append("left-right mirror augmentation")

    metrics = {
        "timestamp": datetime.datetime.now().isoformat(),
        "model_data_version": config.MODEL_DATA_VERSION,
        "dataset_source": " + ".join(source_components) or "Unknown",
        "split_method": (
            "source_aware_train_test_synthetic_train_only"
            if has_source_split else "stratified_class_balanced_85_15"
        ),
        "total_samples": int(len(X)),
        "train_samples": int(len(X_train)),
        "validation_samples": int(len(X_val)),
        "test_samples": int(len(X_test)),
        "num_classes": len(unique_classes),
        "classes": unique_classes,
        "categories": categories,
        "class_weighting": "inverse_frequency",
        "per_class_metrics": per_class_metrics,
        "epochs_trained": len(history.history["loss"]),
        "train_accuracy": round(float(history.history["accuracy"][-1]), 4),
        "train_loss": round(float(history.history["loss"][-1]), 4),
        "test_accuracy": round(float(eval_acc), 4),
        "test_loss": round(float(eval_loss), 4),
        "mirrored_holdout_accuracy": round(float(mirror_acc), 4),
        "mirrored_holdout_loss": round(float(mirror_loss), 4),
        "evaluation_note": (
            "The mirrored holdout reflects source test landmarks to estimate left-hand robustness; "
            "it is not a substitute for a real left-hand camera test. Some synthetic-only classes "
            "have no source test examples; see per_class_metrics.test_samples."
        )
    }

    with open(config.METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"[+] Model and metadata successfully saved to {config.MODEL_DIR}")
    return model, metrics


if __name__ == "__main__":
    train_gesture_model()
