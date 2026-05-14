"""
ISL/ASL Model Trainer  -- ml/train_model.py  v4.0
=================================================
Trains either:
  * LSTM    -- on landmark SEQUENCES from sequences.npz  (default)
  * Dense   -- on single-frame landmarks from dataset.csv (legacy fallback)

Key features:
  * --mode lstm  : Bidirectional LSTM on 20-frame landmark sequences
  * --mode dense : Original Dense NN on single-frame landmarks (v3 behaviour)
  * Wrist-relative normalization (both modes)
  * Dynamic class detection from data
  * Label smoothing, class weighting, cosine annealing

Usage:
    python ml/train_model.py                 # Auto-detect (LSTM if sequences.npz exists)
    python ml/train_model.py --mode lstm     # Force LSTM
    python ml/train_model.py --mode dense    # Force Dense (legacy)

Output:
    LSTM   -> backend/model/isl_model_lstm.h5  + scaler.pkl + classes.json + model_config.json
    Dense  -> backend/model/isl_model.h5       + scaler.pkl + classes.json + model_config.json
"""

import os
import sys
import json
import argparse
import numpy as np
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
SCRIPT_DIR    = Path(__file__).parent
DATASET_CSV   = SCRIPT_DIR / "dataset.csv"
SEQUENCES_NPZ = SCRIPT_DIR / "sequences.npz"
MODEL_DIR     = SCRIPT_DIR.parent / "backend" / "model"
CLASSES_JSON  = MODEL_DIR / "classes.json"
CONFIG_JSON   = MODEL_DIR / "model_config.json"

# Add ml/ to path so we can import normalize.py
sys.path.insert(0, str(SCRIPT_DIR))
from normalize import normalize_landmarks, normalize_sequence


def parse_args():
    p = argparse.ArgumentParser(description="Train ISL/ASL model")
    p.add_argument("--mode", choices=["lstm", "dense", "auto"], default="auto",
                   help="Model type: lstm, dense, or auto (default: auto)")
    p.add_argument("--epochs", type=int, default=300, help="Max training epochs")
    p.add_argument("--batch-size", type=int, default=64, help="Batch size")
    return p.parse_args()


def detect_mode():
    """Auto-detect mode based on available data files."""
    if SEQUENCES_NPZ.exists():
        print("[AUTO] Found sequences.npz  -> using LSTM mode")
        return "lstm"
    elif DATASET_CSV.exists():
        print("[AUTO] Found dataset.csv  -> using Dense mode")
        return "dense"
    else:
        sys.exit("[ERROR] No training data found.\n"
                 "  For LSTM:  python ml/extract_sequences.py\n"
                 "  For Dense: python ml/process_dataset.py")


def build_classes(labels_array):
    """Build sorted class list from labels. Letters first, then words."""
    all_labels = sorted(set(labels_array))
    letter_classes = sorted([c for c in all_labels if len(c) == 1 and c.isalpha()])
    word_classes   = sorted([c for c in all_labels if c not in letter_classes])
    return letter_classes + word_classes, letter_classes, word_classes


def print_distribution(classes, labels):
    """Print class distribution."""
    print("\n[DATA] Class distribution:")
    for c in classes:
        n = int(np.sum(labels == c))
        bar = "#" * min(n // 5, 40)
        flag = " <- add more data!" if n < 30 else ""
        print(f"  {c:15s}: {n:4d}  {bar}{flag}")


# ══════════════════════════════════════════════════════════════════════════════
#   LSTM TRAINING
# ══════════════════════════════════════════════════════════════════════════════
def train_lstm(args):
    """Train Bidirectional LSTM on landmark sequences."""
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import (
        Dense, Dropout, BatchNormalization,
        LSTM, Bidirectional, Masking,
    )
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    from tensorflow.keras.regularizers import l2
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.utils.class_weight import compute_class_weight
    import joblib

    tf.random.set_seed(42)
    np.random.seed(42)
    print(f"[ML] TensorFlow: {tf.__version__}")

    # ── Load sequences ────────────────────────────────────────────────────────
    print(f"[DATA] Loading sequences from: {SEQUENCES_NPZ}")
    data = np.load(str(SEQUENCES_NPZ), allow_pickle=True)
    X_raw = data["X"]          # (N, seq_len, 126)
    labels = data["labels"]    # (N,) strings

    seq_len = X_raw.shape[1]
    print(f"[DATA] Loaded {len(X_raw)} sequences, shape {X_raw.shape}")
    print(f"[DATA] Sequence length: {seq_len} frames ({seq_len/10:.1f}s at 10fps)")

    # ── Build classes ─────────────────────────────────────────────────────────
    labels = np.array([str(l).upper().strip() for l in labels])
    CLASSES, LETTER_CLASSES, WORD_CLASSES = build_classes(labels)
    print(f"\n[DATA] {len(LETTER_CLASSES)} letters + {len(WORD_CLASSES)} words = {len(CLASSES)} classes")
    print_distribution(CLASSES, labels)

    # ── Normalize each frame independently ────────────────────────────────────
    print("\n[ML] Applying per-frame wrist-relative normalization...")
    X_norm = np.array([normalize_sequence(seq) for seq in X_raw], dtype=np.float32)
    print(f"[ML] Normalized shape: {X_norm.shape}")

    # ── Encode labels ─────────────────────────────────────────────────────────
    label_to_idx = {c: i for i, c in enumerate(CLASSES)}
    y_idx = np.array([label_to_idx[l] for l in labels if l in label_to_idx])

    # Filter out unknown labels
    mask = np.array([l in label_to_idx for l in labels])
    X_norm = X_norm[mask]
    y_idx  = y_idx[:len(X_norm)]

    num_classes = len(CLASSES)
    y_cat = tf.keras.utils.to_categorical(y_idx, num_classes)

    # ── Train/test split ──────────────────────────────────────────────────────
    X_train, X_test, y_train, y_test, y_train_idx, y_test_idx = train_test_split(
        X_norm, y_cat, y_idx, test_size=0.15, random_state=42, stratify=y_idx,
    )

    # ── Scale features (per-frame, flatten  -> scale  -> reshape) ─────────────────
    N_train, T, F = X_train.shape
    N_test = X_test.shape[0]

    scaler = StandardScaler()
    X_train_flat = X_train.reshape(-1, F)   # (N*T, 126)
    X_test_flat  = X_test.reshape(-1, F)

    X_train_flat = scaler.fit_transform(X_train_flat)
    X_test_flat  = scaler.transform(X_test_flat)

    X_train = X_train_flat.reshape(N_train, T, F)
    X_test  = X_test_flat.reshape(N_test, T, F)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    scaler_path = MODEL_DIR / "scaler.pkl"
    joblib.dump(scaler, str(scaler_path))
    print(f"[ML] Scaler saved  -> {scaler_path}")

    # ── Data Augmentation (sequence-aware) ────────────────────────────────────
    print("[ML] Augmenting training sequences (6×)...")
    augmented_X = [X_train]
    augmented_y = [y_train]

    for _ in range(6):
        # Gaussian noise per frame
        noise = np.random.normal(0, 0.012, X_train.shape).astype(np.float32)
        # Scale jitter  -- same scale across all frames in a sequence
        scale = np.random.uniform(0.97, 1.03, (N_train, 1, 1)).astype(np.float32)
        scale = np.broadcast_to(scale, X_train.shape)
        # Small positional jitter per frame
        translate = np.random.normal(0, 0.008, X_train.shape).astype(np.float32)

        augmented_X.append((X_train + noise) * scale + translate)
        augmented_y.append(y_train)

    X_train = np.vstack(augmented_X)
    y_train = np.vstack(augmented_y)

    idx = np.random.permutation(len(X_train))
    X_train, y_train = X_train[idx], y_train[idx]

    print(f"[ML] Train sequences (after aug): {len(X_train)}")
    print(f"[ML] Val sequences              : {len(X_test)}")

    # ── LSTM Model ────────────────────────────────────────────────────────────
    model = Sequential([
        Bidirectional(
            LSTM(128, return_sequences=True, kernel_regularizer=l2(1e-4)),
            input_shape=(T, F),
        ),
        BatchNormalization(),
        Dropout(0.3),

        Bidirectional(
            LSTM(64, return_sequences=False, kernel_regularizer=l2(1e-4)),
        ),
        BatchNormalization(),
        Dropout(0.3),

        Dense(128, activation="relu", kernel_regularizer=l2(1e-4)),
        BatchNormalization(),
        Dropout(0.2),

        Dense(num_classes, activation="softmax"),
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
        metrics=["accuracy"],
    )
    model.summary()

    # ── Callbacks ─────────────────────────────────────────────────────────────
    callbacks = [
        EarlyStopping(monitor="val_accuracy", patience=20,
                      restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=8,
                          verbose=1, min_lr=1e-6),
    ]

    # ── Class weights ─────────────────────────────────────────────────────────
    y_train_idx_aug = np.argmax(y_train, axis=1)
    class_weights_arr = compute_class_weight(
        class_weight='balanced',
        classes=np.arange(num_classes),
        y=y_train_idx_aug,
    )
    class_weight_dict = {i: w for i, w in enumerate(class_weights_arr)}
    print(f"[ML] Class weights range: {min(class_weights_arr):.2f} - {max(class_weights_arr):.2f}")

    # ── Train ─────────────────────────────────────────────────────────────────
    print("\n[ML] Training LSTM model...")
    history = model.fit(
        X_train, y_train,
        epochs=args.epochs,
        batch_size=args.batch_size,
        validation_data=(X_test, y_test),
        callbacks=callbacks,
        class_weight=class_weight_dict,
        verbose=1,
    )

    # ── Evaluate ──────────────────────────────────────────────────────────────
    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"\n[RESULT] Test Accuracy : {accuracy * 100:.2f}%")
    print(f"[RESULT] Test Loss     : {loss:.4f}")

    # Per-class report
    print("\n[RESULT] Per-class accuracy:")
    y_pred = model.predict(X_test, verbose=0)
    y_true = np.argmax(y_test, axis=1)
    y_pred_idx = np.argmax(y_pred, axis=1)
    for i, c in enumerate(CLASSES):
        m = y_true == i
        if m.sum() == 0:
            continue
        acc_c = (y_pred_idx[m] == i).mean() * 100
        bar = "#" * int(acc_c / 5)
        flag = "  <- needs more data" if acc_c < 70 else ""
        print(f"  {c:15s}: {acc_c:5.1f}%  {bar}{flag}")

    # ── Save ──────────────────────────────────────────────────────────────────
    model_path = MODEL_DIR / "isl_model_lstm.h5"
    model.save(str(model_path))
    print(f"\n[SAVE] LSTM model saved  -> {model_path}")

    return CLASSES, LETTER_CLASSES, WORD_CLASSES, num_classes, accuracy, "lstm", seq_len


# ══════════════════════════════════════════════════════════════════════════════
#   DENSE NN TRAINING (legacy  -- same as v3)
# ══════════════════════════════════════════════════════════════════════════════
def train_dense(args):
    """Train Dense NN on single-frame landmarks (legacy v3 behaviour)."""
    import pandas as pd
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    from tensorflow.keras.regularizers import l2
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.utils.class_weight import compute_class_weight
    import joblib

    tf.random.set_seed(42)
    np.random.seed(42)
    print(f"[ML] TensorFlow: {tf.__version__}")

    # ── Load CSV ──────────────────────────────────────────────────────────────
    if not DATASET_CSV.exists():
        sys.exit(f"[ERROR] Dataset not found: {DATASET_CSV}\n"
                 "  Run: python ml/process_dataset.py")

    print(f"[DATA] Loading: {DATASET_CSV}")
    df = pd.read_csv(DATASET_CSV)
    print(f"[DATA] {len(df)} rows loaded")

    label_col    = "label"
    feature_cols = [c for c in df.columns if c != label_col]

    if len(feature_cols) == 63:
        print("[COMPAT] Padding 63  -> 126 features")
        for i in range(63):
            df[f"rpad_{i}"] = 0.0
        feature_cols = feature_cols + [f"rpad_{i}" for i in range(63)]

    if len(feature_cols) != 126:
        sys.exit(f"[ERROR] Expected 126 features, got {len(feature_cols)}")

    df[label_col] = df[label_col].str.upper().str.strip()
    labels_arr = df[label_col].values
    CLASSES, LETTER_CLASSES, WORD_CLASSES = build_classes(labels_arr)
    print(f"\n[DATA] {len(LETTER_CLASSES)} letters + {len(WORD_CLASSES)} words = {len(CLASSES)} classes")
    print_distribution(CLASSES, labels_arr)

    # ── Normalize ─────────────────────────────────────────────────────────────
    print("\n[ML] Applying wrist-relative normalization...")
    raw_X = df[feature_cols].values.tolist()
    norm_X = [normalize_landmarks(row) for row in raw_X]
    X = np.array(norm_X, dtype=np.float32)

    # ── Encode labels ─────────────────────────────────────────────────────────
    label_to_idx = {c: i for i, c in enumerate(CLASSES)}
    y_raw = df[label_col].map(label_to_idx).values

    unknown = set(df[label_col].unique()) - set(CLASSES)
    if unknown:
        print(f"[WARN] Unknown labels dropped: {unknown}")
        mask = df[label_col].isin(CLASSES)
        X     = X[mask]
        y_raw = y_raw[mask]

    num_classes = len(CLASSES)
    y_cat = tf.keras.utils.to_categorical(y_raw, num_classes)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_cat, test_size=0.15, random_state=42, stratify=y_raw,
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, str(MODEL_DIR / "scaler.pkl"))
    print(f"[ML] Scaler saved  -> {MODEL_DIR / 'scaler.pkl'}")

    # ── Augment ───────────────────────────────────────────────────────────────
    print("[ML] Augmenting (8×)...")
    aug_X, aug_y = [X_train], [y_train]
    for _ in range(8):
        noise     = np.random.normal(0, 0.015, X_train.shape)
        scale     = np.random.uniform(0.97, 1.03, X_train.shape)
        translate = np.random.normal(0, 0.01, X_train.shape)
        aug_X.append((X_train + noise) * scale + translate)
        aug_y.append(y_train)
    X_train = np.vstack(aug_X)
    y_train = np.vstack(aug_y)
    idx = np.random.permutation(len(X_train))
    X_train, y_train = X_train[idx], y_train[idx]

    print(f"[ML] Train: {len(X_train)}, Val: {len(X_test)}")

    # ── Model ─────────────────────────────────────────────────────────────────
    model = Sequential([
        Dense(512, activation="relu", kernel_regularizer=l2(1e-4), input_shape=(126,)),
        BatchNormalization(), Dropout(0.4),
        Dense(512, activation="relu", kernel_regularizer=l2(1e-4)),
        BatchNormalization(), Dropout(0.35),
        Dense(256, activation="relu", kernel_regularizer=l2(1e-4)),
        BatchNormalization(), Dropout(0.3),
        Dense(128, activation="relu", kernel_regularizer=l2(1e-4)),
        BatchNormalization(), Dropout(0.25),
        Dense(num_classes, activation="softmax"),
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
        metrics=["accuracy"],
    )
    model.summary()

    callbacks = [
        EarlyStopping(monitor="val_accuracy", patience=20,
                      restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=8,
                          verbose=1, min_lr=1e-6),
    ]

    y_train_idx = np.argmax(y_train, axis=1)
    cw_arr = compute_class_weight('balanced', classes=np.arange(num_classes), y=y_train_idx)
    cw_dict = {i: w for i, w in enumerate(cw_arr)}

    # ── Train ─────────────────────────────────────────────────────────────────
    print("\n[ML] Training Dense NN model...")
    model.fit(
        X_train, y_train,
        epochs=args.epochs, batch_size=args.batch_size,
        validation_data=(X_test, y_test),
        callbacks=callbacks, class_weight=cw_dict, verbose=1,
    )

    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"\n[RESULT] Test Accuracy : {accuracy * 100:.2f}%")
    print(f"[RESULT] Test Loss     : {loss:.4f}")

    # Per-class report
    print("\n[RESULT] Per-class accuracy:")
    y_pred = model.predict(X_test, verbose=0)
    y_true = np.argmax(y_test, axis=1)
    y_pred_idx = np.argmax(y_pred, axis=1)
    for i, c in enumerate(CLASSES):
        m = y_true == i
        if m.sum() == 0:
            continue
        acc_c = (y_pred_idx[m] == i).mean() * 100
        bar = "#" * int(acc_c / 5)
        flag = "  <- needs more data" if acc_c < 70 else ""
        print(f"  {c:15s}: {acc_c:5.1f}%  {bar}{flag}")

    model_path = MODEL_DIR / "isl_model.h5"
    model.save(str(model_path))
    print(f"\n[SAVE] Dense model saved  -> {model_path}")

    return CLASSES, LETTER_CLASSES, WORD_CLASSES, num_classes, accuracy, "dense", 1


# ══════════════════════════════════════════════════════════════════════════════
#   MAIN
# ══════════════════════════════════════════════════════════════════════════════
def main():
    args = parse_args()

    print("\n" + "=" * 60)
    print("  ASL/ISL Keras Model Trainer  -- v4.0")
    print("=" * 60)

    mode = args.mode if args.mode != "auto" else detect_mode()
    print(f"[MODE] Training mode: {mode.upper()}\n")

    if mode == "lstm":
        CLASSES, LETTER_CLASSES, WORD_CLASSES, num_classes, accuracy, model_type, seq_len = train_lstm(args)
    else:
        CLASSES, LETTER_CLASSES, WORD_CLASSES, num_classes, accuracy, model_type, seq_len = train_dense(args)

    # ── Save classes.json ─────────────────────────────────────────────────────
    classes_data = {
        "classes":        CLASSES,
        "letter_classes": LETTER_CLASSES,
        "word_classes":   WORD_CLASSES,
        "num_classes":    num_classes,
    }
    with open(CLASSES_JSON, "w") as f:
        json.dump(classes_data, f, indent=2)
    print(f"[SAVE] Classes saved  -> {CLASSES_JSON}")

    # ── Save model_config.json ────────────────────────────────────────────────
    config = {
        "model_type": model_type,
        "seq_len":    seq_len,
        "num_classes": num_classes,
        "input_features": 126,
    }
    with open(CONFIG_JSON, "w") as f:
        json.dump(config, f, indent=2)
    print(f"[SAVE] Config saved  -> {CONFIG_JSON}")

    # ── Summary ───────────────────────────────────────────────────────────────
    if accuracy < 0.75:
        print("\n[WARN] Accuracy below 75%. Tips:")
        print("  1. Collect more samples per class")
        print("  2. Check data quality and consistency")
        print("  3. Look at per-class report above for weak classes")
    else:
        print("\n[OK] Model ready! Restart the backend server:")
        print("     cd backend && python app.py")

    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
