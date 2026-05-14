"""
ml/normalize.py
================
Wrist-relative landmark normalization.

WHY: Raw (x, y, z) coordinates from MediaPipe vary by where the hand sits
in the frame. Normalizing relative to the wrist and dividing by hand span
makes predictions position- and scale-invariant — the single biggest
accuracy improvement for landmark-based classifiers.

Shared between:
  - ml/train_model.py   (applied before fitting the scaler)
  - backend/app.py       (applied at inference time, before scaler.transform)
"""

import numpy as np


def normalize_hand(flat_63: list) -> list:
    """
    Normalize one hand's 63 floats (21 landmarks × x,y,z).

    Steps:
      1. Translate so wrist (landmark 0) is at the origin.
      2. Scale so the maximum landmark distance from wrist = 1.0.

    Returns zeros unchanged (absent hand).
    """
    arr = np.array(flat_63, dtype=np.float32).reshape(21, 3)
    if np.all(arr == 0.0):
        return flat_63  # hand not detected — keep zero-padded slot

    wrist = arr[0].copy()
    arr -= wrist  # translate to wrist origin

    scale = np.max(np.linalg.norm(arr, axis=1))
    if scale > 1e-6:
        arr /= scale  # normalize to unit scale

    return arr.flatten().tolist()


def normalize_landmarks(flat_126: list) -> list:
    """
    Normalize the full 126-float landmark vector (left hand + right hand).
    Left  = flat_126[0:63]
    Right = flat_126[63:126]
    """
    left  = normalize_hand(flat_126[:63])
    right = normalize_hand(flat_126[63:])
    return left + right


def normalize_sequence(sequence) -> np.ndarray:
    """
    Normalize a sequence of landmark frames for LSTM input.

    Each frame is independently wrist-normalized (same as Dense NN training),
    preserving the temporal structure of the gesture.

    Args:
        sequence: array-like shape (T, 126) — T frames of 126-float landmarks

    Returns:
        numpy array shape (T, 126) with each frame independently normalized
    """
    arr = np.array(sequence, dtype=np.float32)
    if arr.ndim == 1:
        # Single frame passed — normalize and return as (1, 126)
        return np.array([normalize_landmarks(arr.tolist())], dtype=np.float32)
    return np.array(
        [normalize_landmarks(frame.tolist()) for frame in arr],
        dtype=np.float32,
    )
