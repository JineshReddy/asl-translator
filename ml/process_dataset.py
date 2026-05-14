"""
ml/process_dataset.py  v3.0
============================
Extracts MediaPipe hand landmarks using the NEW Tasks Vision API
(compatible with mediapipe 0.10.30+ on Python 3.13).

Uses the hand_landmarker.task file already in backend/model/.

Usage:
    python ml/process_dataset.py

Output: ml/dataset.csv  (127 columns: label + 63 left + 63 right)
"""

import csv
import sys
import time
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT        = Path(__file__).parent.parent
DATA_DIR    = Path(r"E:\Jinesh\Dataset\asl_alphabet_train\asl_alphabet_train")
OUTPUT_CSV  = Path(__file__).parent / "dataset.csv"
MODEL_FILE  = ROOT / "backend" / "model" / "hand_landmarker.task"

MAX_PER_LETTER = 600     # target detected samples per letter
ATTEMPT_LIMIT  = 3000    # max images to try per letter

LETTERS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

HEADER = (
    ["label"]
    + [f"L{ax}_{i}" for i in range(21) for ax in ("x","y","z")]
    + [f"R{ax}_{i}" for i in range(21) for ax in ("x","y","z")]
)

# ── Imports ────────────────────────────────────────────────────────────────────
try:
    import cv2
except ImportError:
    sys.exit("[ERROR] Run: pip install opencv-python")

try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
except ImportError:
    sys.exit("[ERROR] Run: pip install mediapipe")

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False

# ── Validate model file ────────────────────────────────────────────────────────
if not MODEL_FILE.exists():
    # Try to find it elsewhere
    alt = ROOT / "backend" / "hand_landmarker.task"
    if alt.exists():
        MODEL_FILE = alt
    else:
        sys.exit(f"[ERROR] hand_landmarker.task not found at {MODEL_FILE}\n"
                 "Run the backend once — it downloads the model automatically.")

print(f"[INIT] Using model: {MODEL_FILE}")
print("[INIT] Setting up MediaPipe HandLandmarker...")

base_options = mp_python.BaseOptions(model_asset_path=str(MODEL_FILE))
options = mp_vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=mp_vision.RunningMode.IMAGE,
    num_hands=2,
    min_hand_detection_confidence=0.3,
    min_hand_presence_confidence=0.3,
    min_tracking_confidence=0.3,
)
detector = mp_vision.HandLandmarker.create_from_options(options)
print("[INIT] Ready.\n")


def pad_image(img, pad_ratio=0.3):
    """Add white padding so MediaPipe has context around the hand."""
    h, w = img.shape[:2]
    pad = int(max(h, w) * pad_ratio)
    return cv2.copyMakeBorder(img, pad, pad, pad, pad,
                              cv2.BORDER_CONSTANT, value=[255, 255, 255])

def to_rgb(img):
    """Ensure image is RGB regardless of source format."""
    if len(img.shape) == 2:          # grayscale
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:            # BGRA
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

def try_detect(rgb_img):
    """Run MediaPipe on one RGB image, return result or None."""
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_img)
    result = detector.detect(mp_img)
    return result if result.hand_landmarks else None

def extract_landmarks(image_path: Path):
    """Returns (left[63], right[63]) or None if no hand found.
    Tries: original → padded → flipped → flipped+padded → resized versions.
    """
    img_bgr = cv2.imread(str(image_path))
    if img_bgr is None:
        return None

    base_rgb    = to_rgb(img_bgr)
    padded_rgb  = to_rgb(pad_image(img_bgr))
    flip_rgb    = cv2.flip(base_rgb,   1)
    flip_pad    = cv2.flip(padded_rgb, 1)
    # Also try resizing to 640px wide for tiny images
    h, w = img_bgr.shape[:2]
    if w < 300:
        scale     = 640 / w
        big_bgr   = cv2.resize(img_bgr, (int(w*scale), int(h*scale)))
        big_rgb   = to_rgb(big_bgr)
        big_pad   = to_rgb(pad_image(big_bgr))
        candidates = [base_rgb, padded_rgb, flip_rgb, flip_pad, big_rgb, big_pad]
    else:
        candidates = [base_rgb, padded_rgb, flip_rgb, flip_pad]

    for frame in candidates:
        result = try_detect(frame)
        if result is None:
            continue

        left_slot  = [0.0] * 63
        right_slot = [0.0] * 63
        # ASL is one-handed — always store first detected hand in left_slot.
        # This matches what the app does (ignoring mirrored Left/Right labels).
        first_lms = result.hand_landmarks[0]
        flat = [coord for lm in first_lms for coord in (lm.x, lm.y, lm.z)]
        left_slot = flat

        if any(v != 0.0 for v in left_slot) or any(v != 0.0 for v in right_slot):
            return left_slot, right_slot

    return None



def main():
    if not DATA_DIR.exists():
        sys.exit(f"[ERROR] Dataset not found: {DATA_DIR}")

    print(f"[INFO] Dataset : {DATA_DIR}")
    print(f"[INFO] Output  : {OUTPUT_CSV}")
    print(f"[INFO] Target  : {MAX_PER_LETTER} detected samples per letter\n")

    total    = 0
    summary  = {}
    t0       = time.time()

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(HEADER)

        for letter in LETTERS:
            letter_dir = DATA_DIR / letter
            if not letter_dir.exists():
                print(f"  [{letter}] SKIP - folder missing")
                summary[letter] = 0
                continue

            images   = [p for p in letter_dir.glob("*")
                        if p.suffix.lower() in (".jpg",".jpeg",".png",".bmp")][:ATTEMPT_LIMIT]
            detected = 0
            tried    = 0

            for img_path in images:
                if detected >= MAX_PER_LETTER:
                    break
                tried += 1
                res = extract_landmarks(img_path)
                if res is None:
                    continue
                left_slot, right_slot = res
                writer.writerow([letter] + left_slot + right_slot)
                detected += 1

            summary[letter] = detected
            total          += detected
            rate = f"{detected/tried*100:.0f}%" if tried else "n/a"
            print(f"  [{letter}]  {detected:4d} samples  (detection {rate} of {tried} tried)")

    elapsed = time.time() - t0
    print(f"\n{'='*50}")
    print(f"  Done in {elapsed/60:.1f} min  |  Total rows: {total}")
    low     = [f"{l}({n})" for l,n in summary.items() if 0 < n < 50]
    missing = [l for l,n in summary.items() if n == 0]
    if low:     print(f"  Low samples : {', '.join(low)}")
    if missing: print(f"  Missing     : {', '.join(missing)}")
    print(f"\nNext: python ml/train_model.py\n{'='*50}")


if __name__ == "__main__":
    main()
