"""
ml/process_wlasl_landmarks.py  v1.0
=====================================
Processes the WLASL-300-landmarks Kaggle dataset into our dataset.csv format.

DATASET:
  Name : WLASL-300-landmarks (by Che Dinh Nguyen)
  URL  : https://www.kaggle.com/datasets/chinhde/wlasl-300-landmarks
  Size : ~578 MB (no competition rules, just a Kaggle account needed)

HOW TO DOWNLOAD:
  1. Install Kaggle CLI:
       pip install kaggle

  2. Put your kaggle.json API key at:
       C:\\Users\\<you>\\.kaggle\\kaggle.json
     (Get from: https://www.kaggle.com/settings > API > Create New Token)

  3. Download:
       kaggle datasets download -d chinhde/wlasl-300-landmarks -p data/wlasl_landmarks

  4. Unzip:
       cd data/wlasl_landmarks
       tar -xf wlasl-300-landmarks.zip
       cd ../..

  5. Run this script:
       python ml/process_wlasl_landmarks.py

JSON FORMAT (from dataset inspection):
  Root: { "root": { "class_id": [ <samples> ] } }
  OR:   { "<sign_name>": [ <samples> ] }

  Each sample:
    {
      "keyframes": <int>,
      "landmarks": {
        "0": {
          "pose":  [[x, y, z], ...],   # 15 pose landmarks
          "right": [[x, y, z], ...],   # 21 right-hand landmarks
          "left":  [[x, y, z], ...]    # 21 left-hand landmarks
        },
        "1": { ... },
        ...
      }
    }

OUTPUT:
  Appends word gesture samples to ml/dataset.csv in the same 126-float format.

CLASSES AVAILABLE IN THIS DATASET (from the 100 signs):
  yes, help, water, bad, hot, like, how, name, go, work, drink, fish, dog,
  bird, walk, finish (→DONE), new, many, full, have, learn, meet, visit,
  show, change, can, day, last, soon, arrive, drive, travel, buy, last, ...

Usage:
    python ml/process_wlasl_landmarks.py
    python ml/process_wlasl_landmarks.py --max-per-sign 300
    python ml/process_wlasl_landmarks.py --include-all   # import all 100 signs
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT         = Path(__file__).parent.parent
WLASL_DIR    = ROOT / "data" / "wlasl_landmarks"
OUTPUT_CSV   = Path(__file__).parent / "dataset.csv"

# Files inside the dataset
TRAIN_JSON   = WLASL_DIR / "wasl100_landmarks_train.json"
VAL_JSON     = WLASL_DIR / "wasl100_landmarks_val.json"
TEST_JSON    = WLASL_DIR / "wasl100_landmarks_test.json"
CLASSES_TXT  = WLASL_DIR / "top_100_classes.txt"

# ── CSV header (matches the rest of our pipeline) ─────────────────────────────
HEADER = (
    ["label"]
    + [f"L{ax}_{i}" for i in range(21) for ax in ("x", "y", "z")]
    + [f"R{ax}_{i}" for i in range(21) for ax in ("x", "y", "z")]
)

# ── Mapping: WLASL sign name → our dataset label ──────────────────────────────
# Only signs that exist in WLASL-100 are listed.  Add more as needed.
SIGN_MAP = {
    # Core target words
    "yes":          "YES",
    "help":         "HELP",
    "water":        "WATER",
    "bad":          "BAD",
    "hot":          "HOT",
    "like":         "LIKE",
    "how":          "HOW",
    "name":         "NAME",
    "finish":       "DONE",     # "finish" = done in ASL
    "go":           "GO",
    "work":         "WORK",
    "drink":        "DRINK",
    "dog":          "DOG",
    "bird":         "BIRD",
    "walk":         "WALK",
    "new":          "NEW",
    "many":         "MANY",
    "full":         "FULL",
    "have":         "HAVE",
    "learn":        "LEARN",
    "meet":         "MEET",
    "visit":        "VISIT",
    "show":         "SHOW",
    "change":       "CHANGE",
    "can":          "CAN",
    "day":          "DAY",
    "last":         "LAST",
    "soon":         "SOON",
    "arrive":       "ARRIVE",
    "drive":        "DRIVE",
    "travel":       "TRAVEL",
    "buy":          "BUY",
    "ball":         "BALL",
    "cat":          "CAT",
    "class":        "CLASS",
    "different":    "DIFFERENT",
    "door":         "DOOR",
    "room":         "ROOM",
    "snow":         "SNOW",
    "tea":          "TEA",
    "teacher":      "TEACHER",
    "with":         "WITH",
    "coffee":       "COFFEE",
    "daughter":     "DAUGHTER",
    "police":       "POLICE",
    "remember":     "REMEMBER",
    "test":         "TEST",
    "banana":       "BANANA",
    "football":     "FOOTBALL",
    "game":         "GAME",
    "government":   "GOVERNMENT",
    "most":         "MOST",
    "none":         "NONE",
    "pencil":       "PENCIL",
    "plan":         "PLAN",
    "president":    "PRESIDENT",
    "student":      "STUDENT",
    "always":       "ALWAYS",
    "champion":     "CHAMPION",
    "cough":        "COUGH",
    "fine":         "FINE",
    "dark":         "DARK",
    "enjoy":        "ENJOY",
    "now":          "NOW",
    "pink":         "PINK",
    "basketball":   "BASKETBALL",
    "city":         "CITY",
    "decide":       "DECIDE",
    "medicine":     "MEDICINE",
    "apple":        "APPLE",
    "dance":        "DANCE",
    "doctor":       "DOCTOR",
    "kiss":         "KISS",
    "shirt":        "SHIRT",
    "tall":         "TALL",
    "wrong":        "WRONG",
    "accident":     "ACCIDENT",
    "blue":         "BLUE",
    "black":        "BLACK",
    "orange":       "ORANGE",
    "table":        "TABLE",
    "thanksgiving": "THANKSGIVING",
    "bed":          "BED",
    "fish":         "FISH",
    "graduate":     "GRADUATE",
    "hearing":      "HEARING",
    "deaf":         "DEAF",
    "year":         "YEAR",
    "clothes":      "CLOTHES",
    "candy":        "CANDY",
    "cousin":       "COUSIN",
    "chair":        "CHAIR",
    "problem":      "PROBLEM",
    "theory":       "THEORY",
    "south":        "SOUTH",
    "letter":       "LETTER",
    "visit":        "VISIT",
    "city":         "CITY",
    "bake":         "BAKE",
}

MAX_PER_SIGN = 400  # cap samples per sign to keep dataset balanced


def parse_args():
    p = argparse.ArgumentParser(description="Process WLASL-100 landmarks into dataset.csv")
    p.add_argument("--max-per-sign", type=int, default=MAX_PER_SIGN,
                   help=f"Max samples per sign class (default: {MAX_PER_SIGN})")
    p.add_argument("--include-all", action="store_true",
                   help="Import all 100 signs (not just the ones in SIGN_MAP)")
    p.add_argument("--overwrite", action="store_true",
                   help="Remove existing entries for these signs before importing")
    p.add_argument("--signs", nargs="*",
                   help="Only import these specific sign names (lowercase)")
    return p.parse_args()


def load_class_mapping() -> dict:
    """
    Load integer class_id → sign name mapping from top_100_classes.txt.
    Returns dict like {0: "book", 1: "drink", ...}
    """
    mapping = {}
    if CLASSES_TXT.exists():
        lines = CLASSES_TXT.read_text(encoding="utf-8").strip().split("\n")
        for i, line in enumerate(lines):
            sign = line.strip().lower()
            if sign:
                mapping[i]        = sign
                mapping[str(i)]   = sign  # also string keys
    return mapping


def flatten_hand(landmarks_21: list) -> list:
    """
    Convert list of 21 [x, y, z] triplets → flat list of 63 floats.
    Returns zeros if landmarks are missing/null.
    """
    if not landmarks_21 or len(landmarks_21) < 21:
        return [0.0] * 63
    flat = []
    for pt in landmarks_21[:21]:
        if pt is None or len(pt) < 3:
            flat.extend([0.0, 0.0, 0.0])
        else:
            x = float(pt[0]) if pt[0] is not None else 0.0
            y = float(pt[1]) if pt[1] is not None else 0.0
            z = float(pt[2]) if pt[2] is not None else 0.0
            flat.extend([x, y, z])
    return flat


def count_visible_hands_in_frame(frame_data: dict) -> int:
    """Count how many hands have valid (non-zero) landmarks in this frame."""
    count = 0
    for hand_key in ("left", "right"):
        hand = frame_data.get(hand_key, [])
        if hand and len(hand) >= 15:
            # Check if at least some landmarks are non-zero
            nonzero = sum(1 for pt in hand if pt and any(v and v != 0 for v in pt))
            if nonzero >= 10:
                count += 1
    return count


def best_frame_data(landmarks_dict: dict) -> tuple[list, list]:
    """
    Pick the best frame from a sign sequence.
    Strategy: take middle third, prefer frames with most hand landmarks visible.
    Returns (left_63, right_63).
    """
    # Sort frame indices numerically
    frame_keys = sorted(landmarks_dict.keys(), key=lambda k: int(k))
    if not frame_keys:
        return [0.0] * 63, [0.0] * 63

    # Middle third
    n = len(frame_keys)
    third = max(1, n // 3)
    mid_keys = frame_keys[third: 2 * third] or frame_keys

    best_key   = mid_keys[len(mid_keys) // 2]
    best_score = -1

    for k in mid_keys:
        fd = landmarks_dict[k]
        score = count_visible_hands_in_frame(fd)
        if score > best_score:
            best_score = score
            best_key   = k

    frame = landmarks_dict[best_key]
    left_slot  = flatten_hand(frame.get("left",  []))
    right_slot = flatten_hand(frame.get("right", []))
    return left_slot, right_slot


def process_json_file(json_path: Path, class_id_map: dict,
                      sign_filter: set, include_all: bool,
                      max_per_sign: int, writer, counts: dict):
    """
    Process one of the train/val/test JSON files.
    Appends rows to the CSV writer and updates counts dict.
    """
    print(f"  Loading {json_path.name} ({json_path.stat().st_size / 1e6:.0f} MB)...")
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Unwrap "root" key if present
    if "root" in data and isinstance(data["root"], dict):
        data = data["root"]

    added_this_file = 0

    for class_key, samples in data.items():
        # Resolve sign name
        if class_key in class_id_map:
            sign_name = class_id_map[class_key]
        else:
            # class_key might already be the sign name
            sign_name = str(class_key).lower().strip()

        # Determine our label
        if sign_name in SIGN_MAP:
            label = SIGN_MAP[sign_name]
        elif include_all:
            label = sign_name.upper().replace(" ", "_").replace("-", "_")
        else:
            continue

        # Filter by --signs if specified
        if sign_filter and sign_name not in sign_filter:
            continue

        # Cap per sign
        current = counts.get(label, 0)
        if current >= max_per_sign:
            continue

        if not isinstance(samples, list):
            samples = [samples]

        # Shuffle for variety
        import random
        samples_copy = samples[:]
        random.shuffle(samples_copy)

        for sample in samples_copy:
            if counts.get(label, 0) >= max_per_sign:
                break

            if not isinstance(sample, dict):
                continue

            landmarks_dict = sample.get("landmarks", {})
            if not landmarks_dict:
                continue

            left_slot, right_slot = best_frame_data(landmarks_dict)

            # Skip if no hands at all
            if all(v == 0.0 for v in left_slot) and all(v == 0.0 for v in right_slot):
                continue

            writer.writerow([label] + left_slot + right_slot)
            counts[label] = counts.get(label, 0) + 1
            added_this_file += 1

    print(f"    → Added {added_this_file} rows from {json_path.name}")
    return added_this_file


def main():
    args = parse_args()

    print(f"\n{'='*60}")
    print("  WLASL-100 Landmarks Processor — v1.0")
    print(f"{'='*60}")

    # ── Validate dataset exists ───────────────────────────────────────────────
    if not TRAIN_JSON.exists():
        print(f"""
[ERROR] Dataset not found at: {WLASL_DIR}

Please download the WLASL-300-landmarks dataset from Kaggle:

  1. pip install kaggle
  2. Place kaggle.json at C:\\Users\\<you>\\.kaggle\\kaggle.json
     (Get from: https://www.kaggle.com/settings > API > Create New Token)
  3. Run:
     kaggle datasets download -d chinhde/wlasl-300-landmarks -p data/wlasl_landmarks
  4. cd data/wlasl_landmarks && tar -xf wlasl-300-landmarks.zip
  5. cd ../.. && python ml/process_wlasl_landmarks.py

Dataset URL: https://www.kaggle.com/datasets/chinhde/wlasl-300-landmarks
""")
        sys.exit(1)

    # ── Load class ID mapping ─────────────────────────────────────────────────
    class_id_map = load_class_mapping()
    if class_id_map:
        print(f"[INFO] Loaded {len(class_id_map)//2} class names from top_100_classes.txt")
    else:
        print("[INFO] No top_100_classes.txt found — will use JSON keys as sign names")

    # ── Sign filter ───────────────────────────────────────────────────────────
    sign_filter = set(args.signs) if args.signs else set()
    if args.include_all:
        print(f"[INFO] Mode: import ALL 100 signs")
    elif sign_filter:
        print(f"[INFO] Mode: import only: {sign_filter}")
    else:
        print(f"[INFO] Mode: import {len(SIGN_MAP)} mapped signs")

    print(f"[INFO] Output : {OUTPUT_CSV}")
    print(f"[INFO] Max/sign: {args.max_per_sign}\n")

    # ── Optional: remove existing entries ─────────────────────────────────────
    if args.overwrite and OUTPUT_CSV.exists():
        labels_to_remove = set(SIGN_MAP.values()) if not args.include_all else None
        print(f"[OVERWRITE] Removing existing rows for mapped signs...")
        with open(OUTPUT_CSV, "r", newline="", encoding="utf-8") as f:
            existing = list(csv.DictReader(f))
        if labels_to_remove:
            kept = [r for r in existing if r.get("label", "") not in labels_to_remove]
        else:
            kept = []
        removed = len(existing) - len(kept)
        if kept:
            with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(existing[0].keys()))
                w.writeheader()
                w.writerows(kept)
        elif OUTPUT_CSV.exists():
            OUTPUT_CSV.unlink()
        print(f"[OVERWRITE] Removed {removed} old rows\n")

    # ── Process JSON files ────────────────────────────────────────────────────
    file_exists = OUTPUT_CSV.exists()
    counts      = {}   # label → total added so far
    total       = 0
    import random
    random.seed(42)

    json_files = [f for f in [TRAIN_JSON, VAL_JSON, TEST_JSON] if f.exists()]
    if not json_files:
        print(f"[ERROR] No JSON files found in {WLASL_DIR}")
        sys.exit(1)

    with open(OUTPUT_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(HEADER)

        for json_file in json_files:
            n = process_json_file(
                json_file, class_id_map, sign_filter,
                args.include_all, args.max_per_sign, writer, counts
            )
            total += n

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  Done! Added {total} samples to dataset.csv")
    print(f"\n  Per-sign breakdown:")
    for label, n in sorted(counts.items()):
        bar  = "█" * min(n // 10, 40)
        flag = " ← low" if n < 50 else ""
        print(f"    {label:20s}: {n:4d}  {bar}{flag}")

    missing = [s.upper() for s in SIGN_MAP if SIGN_MAP[s] not in counts]
    if missing:
        print(f"\n  Signs not found in dataset: {missing}")
        print(f"  → Collect these via webcam at /collect")

    print(f"\nNext step: python ml/train_model.py")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
