"""
ml/process_wlasl_videos.py  v1.0
==================================
Processes the WLASL video dataset into our dataset.csv format by
extracting MediaPipe hand landmarks from video frames.

DATASET:
  Name : WLASL (World Level American Sign Language) Video
  URL  : https://www.kaggle.com/datasets/risangbaskoro/wlasl-processed
  Size : ~5.4 GB
  Signs: 2,000 ASL words including hello, yes, no, please, sorry, thank-you, etc.

HOW TO DOWNLOAD:
  1. pip install kaggle
  2. Place kaggle.json at C:\\Users\\<you>\\.kaggle\\kaggle.json
     (Get from: https://www.kaggle.com/settings > API > Create New Token)
  3. Run:
     kaggle datasets download -d risangbaskoro/wlasl-processed -p data/wlasl_videos
  4. Unzip:
     cd data/wlasl_videos && tar -xf wlasl-processed.zip && cd ../..
  5. Run this script:
     python ml/process_wlasl_videos.py

STRATEGY:
  Each sign has ~6 videos. We sample every Nth frame from each video
  and run MediaPipe to extract hand landmarks. This gives 100–300+
  samples per sign — enough for good training.

  Target signs (the 24 words in our app + more):
    hello, yes, no, please, sorry, thank-you, help, good, bad, want,
    water, food, home, what, where, who, why, how, love, name, more,
    understand, done/finish + everything in WLASL

Usage:
    # Import just the words our app uses (fast ~10 min):
    python ml/process_wlasl_videos.py

    # Import ALL 2000 signs (slow, hours):
    python ml/process_wlasl_videos.py --all-signs

    # Import specific signs only:
    python ml/process_wlasl_videos.py --signs hello yes no please sorry

    # Set max samples per sign (default 300):
    python ml/process_wlasl_videos.py --max-per-sign 400
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT       = Path(__file__).parent.parent
OUTPUT_CSV = Path(__file__).parent / "dataset.csv"
MODEL_FILE = ROOT / "backend" / "model" / "hand_landmarker.task"

# ── Dataset location ───────────────────────────────────────────────────────────
# The WLASL dataset lives at E:\downloads\archive
WLASL_DIR  = Path(r"E:\downloads\archive")

# JSON metadata file (maps video IDs to sign names)
WLASL_JSON = WLASL_DIR / "WLASL_v0.3.json"
VIDEOS_DIR = WLASL_DIR / "videos"

# ── Target signs — the words our app supports ──────────────────────────────────
# Maps WLASL gloss (lowercase) → our dataset label (UPPER_SNAKE)
TARGET_SIGN_MAP = {
    "hello":        "HELLO",
    "yes":          "YES",
    "no":           "NO",
    "please":       "PLEASE",
    "sorry":        "SORRY",
    "thank you":    "THANK_YOU",
    "thankyou":     "THANK_YOU",
    "thank-you":    "THANK_YOU",
    "help":         "HELP",
    "good":         "GOOD",
    "bad":          "BAD",
    "want":         "WANT",
    "water":        "WATER",
    "food":         "FOOD",
    "home":         "HOME",
    "what":         "WHAT",
    "where":        "WHERE",
    "who":          "WHO",
    "why":          "WHY",
    "how":          "HOW",
    "love":         "LOVE",
    "name":         "NAME",
    "more":         "MORE",
    "understand":   "UNDERSTAND",
    "finish":       "DONE",
    "done":         "DONE",
    "stop":         "STOP",
    "go":           "GO",
    "come":         "COME",
    "wait":         "WAIT",
    "know":         "KNOW",
    "like":         "LIKE",
    "eat":          "EAT",
    "drink":        "DRINK",
    "sleep":        "SLEEP",
    "sick":         "SICK",
    "happy":        "HAPPY",
    "sad":          "SAD",
    "hot":          "HOT",
    "cold":         "COLD",
    "big":          "BIG",
    "small":        "SMALL",
    "mom":          "MOM",
    "dad":          "DAD",
    "baby":         "BABY",
    "friend":       "FRIEND",
    "book":         "BOOK",
    "car":          "CAR",
    "school":       "SCHOOL",
    "play":         "PLAY",
    "time":         "TIME",
    "dog":          "DOG",
    "cat":          "CAT",
    "bird":         "BIRD",
    "ball":         "BALL",
    "work":         "WORK",
    "learn":        "LEARN",
    "walk":         "WALK",
    "day":          "DAY",
    "new":          "NEW",
    "now":          "NOW",
    "need":         "NEED",
    "have":         "HAVE",
    "make":         "MAKE",
    "think":        "THINK",
    "see":          "SEE",
    "give":         "GIVE",
    "take":         "TAKE",
    "buy":          "BUY",
    "meet":         "MEET",
    "wrong":        "WRONG",
    "right":        "RIGHT",
    "different":    "DIFFERENT",
    "same":         "SAME",
    "again":        "AGAIN",
    "always":       "ALWAYS",
    "never":        "NEVER",
    "every":        "EVERY",
}

# ── CSV header ─────────────────────────────────────────────────────────────────
HEADER = (
    ["label"]
    + [f"L{ax}_{i}" for i in range(21) for ax in ("x", "y", "z")]
    + [f"R{ax}_{i}" for i in range(21) for ax in ("x", "y", "z")]
)

MAX_PER_SIGN  = 300   # target samples per sign
FRAME_STEP    = 3     # sample every Nth frame (3 = ~10fps from 30fps video)
MIN_CONF      = 0.3   # MediaPipe detection confidence


def parse_args():
    p = argparse.ArgumentParser(description="Process WLASL videos into dataset.csv")
    p.add_argument("--signs", nargs="*",
                   help="Specific sign glosses to import (lowercase, e.g.: hello yes no)")
    p.add_argument("--all-signs", action="store_true",
                   help="Import ALL 2000 signs (very slow)")
    p.add_argument("--max-per-sign", type=int, default=MAX_PER_SIGN,
                   help=f"Target samples per sign (default: {MAX_PER_SIGN})")
    p.add_argument("--frame-step", type=int, default=FRAME_STEP,
                   help=f"Sample every Nth frame (default: {FRAME_STEP})")
    p.add_argument("--overwrite", action="store_true",
                   help="Remove existing entries for target signs before importing")
    return p.parse_args()


def setup_mediapipe():
    """Initialize MediaPipe HandLandmarker."""
    try:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision
    except ImportError:
        sys.exit("[ERROR] Run: pip install mediapipe")

    if not MODEL_FILE.exists():
        alt = ROOT / "backend" / "hand_landmarker.task"
        if alt.exists():
            model_path = alt
        else:
            sys.exit(f"[ERROR] hand_landmarker.task not found at {MODEL_FILE}\n"
                     "Run the backend once to auto-download it.")
    else:
        model_path = MODEL_FILE

    base_opts = mp_python.BaseOptions(model_asset_path=str(model_path))
    options   = mp_vision.HandLandmarkerOptions(
        base_options=base_opts,
        running_mode=mp_vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=MIN_CONF,
        min_hand_presence_confidence=MIN_CONF,
        min_tracking_confidence=MIN_CONF,
    )
    detector = mp_vision.HandLandmarker.create_from_options(options)
    print(f"[INIT] MediaPipe HandLandmarker ready (model: {model_path.name})")
    return detector, mp


def extract_from_frame(detector, mp, frame_bgr):
    """
    Run MediaPipe on one BGR frame.
    Returns (left_63, right_63) or None if no hand detected.
    """
    import cv2
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect(mp_img)

    if not result.hand_landmarks:
        return None

    left_slot  = [0.0] * 63
    right_slot = [0.0] * 63

    # Always put first detected hand in left_slot (matches training consistency)
    flat = [coord for lm in result.hand_landmarks[0] for coord in (lm.x, lm.y, lm.z)]
    left_slot = flat

    if len(result.hand_landmarks) > 1:
        flat2 = [coord for lm in result.hand_landmarks[1] for coord in (lm.x, lm.y, lm.z)]
        right_slot = flat2

    return left_slot, right_slot


def process_video(video_path: Path, detector, mp, max_samples: int, frame_step: int):
    """
    Extract hand landmarks from a video file.
    Returns list of (left_63, right_63) tuples, up to max_samples.
    """
    try:
        import cv2
    except ImportError:
        sys.exit("[ERROR] Run: pip install opencv-python")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []

    samples  = []
    frame_n  = 0

    while len(samples) < max_samples:
        ret, frame = cap.read()
        if not ret:
            break

        frame_n += 1
        if frame_n % frame_step != 0:
            continue

        result = extract_from_frame(detector, mp, frame)
        if result is not None:
            samples.append(result)

    cap.release()
    return samples


def load_wlasl_index(json_path: Path, sign_filter: set, all_signs: bool) -> dict:
    """
    Parse WLASL_v0.3.json and return:
      { label: [video_id, ...], ... }
    """
    print(f"[INFO] Loading WLASL metadata from {json_path.name} ...")
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    index = {}  # label → list of video IDs

    for entry in data:
        gloss = entry.get("gloss", "").lower().strip()

        # Determine label
        if all_signs:
            label = gloss.upper().replace(" ", "_").replace("-", "_")
        elif gloss in TARGET_SIGN_MAP:
            label = TARGET_SIGN_MAP[gloss]
        elif sign_filter and gloss in sign_filter:
            label = gloss.upper().replace(" ", "_").replace("-", "_")
        else:
            continue

        # Collect video IDs for this sign
        video_ids = []
        for instance in entry.get("instances", []):
            vid_id = instance.get("video_id", "")
            if vid_id:
                video_ids.append(str(vid_id))

        if video_ids:
            if label not in index:
                index[label] = []
            index[label].extend(video_ids)

    print(f"[INFO] Found {len(index)} target signs in metadata")
    return index


def find_video_file(video_id: str) -> Path | None:
    """Find the video file for a given ID (tries .mp4, .webm)."""
    for ext in (".mp4", ".webm", ".avi", ".mov"):
        p = VIDEOS_DIR / f"{video_id}{ext}"
        if p.exists():
            return p
    return None


def main():
    args = parse_args()

    print(f"\n{'='*60}")
    print("  WLASL Video Processor — v1.0")
    print(f"{'='*60}")

    # ── Validate ──────────────────────────────────────────────────────────────
    if not WLASL_JSON.exists():
        print(f"""
[ERROR] Dataset not found at: {WLASL_DIR}

Expected WLASL_v0.3.json at: {WLASL_JSON}
Expected videos folder at:  {VIDEOS_DIR}

Make sure E:\\downloads\\archive contains:
  - WLASL_v0.3.json
  - videos/  (folder of .mp4 files)
""")
        sys.exit(1)

    if not VIDEOS_DIR.exists():
        sys.exit(f"[ERROR] Videos folder not found: {VIDEOS_DIR}\n"
                 f"Make sure {WLASL_DIR} contains a 'videos' subfolder.")

    # ── Setup ─────────────────────────────────────────────────────────────────
    detector, mp = setup_mediapipe()

    sign_filter = set(args.signs) if args.signs else set()
    if args.all_signs:
        print("[INFO] Mode: ALL signs")
    elif sign_filter:
        print(f"[INFO] Mode: specific signs: {sign_filter}")
    else:
        print(f"[INFO] Mode: {len(TARGET_SIGN_MAP)} target word signs")

    print(f"[INFO] Max per sign : {args.max_per_sign}")
    print(f"[INFO] Frame step   : every {args.frame_step} frames")
    print(f"[INFO] Output       : {OUTPUT_CSV}\n")

    # ── Load sign → video ID index ────────────────────────────────────────────
    sign_index = load_wlasl_index(WLASL_JSON, sign_filter, args.all_signs)

    if not sign_index:
        print("[ERROR] No matching signs found. Check --signs argument or dataset structure.")
        sys.exit(1)

    # ── Optional overwrite ────────────────────────────────────────────────────
    if args.overwrite and OUTPUT_CSV.exists():
        labels_to_remove = set(sign_index.keys())
        print(f"[OVERWRITE] Removing existing rows for {len(labels_to_remove)} signs...")
        with open(OUTPUT_CSV, "r", newline="", encoding="utf-8") as f:
            existing = list(csv.DictReader(f))
        kept    = [r for r in existing if r.get("label", "") not in labels_to_remove]
        removed = len(existing) - len(kept)
        if kept:
            with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(existing[0].keys()))
                w.writeheader()
                w.writerows(kept)
        elif OUTPUT_CSV.exists():
            OUTPUT_CSV.unlink()
        print(f"[OVERWRITE] Removed {removed} old rows\n")

    # ── Process videos ────────────────────────────────────────────────────────
    file_exists = OUTPUT_CSV.exists()
    counts      = {}
    total       = 0
    t0          = time.time()

    with open(OUTPUT_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(HEADER)

        signs_list = sorted(sign_index.keys())
        for idx, label in enumerate(signs_list, 1):
            video_ids = sign_index[label]
            collected = 0
            videos_tried = 0

            print(f"  [{idx:3d}/{len(signs_list)}] {label:20s}", end="", flush=True)

            for vid_id in video_ids:
                if collected >= args.max_per_sign:
                    break

                video_path = find_video_file(vid_id)
                if video_path is None:
                    continue

                videos_tried += 1
                remaining = args.max_per_sign - collected
                samples = process_video(
                    video_path, detector, mp,
                    max_samples=remaining,
                    frame_step=args.frame_step,
                )

                for left_slot, right_slot in samples:
                    writer.writerow([label] + left_slot + right_slot)
                    collected += 1

            counts[label] = collected
            total        += collected
            flag = " ✓" if collected >= 100 else " ← low"
            print(f" {collected:4d} samples  ({videos_tried} videos){flag}")

    # ── Summary ───────────────────────────────────────────────────────────────
    elapsed = time.time() - t0
    print(f"\n{'='*60}")
    print(f"  Done in {elapsed/60:.1f} min | Total added: {total}")

    low     = [f"{l}({n})" for l, n in counts.items() if 0 < n < 50]
    missing = [l for l, n in counts.items() if n == 0]
    if low:     print(f"  Low samples : {', '.join(low)}")
    if missing:
        print(f"  Missing (no video found): {', '.join(missing)}")
        print(f"  → Collect these via webcam at /collect")

    print(f"\nNext: python ml/train_model.py")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
