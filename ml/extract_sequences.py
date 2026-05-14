"""
ml/extract_sequences.py  v1.0
===============================
Extracts MediaPipe hand landmark SEQUENCES for LSTM-based gesture recognition.

Instead of single-frame landmarks (for Dense NN), this extracts temporal
sequences of 20 consecutive landmark frames from:

  1. WLASL videos  (word gestures)  -> sliding windows with overlap
  2. Static images  (A-Z letters)   -> repeated single frame with micro-noise

Output
------
  ml/sequences.npz
    X      : float32  (N, SEQ_LEN, 126)
    labels : str      (N,)

Usage
-----
    python ml/extract_sequences.py                  # Both videos + letters
    python ml/extract_sequences.py --videos-only    # WLASL videos only
    python ml/extract_sequences.py --letters-only   # Static letters only
    python ml/extract_sequences.py --seq-len 20     # Custom sequence length
"""

import argparse
import json
import sys
import time
import numpy as np
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT       = Path(__file__).parent.parent
SCRIPT_DIR = Path(__file__).parent
OUTPUT_NPZ = SCRIPT_DIR / "sequences.npz"
MODEL_FILE = ROOT / "backend" / "model" / "hand_landmarker.task"

# ── Dataset locations ──────────────────────────────────────────────────────────
LETTER_DIR = Path(r"E:\Jinesh\Dataset\asl_alphabet_train\asl_alphabet_train")
WLASL_DIR  = Path(r"E:\downloads\archive")
WLASL_JSON = WLASL_DIR / "WLASL_v0.3.json"
VIDEOS_DIR = WLASL_DIR / "videos"

# ── Defaults ───────────────────────────────────────────────────────────────────
SEQ_LEN           = 20     # frames per sequence (2 sec at 10fps)
STRIDE            = 10     # sliding window stride
FRAME_STEP        = 3      # sample every Nth video frame (30fps  -> 10fps)
MAX_SEQ_PER_VIDEO = 15     # cap sequences from one video
MAX_PER_LETTER    = 400    # max static-image sequences per letter
MIN_CONF          = 0.3    # MediaPipe detection confidence

LETTERS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

# ── Target WLASL signs ────────────────────────────────────────────────────────
TARGET_SIGN_MAP = {
    "hello": "HELLO", "yes": "YES", "no": "NO", "please": "PLEASE",
    "sorry": "SORRY", "thank you": "THANK_YOU", "thankyou": "THANK_YOU",
    "thank-you": "THANK_YOU", "help": "HELP", "good": "GOOD", "bad": "BAD",
    "want": "WANT", "water": "WATER", "food": "FOOD", "home": "HOME",
    "what": "WHAT", "where": "WHERE", "who": "WHO", "why": "WHY",
    "how": "HOW", "love": "LOVE", "name": "NAME", "more": "MORE",
    "understand": "UNDERSTAND", "finish": "DONE", "done": "DONE",
    "stop": "STOP", "go": "GO", "come": "COME", "wait": "WAIT",
    "know": "KNOW", "like": "LIKE", "eat": "EAT", "drink": "DRINK",
    "sleep": "SLEEP", "sick": "SICK", "happy": "HAPPY", "sad": "SAD",
    "hot": "HOT", "cold": "COLD", "big": "BIG", "small": "SMALL",
    "mom": "MOM", "dad": "DAD", "baby": "BABY", "friend": "FRIEND",
    "book": "BOOK", "car": "CAR", "school": "SCHOOL", "play": "PLAY",
    "time": "TIME", "dog": "DOG", "cat": "CAT", "bird": "BIRD",
    "ball": "BALL", "work": "WORK", "learn": "LEARN", "walk": "WALK",
    "day": "DAY", "new": "NEW", "now": "NOW", "need": "NEED",
    "have": "HAVE", "make": "MAKE", "think": "THINK", "see": "SEE",
    "give": "GIVE", "take": "TAKE", "buy": "BUY", "meet": "MEET",
    "wrong": "WRONG", "right": "RIGHT", "different": "DIFFERENT",
    "same": "SAME", "again": "AGAIN", "always": "ALWAYS",
    "never": "NEVER", "every": "EVERY",
}


def parse_args():
    p = argparse.ArgumentParser(description="Extract landmark sequences for LSTM")
    p.add_argument("--videos-only", action="store_true",
                   help="Only process WLASL videos (skip letter images)")
    p.add_argument("--letters-only", action="store_true",
                   help="Only process static letter images (skip videos)")
    p.add_argument("--seq-len", type=int, default=SEQ_LEN,
                   help=f"Frames per sequence (default: {SEQ_LEN})")
    p.add_argument("--stride", type=int, default=STRIDE,
                   help=f"Sliding window stride (default: {STRIDE})")
    p.add_argument("--frame-step", type=int, default=FRAME_STEP,
                   help=f"Sample every Nth video frame (default: {FRAME_STEP})")
    p.add_argument("--max-per-letter", type=int, default=MAX_PER_LETTER,
                   help=f"Max sequences per letter (default: {MAX_PER_LETTER})")
    p.add_argument("--signs", nargs="*",
                   help="Specific WLASL sign glosses to import")
    p.add_argument("--all-signs", action="store_true",
                   help="Import ALL WLASL signs (slow)")
    return p.parse_args()


# ── MediaPipe setup ───────────────────────────────────────────────────────────
def setup_mediapipe():
    """Initialize MediaPipe HandLandmarker (Tasks API)."""
    try:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision
    except ImportError:
        sys.exit("[ERROR] Run: pip install mediapipe")

    model_path = MODEL_FILE
    if not model_path.exists():
        alt = ROOT / "backend" / "hand_landmarker.task"
        if alt.exists():
            model_path = alt
        else:
            sys.exit(f"[ERROR] hand_landmarker.task not found at {MODEL_FILE}\n"
                     "Run the backend once to auto-download it.")

    base_opts = mp_python.BaseOptions(model_asset_path=str(model_path))
    options = mp_vision.HandLandmarkerOptions(
        base_options=base_opts,
        running_mode=mp_vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=MIN_CONF,
        min_hand_presence_confidence=MIN_CONF,
        min_tracking_confidence=MIN_CONF,
    )
    detector = mp_vision.HandLandmarker.create_from_options(options)
    print(f"[INIT] MediaPipe HandLandmarker ready ({model_path.name})")
    return detector, mp


def extract_frame_landmarks(detector, mp_mod, frame_bgr):
    """
    Extract 126-float landmarks from one BGR frame.
    Returns (left_63 + right_63) list or None.
    """
    import cv2
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    mp_img = mp_mod.Image(image_format=mp_mod.ImageFormat.SRGB, data=rgb)
    result = detector.detect(mp_img)

    if not result.hand_landmarks:
        return None

    left_slot  = [0.0] * 63
    right_slot = [0.0] * 63

    flat = [c for lm in result.hand_landmarks[0] for c in (lm.x, lm.y, lm.z)]
    left_slot = flat

    if len(result.hand_landmarks) > 1:
        flat2 = [c for lm in result.hand_landmarks[1] for c in (lm.x, lm.y, lm.z)]
        right_slot = flat2

    return left_slot + right_slot


def extract_image_landmarks(detector, mp_mod, image_path):
    """Extract 126-float landmarks from a static image file."""
    import cv2
    img_bgr = cv2.imread(str(image_path))
    if img_bgr is None:
        return None
    return extract_frame_landmarks(detector, mp_mod, img_bgr)


# ── Video sequence extraction ─────────────────────────────────────────────────
def extract_video_sequences(video_path, detector, mp_mod, seq_len, stride,
                            frame_step, max_seqs):
    """
    Extract landmark frame sequences from a single video.

    Returns list of numpy arrays, each shape (seq_len, 126).
    """
    import cv2
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []

    # Step 1: Extract all landmark frames from the video
    all_frames = []
    frame_n = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_n += 1
        if frame_n % frame_step != 0:
            continue
        lm = extract_frame_landmarks(detector, mp_mod, frame)
        if lm is not None:
            all_frames.append(lm)
    cap.release()

    if len(all_frames) == 0:
        return []

    # Step 2: Pad short videos by repeating last frame
    while len(all_frames) < seq_len:
        all_frames.append(all_frames[-1])

    # Step 3: Create sliding window sequences
    sequences = []
    for start in range(0, len(all_frames) - seq_len + 1, stride):
        if len(sequences) >= max_seqs:
            break
        seq = np.array(all_frames[start:start + seq_len], dtype=np.float32)
        sequences.append(seq)

    return sequences


# ── Static letter  -> sequence ──────────────────────────────────────────────────
def image_to_sequence(landmarks_126, seq_len):
    """
    Convert a single static landmark frame into a sequence by repeating it
    seq_len times with micro-noise to simulate natural hand tremor.
    """
    base = np.array(landmarks_126, dtype=np.float32)  # (126,)
    seq = np.tile(base, (seq_len, 1))  # (seq_len, 126)

    # Add tiny Gaussian noise to simulate hand tremor (excluding zeros = absent hand)
    mask = seq != 0.0
    noise = np.random.normal(0, 0.003, seq.shape)
    seq = seq + noise * mask

    return seq


# ── WLASL index loader ────────────────────────────────────────────────────────
def load_wlasl_index(sign_filter, all_signs):
    """Parse WLASL_v0.3.json  -> {label: [video_id, ...]}."""
    if not WLASL_JSON.exists():
        print(f"[WARN] WLASL metadata not found: {WLASL_JSON}")
        return {}

    print(f"[INFO] Loading WLASL metadata...")
    with open(WLASL_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)

    index = {}
    for entry in data:
        gloss = entry.get("gloss", "").lower().strip()
        if all_signs:
            label = gloss.upper().replace(" ", "_").replace("-", "_")
        elif gloss in TARGET_SIGN_MAP:
            label = TARGET_SIGN_MAP[gloss]
        elif sign_filter and gloss in sign_filter:
            label = gloss.upper().replace(" ", "_").replace("-", "_")
        else:
            continue

        video_ids = [str(inst.get("video_id", ""))
                     for inst in entry.get("instances", []) if inst.get("video_id")]
        if video_ids:
            index.setdefault(label, []).extend(video_ids)

    print(f"[INFO] Found {len(index)} target signs in WLASL metadata")
    return index


def find_video_file(video_id):
    """Find video file by ID."""
    for ext in (".mp4", ".webm", ".avi", ".mov"):
        p = VIDEOS_DIR / f"{video_id}{ext}"
        if p.exists():
            return p
    return None


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    args = parse_args()
    seq_len = args.seq_len

    print(f"\n{'='*60}")
    print(f"  Landmark Sequence Extractor  -- v1.0")
    print(f"{'='*60}")
    print(f"  Sequence length : {seq_len} frames ({seq_len/10:.1f}s at 10fps)")
    print(f"  Stride          : {args.stride}")
    print(f"  Output          : {OUTPUT_NPZ}")
    print()

    detector, mp_mod = setup_mediapipe()

    all_sequences = []  # list of (seq_len, 126) arrays
    all_labels    = []  # list of label strings
    summary       = {}
    t0 = time.time()

    # ── Part 1: WLASL Videos ──────────────────────────────────────────────────
    if not args.letters_only:
        if not VIDEOS_DIR.exists():
            print("[WARN] WLASL videos directory not found  -- skipping video extraction")
        else:
            sign_filter = set(args.signs) if args.signs else set()
            sign_index = load_wlasl_index(sign_filter, args.all_signs)

            if sign_index:
                print(f"\n[VIDEO] Processing {len(sign_index)} word signs from WLASL...\n")
                signs_list = sorted(sign_index.keys())

                for idx, label in enumerate(signs_list, 1):
                    video_ids = sign_index[label]
                    collected = 0

                    print(f"  [{idx:3d}/{len(signs_list)}] {label:20s}", end="", flush=True)

                    for vid_id in video_ids:
                        video_path = find_video_file(vid_id)
                        if video_path is None:
                            continue

                        seqs = extract_video_sequences(
                            video_path, detector, mp_mod,
                            seq_len=seq_len,
                            stride=args.stride,
                            frame_step=args.frame_step,
                            max_seqs=MAX_SEQ_PER_VIDEO,
                        )

                        for seq in seqs:
                            all_sequences.append(seq)
                            all_labels.append(label)
                            collected += 1

                    summary[label] = collected
                    flag = " OK" if collected >= 20 else " [low]"
                    print(f" {collected:4d} sequences{flag}")

    # ── Part 2: Static Letter Images ──────────────────────────────────────────
    if not args.videos_only:
        if not LETTER_DIR.exists():
            print(f"[WARN] Letter dataset not found at {LETTER_DIR}  -- skipping")
        else:
            print(f"\n[LETTERS] Processing A-Z static signs...\n")

            for letter in LETTERS:
                letter_dir = LETTER_DIR / letter
                if not letter_dir.exists():
                    print(f"  [{letter}] SKIP - folder missing")
                    summary[letter] = 0
                    continue

                images = [p for p in letter_dir.glob("*")
                          if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")]
                np.random.shuffle(images)
                images = images[:args.max_per_letter]

                detected = 0
                for img_path in images:
                    lm = extract_image_landmarks(detector, mp_mod, img_path)
                    if lm is None:
                        continue

                    seq = image_to_sequence(lm, seq_len)
                    all_sequences.append(seq)
                    all_labels.append(letter)
                    detected += 1

                summary[letter] = summary.get(letter, 0) + detected
                print(f"  [{letter}]  {detected:4d} sequences")

    # ── Save ──────────────────────────────────────────────────────────────────
    if not all_sequences:
        print("\n[ERROR] No sequences extracted! Check your dataset paths.")
        sys.exit(1)

    X = np.array(all_sequences, dtype=np.float32)       # (N, seq_len, 126)
    labels = np.array(all_labels, dtype=object)          # (N,)

    np.savez_compressed(str(OUTPUT_NPZ), X=X, labels=labels)

    elapsed = time.time() - t0
    print(f"\n{'='*60}")
    print(f"  Done in {elapsed/60:.1f} min")
    print(f"  Total sequences : {len(X)}")
    print(f"  Shape           : {X.shape}")
    print(f"  Unique labels   : {len(set(all_labels))}")
    print(f"  Saved to        : {OUTPUT_NPZ}")

    low = [f"{l}({n})" for l, n in summary.items() if 0 < n < 20]
    missing = [l for l, n in summary.items() if n == 0]
    if low:     print(f"  Low sequences : {', '.join(low)}")
    if missing: print(f"  Missing       : {', '.join(missing)}")

    print(f"\n  Next: python ml/train_model.py --mode lstm")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
