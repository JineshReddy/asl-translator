"""
ml/process_asl_signs.py  v1.0
==============================
Processes the Google "Isolated Sign Language Recognition" Kaggle dataset
and extracts hand landmarks into our dataset.csv format.

WHY THIS DATASET:
  - Pre-extracted MediaPipe Holistic landmarks (no video processing needed)
  - 250 common ASL signs including hello, yes, no, please, sorry, thank-you, etc.
  - ~67,000 sequences across ~21,000 samples (multiple signers)
  - Free to download from Kaggle (requires kaggle account)

HOW TO GET THE DATASET:
  Option A — Kaggle CLI (recommended):
    1. pip install kaggle
    2. Place your kaggle.json API key at %USERPROFILE%\.kaggle\kaggle.json
       (Get it from: https://www.kaggle.com/settings > API > Create New Token)
    3. Run:
       kaggle competitions download -c asl-signs -p data/asl_signs
       cd data/asl_signs && tar -xf asl-signs.zip

  Option B — Manual download:
    1. Go to: https://www.kaggle.com/competitions/asl-signs/data
    2. Download: train.csv, sign_to_prediction_index_map.json, train_landmark_files.zip
    3. Extract train_landmark_files/ into: data/asl_signs/

  Expected folder layout:
    data/
      asl_signs/
        train.csv
        sign_to_prediction_index_map.json
        train_landmark_files/
          <participant_id>/
            <sequence_id>.parquet
            ...

OUTPUT:
  Appends to ml/dataset.csv  (same format as process_dataset.py output)
  Labels are uppercased sign names: HELLO, YES, NO, THANK_YOU, etc.

STRATEGY:
  Each parquet file = one video = one sign sequence.
  We extract the BEST frame (most hand landmarks present, mid-sequence)
  and convert left/right hand landmarks (21 pts × 3 coords = 63 floats each)
  into the same 126-float format our model uses.

Usage:
    python ml/process_asl_signs.py

  Optionally specify which signs to import:
    python ml/process_asl_signs.py --signs hello yes no please sorry thank-you help good bad
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT        = Path(__file__).parent.parent
DATASET_DIR = ROOT / "data" / "asl_signs"
TRAIN_CSV   = DATASET_DIR / "train.csv"
SIGNS_JSON  = DATASET_DIR / "sign_to_prediction_index_map.json"
LANDMARKS_DIR = DATASET_DIR / "train_landmark_files"
OUTPUT_CSV  = Path(__file__).parent / "dataset.csv"

# ── The 24 word signs we want (maps Kaggle sign name → our label) ────────────
# Kaggle uses lowercase with hyphens; we store as UPPER_SNAKE in dataset.csv.
DEFAULT_SIGN_MAP = {
    "hello":       "HELLO",
    "thankyou":    "THANK_YOU",
    "thank-you":   "THANK_YOU",
    "please":      "PLEASE",
    "sorry":       "SORRY",
    "yes":         "YES",
    "no":          "NO",
    "help":        "HELP",
    "good":        "GOOD",
    "bad":         "BAD",
    "love":        "LOVE",
    "name":        "NAME",
    "water":       "WATER",
    "food":        "FOOD",
    "friend":      "FRIEND",
    "home":        "HOME",
    "what":        "WHAT",
    "where":       "WHERE",
    "who":         "WHO",
    "why":         "WHY",
    "how":         "HOW",
    "want":        "WANT",
    "finished":    "DONE",
    "done":        "DONE",
    "more":        "MORE",
    "understand":  "UNDERSTAND",
    # bonus useful signs that are in the Kaggle 250
    "stop":        "STOP",
    "go":          "GO",
    "come":        "COME",
    "wait":        "WAIT",
    "know":        "KNOW",
    "like":        "LIKE",
    "eat":         "EAT",
    "drink":       "DRINK",
    "sleep":       "SLEEP",
    "sick":        "SICK",
    "happy":       "HAPPY",
    "sad":         "SAD",
    "hot":         "HOT",
    "cold":        "COLD",
    "big":         "BIG",
    "small":       "SMALL",
    "mom":         "MOM",
    "dad":         "DAD",
    "baby":        "BABY",
    "book":        "BOOK",
    "car":         "CAR",
    "school":      "SCHOOL",
    "play":        "PLAY",
    "time":        "TIME",
    "dog":         "DOG",
    "cat":         "CAT",
    "bird":        "BIRD",
    "ball":        "BALL",
    "allgone":     "ALL_GONE",
    "all-gone":    "ALL_GONE",
}

# ── CSV header (matches process_dataset.py) ────────────────────────────────────
HEADER = (
    ["label"]
    + [f"L{ax}_{i}" for i in range(21) for ax in ("x", "y", "z")]
    + [f"R{ax}_{i}" for i in range(21) for ax in ("x", "y", "z")]
)

MAX_PER_SIGN = 500   # max samples to import per sign (avoids huge imbalance)


def parse_args():
    p = argparse.ArgumentParser(description="Process Kaggle ASL Signs dataset")
    p.add_argument(
        "--signs", nargs="*",
        help="Which Kaggle sign names to import (default: all in DEFAULT_SIGN_MAP). "
             "Example: --signs hello yes no please",
    )
    p.add_argument(
        "--dataset-dir", default=str(DATASET_DIR),
        help=f"Path to asl_signs folder (default: {DATASET_DIR})"
    )
    p.add_argument(
        "--max-per-sign", type=int, default=MAX_PER_SIGN,
        help=f"Max samples per sign class (default: {MAX_PER_SIGN})"
    )
    p.add_argument(
        "--overwrite", action="store_true",
        help="Wipe existing dataset.csv entries for these signs before importing"
    )
    return p.parse_args()


def extract_hand_landmarks(df_parquet, frame_idx: int) -> tuple[list, list]:
    """
    Extract left and right hand landmarks from one frame of a parquet file.
    Returns (left_63, right_63) — filled with 0.0 if hand not visible.
    """
    frame_data = df_parquet[df_parquet["frame"] == frame_idx]

    left_slot  = [0.0] * 63
    right_slot = [0.0] * 63

    for hand_type, slot in [("left_hand", left_slot), ("right_hand", right_slot)]:
        hand_rows = frame_data[frame_data["type"] == hand_type].sort_values("landmark_index")
        if len(hand_rows) < 21:
            continue  # hand not visible in this frame

        coords = []
        for _, row in hand_rows.iterrows():
            x = float(row["x"]) if not (hasattr(row["x"], "__float__") and np.isnan(row["x"])) else 0.0
            y = float(row["y"]) if not (hasattr(row["y"], "__float__") and np.isnan(row["y"])) else 0.0
            z = float(row["z"]) if not (hasattr(row["z"], "__float__") and np.isnan(row["z"])) else 0.0
            coords.extend([x, y, z])

        if len(coords) == 63:
            for i, v in enumerate(coords):
                slot[i] = v

    return left_slot, right_slot


def count_visible_hands(df_parquet, frame_idx: int) -> int:
    """Count how many hands are visible in a given frame."""
    frame_data = df_parquet[df_parquet["frame"] == frame_idx]
    count = 0
    for hand_type in ["left_hand", "right_hand"]:
        hand_rows = frame_data[frame_data["type"] == hand_type]
        # Check if non-null landmarks present
        valid = hand_rows.dropna(subset=["x", "y", "z"])
        if len(valid) >= 15:  # at least 15 of 21 landmarks visible
            count += 1
    return count


def best_frame(df_parquet) -> int:
    """
    Choose the best frame to sample from a sign sequence.
    Strategy: find the middle third of the sequence where the sign is most
    stable, then pick the frame with most hand landmarks present.
    """
    frames = sorted(df_parquet["frame"].unique())
    if len(frames) == 0:
        return 0

    # Restrict to middle third (avoid transition frames at start/end)
    third = max(1, len(frames) // 3)
    mid_frames = frames[third: 2 * third] or frames

    best_f   = mid_frames[len(mid_frames) // 2]
    best_n   = -1
    for f in mid_frames:
        n = count_visible_hands(df_parquet, f)
        if n > best_n:
            best_n = n
            best_f = f

    return best_f


def main():
    args = parse_args()
    data_dir = Path(args.dataset_dir)
    train_csv_path  = data_dir / "train.csv"
    landmarks_path  = data_dir / "train_landmark_files"

    # ── Validate dataset exists ───────────────────────────────────────────────
    if not train_csv_path.exists():
        print(f"""
[ERROR] Dataset not found at: {train_csv_path}

Please download the Kaggle ASL Signs dataset first:

  Option A (Kaggle CLI):
    pip install kaggle
    kaggle competitions download -c asl-signs -p {data_dir}
    # then unzip asl-signs.zip into {data_dir}

  Option B (Manual):
    1. Go to: https://www.kaggle.com/competitions/asl-signs/data
    2. Click "Download All"
    3. Extract into: {data_dir}/
    
  Expected structure:
    {data_dir}/train.csv
    {data_dir}/train_landmark_files/<participant_id>/<sequence_id>.parquet
""")
        sys.exit(1)

    # ── Import pandas (needed for parquet) ────────────────────────────────────
    try:
        import pandas as pd
    except ImportError:
        sys.exit("[ERROR] Run: pip install pandas pyarrow")

    # ── Build the sign filter ─────────────────────────────────────────────────
    if args.signs:
        sign_map = {s.lower(): DEFAULT_SIGN_MAP.get(s.lower(), s.upper())
                    for s in args.signs}
    else:
        sign_map = DEFAULT_SIGN_MAP

    print(f"\n{'='*60}")
    print("  ASL Signs Dataset Processor — v1.0")
    print(f"{'='*60}")
    print(f"[INFO] Dataset   : {data_dir}")
    print(f"[INFO] Output    : {OUTPUT_CSV}")
    print(f"[INFO] Target signs ({len(sign_map)}): {sorted(sign_map.keys())}")
    print(f"[INFO] Max per sign : {args.max_per_sign}\n")

    # ── Load train.csv ────────────────────────────────────────────────────────
    print("[INFO] Loading train.csv ...")
    train_df = pd.read_csv(train_csv_path)
    print(f"[INFO] Total sequences in dataset: {len(train_df)}")
    print(f"[INFO] Available signs: {train_df['sign'].nunique()}")

    # Filter to requested signs
    train_df["sign_lower"] = train_df["sign"].str.lower()
    filtered = train_df[train_df["sign_lower"].isin(sign_map.keys())]
    print(f"[INFO] Matched sequences: {len(filtered)}")

    if len(filtered) == 0:
        print("\n[WARN] No matching signs found. Showing available sign names:")
        available = sorted(train_df["sign"].unique().tolist())
        for s in available:
            print(f"  {s}")
        sys.exit(1)

    print()

    # ── Optional: remove existing entries for these signs ─────────────────────
    if args.overwrite and OUTPUT_CSV.exists():
        labels_to_remove = set(sign_map.values())
        print(f"[OVERWRITE] Removing existing rows for: {labels_to_remove}")
        with open(OUTPUT_CSV, "r", newline="", encoding="utf-8") as f:
            existing = list(csv.DictReader(f))
        kept    = [r for r in existing if r.get("label", "") not in labels_to_remove]
        removed = len(existing) - len(kept)
        if kept:
            with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=existing[0].keys())
                writer.writeheader()
                writer.writerows(kept)
        else:
            OUTPUT_CSV.unlink()
        print(f"[OVERWRITE] Removed {removed} old rows\n")

    # ── Process each sign ─────────────────────────────────────────────────────
    file_exists = OUTPUT_CSV.exists()
    total_added = 0
    summary     = {}

    with open(OUTPUT_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(HEADER)

        for kaggle_sign, label in sign_map.items():
            sign_rows = filtered[filtered["sign_lower"] == kaggle_sign]
            if len(sign_rows) == 0:
                print(f"  [{label:15s}] SKIP — '{kaggle_sign}' not in dataset")
                continue

            # Shuffle for variety, cap at max_per_sign
            sign_rows = sign_rows.sample(frac=1, random_state=42).reset_index(drop=True)
            sign_rows = sign_rows.head(args.max_per_sign)

            added   = 0
            skipped = 0

            for _, seq_row in sign_rows.iterrows():
                participant_id = seq_row["participant_id"]
                sequence_id    = seq_row["sequence_id"]
                parquet_path   = landmarks_path / str(participant_id) / f"{sequence_id}.parquet"

                if not parquet_path.exists():
                    skipped += 1
                    continue

                try:
                    df_seq = pd.read_parquet(parquet_path)
                except Exception as e:
                    skipped += 1
                    continue

                frame_idx = best_frame(df_seq)
                left_slot, right_slot = extract_hand_landmarks(df_seq, frame_idx)

                # Skip if no hands detected at all
                if all(v == 0.0 for v in left_slot) and all(v == 0.0 for v in right_slot):
                    skipped += 1
                    continue

                writer.writerow([label] + left_slot + right_slot)
                added += 1

            summary[label] = added
            total_added   += added
            rate = f"{added/(added+skipped)*100:.0f}%" if (added+skipped) > 0 else "n/a"
            print(f"  [{label:15s}]  {added:4d} samples  (detection {rate} of {len(sign_rows)} tried)")

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  Done! Added {total_added} samples to {OUTPUT_CSV.name}")
    low     = [f"{l}({n})" for l,n in summary.items() if 0 < n < 50]
    missing = [l for l,n in summary.items() if n == 0]
    if low:     print(f"  Low samples : {', '.join(low)}")
    if missing: print(f"  Missing     : {', '.join(missing)}")
    print(f"\nNext: python ml/train_model.py")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
