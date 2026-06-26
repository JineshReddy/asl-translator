"""
ASL Dataset Collector — ml/collect_data.py
===========================================
Collects hand landmarks using webcam + MediaPipe and saves to dataset.csv.

Usage:
    python ml/collect_data.py

Controls:
    Press A–Z to record a frame for that letter.
    Press SPACE to record the SAME last letter again (batch mode).
    Press Q to quit.

Output:
    ml/dataset.csv  — label + 63 landmark values per row
"""

import cv2
import os
import csv
import time
import numpy as np
import sys

# ── Graceful MediaPipe import ──────────────────────────────────────────────────
try:
    import mediapipe as mp
    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    mp_drawing_styles = mp.solutions.drawing_styles
except AttributeError as e:
    print(f"[ERROR] MediaPipe import failed: {e}")
    print("  → Try: pip install mediapipe==0.10.14  (Python ≤ 3.12 recommended)")
    sys.exit(1)

# ── Config ─────────────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_CSV = os.path.join(SCRIPT_DIR, "dataset.csv")
SAMPLES_PER_LETTER_TARGET = 200  # guide only — collect as many as you want

# ── CSV init ───────────────────────────────────────────────────────────────────
file_exists = os.path.exists(OUTPUT_CSV)
csv_file = open(OUTPUT_CSV, "a", newline="")
csv_writer = csv.writer(csv_file)

if not file_exists:
    header = ["label"] + [f"{axis}_{i}" for i in range(21) for axis in ("x", "y", "z")]
    csv_writer.writerow(header)
    print(f"[CSV] Created new dataset file: {OUTPUT_CSV}")
else:
    print(f"[CSV] Appending to existing dataset: {OUTPUT_CSV}")

# ── Count existing samples ─────────────────────────────────────────────────────
counts: dict[str, int] = {}
if file_exists:
    with open(OUTPUT_CSV, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            lbl = row.get("label", "")
            if lbl:
                counts[lbl] = counts.get(lbl, 0) + 1

# ── Camera ─────────────────────────────────────────────────────────────────────
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("[ERROR] Could not open webcam.")
    sys.exit(1)

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.5,
)

print("\n" + "=" * 52)
print("  ASL Dataset Collector")
print("=" * 52)
print("  Press A–Z  → record ONE frame for that letter")
print("  Press SPACE → repeat last letter (batch mode)")
print("  Press Q    → quit and save")
print("=" * 52 + "\n")

last_label = None
frame_count = 0
total_recorded = sum(counts.values())

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    # Draw hand
    hand_visible = False
    if results.multi_hand_landmarks:
        hand_visible = True
        for lms in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                frame, lms, mp_hands.HAND_CONNECTIONS,
                mp_drawing_styles.get_default_hand_landmarks_style(),
                mp_drawing_styles.get_default_hand_connections_style(),
            )

    # HUD overlay
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 70), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    status_color = (0, 255, 100) if hand_visible else (0, 80, 255)
    hand_text = "Hand detected" if hand_visible else "No hand — show hand first"
    cv2.putText(frame, hand_text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, status_color, 2)
    cv2.putText(frame, f"Total recorded: {total_recorded}  |  Last: {last_label or '—'}",
                (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

    # Per-letter counts in corner
    info_lines = [f"{lbl}: {cnt}" for lbl, cnt in sorted(counts.items())]
    for j, line in enumerate(info_lines[:13]):
        cv2.putText(frame, line, (w - 110, 90 + j * 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 220, 255), 1)

    cv2.imshow("ASL Data Collector — Press A-Z to record", frame)
    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break

    # Determine label
    record_label = None
    if key == ord(' ') and last_label:
        record_label = last_label  # batch mode
    elif key != 255:
        ch = chr(key).upper()
        if ch.isalpha() and len(ch) == 1:
            record_label = ch
            last_label = ch

    if record_label and hand_visible and results.multi_hand_landmarks:
        lms = results.multi_hand_landmarks[0].landmark
        row = [record_label] + [coord for lm in lms for coord in (lm.x, lm.y, lm.z)]
        csv_writer.writerow(row)
        csv_file.flush()

        counts[record_label] = counts.get(record_label, 0) + 1
        total_recorded += 1
        print(f"  ✓ Recorded '{record_label}'  (total for letter: {counts[record_label]})")
    elif record_label and not hand_visible:
        print(f"  ✗ No hand detected — move your hand into frame before pressing '{record_label}'")

# ── Cleanup ────────────────────────────────────────────────────────────────────
cap.release()
hands.close()
csv_file.close()
cv2.destroyAllWindows()

print("\n" + "=" * 52)
print(f"  Dataset saved to: {OUTPUT_CSV}")
print(f"  Total samples collected: {total_recorded}")
for lbl, cnt in sorted(counts.items()):
    bar = "█" * min(cnt // 5, 30)
    print(f"    {lbl}: {cnt:4d}  {bar}")
print("=" * 52)
print("\nNext step: python ml/train_model.py\n")
