"""
ml/fix_dataset.py
===================
Fixes a mixed-format dataset.csv (old 63-col + new 126-col rows).
- Backs up the original
- Pads old single-hand rows with zeros for the right-hand slot
- Writes a clean, consistent 127-column CSV (label + 126 landmarks)
"""
import csv
import shutil
from pathlib import Path

DATASET   = Path(__file__).parent / "dataset.csv"
BACKUP    = Path(__file__).parent / "dataset_backup.csv"
EXPECTED  = 127   # label(1) + left_hand(63) + right_hand(63)

if not DATASET.exists():
    print("[ERROR] dataset.csv not found")
    raise SystemExit(1)

# ── Backup ────────────────────────────────────────────────────────────────────
shutil.copy(DATASET, BACKUP)
print(f"[BACKUP] Original saved to {BACKUP}")

# ── Read raw lines ─────────────────────────────────────────────────────────────
with open(DATASET, "r", newline="", encoding="utf-8") as f:
    raw_lines = [l for l in f.read().splitlines() if l.strip()]

header_row = list(csv.reader([raw_lines[0]]))[0]
print(f"[INFO] Original header has {len(header_row)} columns")
print(f"[INFO] Total data lines (excl. header): {len(raw_lines)-1}")

# ── Build standard 127-column header ─────────────────────────────────────────
new_header = (
    ["label"]
    + [f"L{ax}_{i}" for i in range(21) for ax in ("x","y","z")]
    + [f"R{ax}_{i}" for i in range(21) for ax in ("x","y","z")]
)
assert len(new_header) == EXPECTED, f"Header length mismatch: {len(new_header)}"

# ── Process rows ──────────────────────────────────────────────────────────────
kept      = 0
padded    = 0
skipped   = 0
col_dist  = {}

with open(DATASET, "w", newline="", encoding="utf-8") as out:
    writer = csv.writer(out)
    writer.writerow(new_header)

    for line in raw_lines[1:]:
        row = list(csv.reader([line]))[0]
        n   = len(row)
        col_dist[n] = col_dist.get(n, 0) + 1

        if n == EXPECTED:
            # Already correct 127-col format
            writer.writerow(row)
            kept += 1

        elif n == 64:
            # Old format: label + 63 (single hand, no padding)
            # Pad right-hand slot with zeros
            fixed = row + ["0.0"] * 63
            writer.writerow(fixed)
            kept   += 1
            padded += 1

        elif n == 65:
            # label + 64 — strip the extra column, then pad
            fixed = row[:64] + ["0.0"] * 63
            writer.writerow(fixed)
            kept   += 1
            padded += 1

        else:
            # Unknown shape — skip
            print(f"  [SKIP] Row with {n} columns (label={row[0] if row else '?'})")
            skipped += 1

# ── Report ────────────────────────────────────────────────────────────────────
print(f"\n[DONE] Fixed dataset written to {DATASET}")
print(f"  Rows kept   : {kept}")
print(f"    of which padded (old format): {padded}")
print(f"  Rows skipped: {skipped}")
print(f"\n  Column distribution found in original file:")
for cols, count in sorted(col_dist.items()):
    print(f"    {cols} columns: {count} rows")
print(f"\nNext step: python ml/train_model.py")
