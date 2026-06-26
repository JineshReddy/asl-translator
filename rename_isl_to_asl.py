"""
rename_isl_to_asl.py
=====================
Bulk find-replace: ISL -> ASL across the entire project.
Run from the project root:

    cd e:\downloads\asl_translator_project
    python rename_isl_to_asl.py

Does a DRY RUN first (shows what would change), then asks for confirmation.
"""

import os
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent

# Files to process (by extension)
TARGET_EXTENSIONS = {
    ".py", ".js", ".html", ".css", ".md", ".bat", ".ps1", ".txt", ".json",
}

# Files/dirs to skip
SKIP_DIRS = {"__pycache__", ".git", "node_modules", ".venv", "venv"}
SKIP_FILES = {"rename_isl_to_asl.py"}  # don't modify self

# ── Replacement rules (order matters — more specific first) ──────────────────
REPLACEMENTS = [
    # Path references (old folder name)
    ("isl_translator_project", "asl_translator_project"),

    # Display names / branding
    ("ISL/ASL Translator", "ASL Translator"),
    ("ASL/ISL Translator", "ASL Translator"),  # some files have this order
    ("ISL Translator", "ASL Translator"),

    # Page titles & descriptions
    ("Indian Sign Language to Text & Speech", "American Sign Language to Text & Speech"),
    ("Indian Sign Language Recognition", "American Sign Language Recognition"),
    ("Indian Sign Language", "American Sign Language"),

    # Code comments / docstrings (standalone ISL references)
    ("ISL Dataset Collector", "ASL Dataset Collector"),
    ("ISL Data Collector", "ASL Data Collector"),
    ("ISL/ASL", "ASL"),

    # Certificate / filename references
    ("isl_translator.crt", "asl_translator.crt"),
    ("isl_translator.key", "asl_translator.key"),

    # Firewall rule names
    ('"ISL Translator 8443"', '"ASL Translator 8443"'),
    ('"ISL Translator 8080"', '"ASL Translator 8080"'),

    # Misc branding in comments
    ("Enable ISL Translator", "Enable ASL Translator"),
    ("ISL Translator Home", "ASL Translator Home"),

    # Generic standalone "ISL" in comments (be careful — only in specific patterns)
    ("ISL detection", "ASL detection"),
    ("ISL model", "ASL model"),
    ("real-time ISL", "real-time ASL"),
]


def should_process(path: Path) -> bool:
    """Check if file should be processed."""
    if path.name in SKIP_FILES:
        return False
    if path.suffix.lower() not in TARGET_EXTENSIONS:
        return False
    for skip in SKIP_DIRS:
        if skip in path.parts:
            return False
    return True


def find_files(root: Path):
    """Find all processable files."""
    files = []
    for path in root.rglob("*"):
        if path.is_file() and should_process(path):
            files.append(path)
    return sorted(files)


def apply_replacements(content: str) -> str:
    """Apply all replacement rules to content."""
    result = content
    for old, new in REPLACEMENTS:
        result = result.replace(old, new)
    return result


def main():
    files = find_files(PROJECT_ROOT)
    print(f"\nScanning {len(files)} files in {PROJECT_ROOT}\n")

    changes = []  # (file_path, num_replacements, preview_lines)

    for fpath in files:
        try:
            content = fpath.read_text(encoding="utf-8")
        except (UnicodeDecodeError, PermissionError):
            continue

        new_content = apply_replacements(content)

        if new_content != content:
            # Count changes
            old_lines = content.splitlines()
            new_lines = new_content.splitlines()
            changed_lines = []
            for i, (ol, nl) in enumerate(zip(old_lines, new_lines), 1):
                if ol != nl:
                    changed_lines.append((i, ol.strip(), nl.strip()))

            rel = fpath.relative_to(PROJECT_ROOT)
            changes.append((rel, len(changed_lines), changed_lines))

    if not changes:
        print("No ISL references found! Already renamed?")
        return

    # ── Dry run report ────────────────────────────────────────────────────────
    print("=" * 65)
    print("  DRY RUN — Changes that will be made:")
    print("=" * 65)

    total_lines = 0
    for rel_path, count, lines in changes:
        print(f"\n  {rel_path}  ({count} lines)")
        for lineno, old, new in lines[:5]:  # show first 5 changes per file
            print(f"    L{lineno}:")
            print(f"      - {old[:80]}")
            print(f"      + {new[:80]}")
        if count > 5:
            print(f"    ... and {count - 5} more lines")
        total_lines += count

    print(f"\n{'=' * 65}")
    print(f"  Total: {len(changes)} files, {total_lines} lines to change")
    print(f"{'=' * 65}\n")

    # ── Confirm ───────────────────────────────────────────────────────────────
    answer = input("Apply these changes? (yes/no): ").strip().lower()
    if answer not in ("yes", "y"):
        print("Aborted. No files modified.")
        return

    # ── Apply ─────────────────────────────────────────────────────────────────
    applied = 0
    for rel_path, count, _ in changes:
        fpath = PROJECT_ROOT / rel_path
        try:
            content = fpath.read_text(encoding="utf-8")
            new_content = apply_replacements(content)
            fpath.write_text(new_content, encoding="utf-8")
            applied += 1
            print(f"  OK  {rel_path}")
        except Exception as e:
            print(f"  FAIL  {rel_path}: {e}")

    print(f"\nDone! Updated {applied}/{len(changes)} files.")
    print("You may also want to regenerate your SSL cert:")
    print("  python generate_cert.py")


if __name__ == "__main__":
    main()
