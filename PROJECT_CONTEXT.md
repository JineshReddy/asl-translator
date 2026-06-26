# PROJECT CONTEXT — ASL Translator
## (Paste this entire file into ChatGPT / Claude / Gemini to get full context)

---

## 1. PROJECT OVERVIEW

**Title:** ASL Translator: Real-Time American Sign Language Recognition Using CNN and Transfer Learning

**Type:** B.Tech Mini Project Report — Dhanalakshmi Srinivasan University, Trichy - 621112

**Department:** Artificial Intelligence and Machine Learning

**Academic Year:** 2025–2026 (Semester VI, June 2026)

**Team Members (in register number order):**
1. Chennadi Pradeep Reddy — 11523110019
2. Dugempudi Jinesh Reddy — 11523110022
3. Mylari Thilak — 11523110055

**Guide:** Mr. R. Karthikeyan, Dept. of Artificial Intelligence and Machine Learning, SET, DSU

**Head of Department:** Dr. T. Satish Kumar, Dept. of Artificial Intelligence and Machine Learning, SET, DSU

---

## 2. WHAT THE PROJECT DOES

A **full-stack, real-time web application** that translates hand gestures (Indian/American Sign Language) into text and speech using:

- **A–Z Finger Spelling** — user spells words letter by letter
- **50+ Word Gestures** — HELLO, YES, NO, PLEASE, SORRY, THANK YOU, HELP, etc.
- **MediaPipe** — detects hand landmarks in the browser (no image sent to server)
- **TensorFlow / Keras CNN** — classifies gestures from hand landmark coordinates
- **FastAPI backend** — serves the frontend + REST/WebSocket prediction API
- **Browser Speech Synthesis** — speaks the translated text aloud

Works on **laptop and mobile** (Android/iOS) over the same Wi-Fi.

---

## 3. TECH STACK

| Layer | Technology |
|-------|-----------|
| Hand Tracking | MediaPipe Hand Landmarker (runs in browser via JS) |
| ML Model | TensorFlow / Keras Sequential Neural Network |
| Backend | FastAPI (Python) + Uvicorn |
| Frontend | HTML, CSS, JavaScript (Vanilla) |
| Normalization | Wrist-relative landmark normalization (custom) |
| Scaler | StandardScaler (scikit-learn) |
| Dataset | ASL Alphabet image dataset + Kaggle ASL Signs landmarks + custom webcam data |
| Communication | WebSocket (/ws/stream) + REST API (/api/predict) |

---

## 4. HOW IT WORKS (Pipeline)

```
Camera → MediaPipe JS → 126 landmarks (21 × x,y,z × 2 hands)
       → WebSocket → FastAPI backend
       → Wrist-relative normalization → StandardScaler
       → Keras model → prediction + confidence
       → Frontend UI → lock-in system (0.8s letter / 1.2s word)
       → Word builder → Text-to-Speech
```

**Key detail:** Only 126 float values are sent per frame — no images cross the network.

---

## 5. ML MODEL ARCHITECTURE

```
Input: 126 features (wrist-normalized landmarks, 2 hands × 21 landmarks × 3 coords)

Dense(512, ReLU, L2=1e-4) → BatchNorm → Dropout(0.4)
Dense(512, ReLU, L2=1e-4) → BatchNorm → Dropout(0.35)
Dense(256, ReLU, L2=1e-4) → BatchNorm → Dropout(0.3)
Dense(128, ReLU, L2=1e-4) → BatchNorm → Dropout(0.25)
Dense(num_classes, Softmax)

Optimizer: Adam (lr=1e-3)
Loss: CategoricalCrossentropy with label_smoothing=0.1
Callbacks: EarlyStopping (patience=20), ReduceLROnPlateau (factor=0.5, patience=8)
Max epochs: 300, Batch size: 64
Data Augmentation: 8× (Gaussian noise + scale jitter + XY translation)
Train/Test split: 85% / 15% (stratified)
```

---

## 6. WRIST-RELATIVE NORMALIZATION

Custom normalization applied at both training and inference time:
1. Subtract wrist (landmark 0) position → translate to origin
2. Divide by max landmark distance from wrist → scale-invariant

This makes predictions **position-invariant and scale-invariant** — the single biggest accuracy improvement for landmark-based classifiers.

---

## 7. PROJECT FILE STRUCTURE

```
asl_translator_project/
├── backend/
│   ├── app.py               ← FastAPI server (WebSocket + REST API)
│   └── model/
│       ├── isl_model.h5     ← Trained Keras model
│       ├── scaler.pkl       ← StandardScaler
│       ├── classes.json     ← Class list (A-Z + word gestures)
│       └── hand_landmarker.task  ← MediaPipe model
├── frontend/
│   ├── index.html           ← Main app UI
│   ├── style.css            ← Styles
│   ├── script.js            ← MediaPipe + prediction + word builder
│   └── collect.html         ← Dataset collection tool
├── ml/
│   ├── normalize.py         ← Wrist-relative normalization (shared)
│   ├── process_dataset.py   ← Process ASL alphabet image dataset (A-Z)
│   ├── process_asl_signs.py ← Process Kaggle ASL Signs dataset (words)
│   ├── train_model.py       ← Neural network training script
│   └── dataset.csv          ← Training data (letters + words, ~23MB)
├── data/
│   └── asl_signs/           ← Kaggle ASL Signs dataset
├── requirements.txt
└── README.md
```

---

## 8. SUPPORTED SIGNS

**Letters:** A–Z (26 classes, fingerspelling)

**Word gestures (50+):**
- Greetings: HELLO, GOODBYE
- Basic: YES, NO, SORRY, PLEASE, THANK_YOU
- Actions: HELP, WANT, KNOW, LIKE, EAT, DRINK, SLEEP, PLAY, STOP, GO, COME, WAIT
- Descriptors: GOOD, BAD, HAPPY, SAD, HOT, COLD, BIG, SMALL, SICK
- People: MOM, DAD, BABY, FRIEND
- Objects: WATER, FOOD, BOOK, CAR, DOG, CAT, BIRD, BALL
- Places: HOME, SCHOOL
- Questions: WHAT, WHERE, WHO, WHY, HOW
- Other: MORE, DONE, UNDERSTAND, NAME, TIME, LOVE

---

## 9. FRONTEND FEATURES

| Feature | Details |
|---------|---------|
| Live skeleton overlay | Colored hand joints drawn on video canvas |
| Real-time prediction | Large letter/word + confidence bar |
| Lock-in progress bar | Purple bar fills over 0.8s (letter) / 1.2s (word) |
| Word editor | Add space, backspace, clear |
| Text-to-speech | Browser SpeechSynthesis API (en-IN voice) |
| Sentence history | Stores past sentences, re-speakable |
| Dark / Light mode | Toggle in header |
| Camera flip | Switch front/back camera (mobile) |
| FPS counter | Live frame rate display |
| Demo mode | Works without trained model (stub predictions) |

---

## 10. API ENDPOINTS

| Method | Endpoint | Description |
|--------|----------|-------------|
| WS | /ws/stream | Real-time landmark stream → prediction |
| POST | /api/predict | Single REST prediction |
| POST | /api/collect | Save a labeled sample to dataset.csv |
| GET | /api/dataset_stats | Sample counts per class |
| GET | /api/classes | Current class list |
| GET | /api/status | Model/scaler/normalize status |
| DELETE | /api/collect/{label} | Delete all samples for a label |
| DELETE | /api/dataset | Wipe entire dataset |

---

## 11. DATASET PIPELINE

1. **ASL Alphabet image dataset** — processed with MediaPipe to extract landmarks → `dataset.csv` (A-Z letters)
2. **Kaggle ASL Signs competition dataset** — pre-extracted MediaPipe parquet files for 250 word signs → appended to `dataset.csv`
3. **Custom webcam collection** — `collect.html` frontend tool for collecting additional samples

---

## 12. TRAINING PIPELINE (ml/train_model.py)

1. Load `dataset.csv`
2. Apply wrist-relative normalization
3. Encode labels → one-hot
4. Train/test split (85/15, stratified)
5. Fit StandardScaler on training data
6. 8× data augmentation (noise + scale + translation)
7. Train Sequential model with EarlyStopping
8. Save `isl_model.h5`, `scaler.pkl`, `classes.json`

---

## 13. UNIVERSITY DETAILS

**University:** Dhanalakshmi Srinivasan University
**School:** School of Engineering and Technology
**Address:** Trichy – 621112
**Submission deadline:** 21.06.2025 (HoD signature), Viva: 24.06.2025

**Report format rules:**
- Font: Times New Roman, Size 14, 1.5 line spacing
- Pages: 50–70 pages, A4, Blue Spiral Binding
- Page numbers: Roman (iii, iv…) up to Table of Contents; Arabic (1, 2, 3…) from Introduction
- Sections: Cover Page → Bonafide Certificate → Abstract → Table of Contents → List of Tables → List of Figures → List of Symbols → Chapters → Appendices → References

---

## 14. WHAT I NEED HELP WITH

*(Fill this in when pasting to another AI)*

Example: "Please write Chapter 3 (Existing System) for my mini project report following the format above."

---
*This context document was auto-generated from the actual project codebase.*
