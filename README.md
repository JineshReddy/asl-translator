# 🤟 ASL Translator — Sign Language to Text & Speech

A **production-ready**, real-time web application that translates ASL gestures into text and speech:

- **A–Z Letters** — fingerspell any word  
- **50+ Word Gestures** — HELLO, YES, NO, PLEASE, SORRY, THANK YOU, HELP, and more  
- **MediaPipe** — client-side hand tracking in the browser  
- **TensorFlow / Keras** — neural network model with wrist-relative normalization  
- **FastAPI** — serves the frontend + REST prediction API  
- **Browser Speech Synthesis** — text-to-speech output

Works on **laptop** and **mobile** (Android/iOS) on the same Wi-Fi.

---

## 📁 Project Structure

```
isl_translator_project/
├── backend/
│   ├── app.py                   ← FastAPI server v3.0
│   └── model/
│       ├── isl_model.h5         ← Trained Keras model
│       ├── scaler.pkl           ← StandardScaler
│       ├── classes.json         ← Class list (letters + words)
│       └── hand_landmarker.task ← MediaPipe model file
├── frontend/
│   ├── index.html               ← Main app UI
│   ├── style.css                ← Styles
│   ├── script.js                ← MediaPipe + prediction + word builder
│   └── collect.html             ← Data collection tool (letters + words)
├── ml/
│   ├── normalize.py             ← Wrist-relative normalization (shared)
│   ├── process_dataset.py       ← Process ASL alphabet image dataset (A-Z)
│   ├── process_asl_signs.py     ← Process Kaggle ASL Signs dataset (words)
│   ├── train_model.py           ← Neural network training script v3.0
│   └── dataset.csv              ← Training data (letters + words)
├── data/
│   └── asl_signs/               ← Kaggle ASL Signs dataset goes here
├── requirements.txt
└── README.md
```

---

## ⚡ Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
pip install pandas pyarrow kaggle   # extra deps for word dataset processing
```

> **Python 3.10–3.12 recommended.** MediaPipe has known issues with Python 3.13.

### 2. Get the A–Z letter dataset (already done if you have dataset.csv)

```bash
python ml/process_dataset.py
```

### 3. Get the Word Gesture dataset (Kaggle ASL Signs)

This downloads **pre-extracted MediaPipe landmarks** for 250 common ASL signs — no video processing needed.

**Option A — Kaggle CLI (recommended):**
```bash
# 1. Install kaggle CLI
pip install kaggle

# 2. Get your API key from: https://www.kaggle.com/settings > API > Create New Token
#    Place kaggle.json at: C:\Users\<you>\.kaggle\kaggle.json

# 3. Download the dataset
kaggle competitions download -c asl-signs -p data/asl_signs

# 4. Unzip into data/asl_signs/
cd data/asl_signs
tar -xf asl-signs.zip
```

**Option B — Manual download:**
1. Go to: **https://www.kaggle.com/competitions/asl-signs/data**
2. Click **Download All**
3. Extract into `data/asl_signs/`

Expected layout:
```
data/asl_signs/
  train.csv
  sign_to_prediction_index_map.json
  train_landmark_files/
    <participant_id>/
      <sequence_id>.parquet
```

**Then run:**
```bash
# Import all ~50 supported word signs:
python ml/process_asl_signs.py

# Or import specific signs only:
python ml/process_asl_signs.py --signs hello yes no please sorry thank-you help good bad
```

This appends the word gesture samples to your existing `ml/dataset.csv`.

### 4. Train the model

```bash
python ml/train_model.py
```

The trainer **auto-detects all classes** in the CSV (A–Z letters + all word gestures).  
Saves: `isl_model.h5`, `scaler.pkl`, `classes.json`

### 5. Start the server

```bash
cd backend
python app.py
```

### 6. Open in browser

- **Laptop**: http://localhost:8080  
- **Mobile**: http://192.168.x.x:8080 (same Wi-Fi)

---

## 🎮 How Detection Works

| Sign type | Display | Lock time | Output |
|-----------|---------|-----------|--------|
| Letter (A–Z) | Big letter, green flash | 0.8 sec | Appends letter |
| Word gesture | Full word, **orange** | 1.2 sec | Inserts whole word + space |

You can mix both — fingerspell H-E-L-L-O or just show the HELLO sign once.

---

## 📊 Supported Word Gestures (from Kaggle ASL Signs)

| Group | Signs |
|-------|-------|
| Greetings | HELLO, GOODBYE |
| Basic responses | YES, NO, SORRY, PLEASE, THANK_YOU |
| Actions | HELP, WANT, KNOW, LIKE, EAT, DRINK, SLEEP, PLAY, STOP, GO, COME, WAIT |
| Descriptors | GOOD, BAD, HAPPY, SAD, HOT, COLD, BIG, SMALL, SICK |
| People | MOM, DAD, BABY, FRIEND |
| Objects | WATER, FOOD, BOOK, CAR, DOG, CAT, BIRD, BALL |
| Places | HOME, SCHOOL |
| Questions | WHAT, WHERE, WHO, WHY, HOW |
| Other | MORE, DONE, UNDERSTAND, NAME, TIME, LOVE |

---

## 🧾 Troubleshooting

| Problem | Fix |
|---------|-----|
| Camera doesn't open on mobile | Use the LAN IP; must be HTTP or HTTPS |
| `process_asl_signs.py` can't find data | Check `data/asl_signs/train.csv` exists |
| Kaggle download fails | Verify `kaggle.json` is at `~/.kaggle/kaggle.json` |
| Low accuracy on words | Some word signs require motion — collect extra webcam samples for those |
| `ModuleNotFoundError: pyarrow` | `pip install pyarrow pandas` |
| Word gestures not detected | Retrain after running `process_asl_signs.py` |

---

## 📄 License

MIT — free to use, modify, and distribute.



- **MediaPipe** (client-side hand tracking, no latency from image upload)  
- **TensorFlow / Keras** (neural network model inference)  
- **FastAPI + WebSocket** (real-time bidirectional communication)  
- **Browser Speech Synthesis** (text-to-speech)

Works on **laptop** and **mobile** (Android/iOS) on the same Wi-Fi.

---

## 📁 Project Structure

```
isl_translator_project/
├── backend/
│   ├── app.py              ← FastAPI server (serves frontend + WS API)
│   └── model/
│       └── isl_model.h5    ← Trained Keras model (generated by train_model.py)
│       └── scaler.pkl      ← StandardScaler (generated by train_model.py)
├── frontend/
│   ├── index.html          ← App UI
│   ├── style.css           ← Styles
│   └── script.js           ← MediaPipe + WebSocket + UI logic
├── ml/
│   ├── collect_data.py     ← Webcam dataset collection tool
│   ├── train_model.py      ← Neural network training script
│   └── dataset.csv         ← Your collected dataset (created by collect_data.py)
├── requirements.txt
└── README.md
```

---

## ⚡ Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

> **Python 3.10–3.12 recommended.** MediaPipe has known issues with Python 3.13.

### 2. (Optional) Collect your own dataset

Run the data collector — press **A–Z** keys to capture hand landmarks for each letter:

```bash
python ml/collect_data.py
```

Hold each ISL sign clearly in front of the camera and press the corresponding key.  
Aim for **100–200 samples per letter** for good accuracy.

### 3. Train the model

```bash
python ml/train_model.py
```

This reads `ml/dataset.csv`, trains a neural net, and saves:
- `backend/model/isl_model.h5`
- `backend/model/scaler.pkl`

### 4. Start the server

```bash
cd backend
python app.py
```

The server will print:
```
  PC / Browser   →  http://localhost:8080
  Mobile / LAN   →  http://192.168.x.x:8080
```

### 5. Open in browser

- **Laptop**: http://localhost:8080
- **Mobile**: http://192.168.x.x:8080 (same Wi-Fi, use the IP shown in terminal)

---

## 📱 Mobile Access

1. Connect your phone to the **same Wi-Fi** as your PC.
2. Open the IP address shown in Step 4 above in Chrome or Safari.
3. When prompted, **allow camera access**.
4. The app banner at the top will show the correct URL.

> **Note:** Camera API (`getUserMedia`) requires either `localhost` or HTTPS.  
> Since FastAPI serves both localhost AND LAN on port 8080, mobile access works automatically.

---

## 🧠 How It Works

```
Camera → MediaPipe (JS) → 63 landmarks → WebSocket → FastAPI → Keras model → prediction → UI
```

1. **MediaPipe** runs entirely in the browser — no images are sent to the server.
2. Only **63 float values** (21 hand landmarks × x,y,z) are sent per frame.
3. The **FastAPI** backend feeds these to the Keras model and returns `{letter, confidence}`.
4. The frontend's **lock-in system** requires 1 second of stable detection before adding a letter.

---

## 🎮 UI Features

| Feature | Details |
|---|---|
| Live skeleton overlay | Colored hand joints drawn on video canvas |
| Real-time prediction | Large letter + confidence bar |
| Lock-in progress | Purple bar fills over 1 s before letter is added |
| Word editor | Add space, backspace, clear |
| Autocomplete | Common ISL-related word suggestions |
| Text-to-speech | Browser SpeechSynthesis API (`en-IN` voice) |
| Download text | Saves `.txt` file of the translated sentence |
| Sentence history | Stores past sentences, re-speakable |
| FPS counter | Live frame-per-second display |
| Dark / Light mode | Toggle in header |
| Camera flip | Switch front/back camera (mobile) |

---

## 🔧 Running Without a Trained Model

If you haven't trained a model yet, the app runs in **DEMO mode**:
- A deterministic stub returns letters based on landmark values.
- The "DEMO" badge shows in the header; it changes to "AI MODEL" once a real model is loaded.

---

## 📊 Improving Accuracy

- Collect **100–200 samples per letter** with `collect_data.py`
- Use **consistent lighting** (no backlight)
- Keep your hand **in the centre** of the frame
- The model uses:
  - 3 Dense layers with BatchNormalization + Dropout
  - Early stopping (up to 150 epochs)
  - StandardScaler preprocessing

---

## 🧾 Troubleshooting

| Problem | Fix |
|---|---|
| Camera doesn't open on mobile | Use the LAN IP (not localhost); must be HTTP or HTTPS |
| `mp.solutions` AttributeError | Downgrade to Python 3.11/3.12 or use `mediapipe==0.10.14` |
| WebSocket won't connect | Make sure backend is running (`python app.py`) |
| Low accuracy | Collect more data; ensure hand is well-lit and centred |
| `ModuleNotFoundError: joblib` | `pip install joblib` |

---

## 📄 License

MIT — free to use, modify, and distribute.
