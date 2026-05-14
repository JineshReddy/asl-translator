"""
ASL/ISL Translator - FastAPI Backend  v4.0
===========================================
- Serves the frontend (no separate HTTP server needed)
- REST + WebSocket for real-time landmark → prediction
- Supports TWO model types (auto-detected from model_config.json):
    • LSTM  — buffers 20 landmark frames server-side, predicts on full sequence
    • Dense — instant single-frame prediction (legacy)
- Loads trained Keras model + StandardScaler
- Applies wrist-relative normalization at inference (matches training)
- Loads CLASSES dynamically from classes.json
"""

import os
import json
import socket
import traceback
import numpy as np
import uvicorn
from pathlib import Path
from collections import deque

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
import tensorflow as tf

# ── Wrist-relative normalization (shared with training) ─────────────────────
ML_DIR = Path(__file__).parent.parent / "ml"
import sys
sys.path.insert(0, str(ML_DIR))
try:
    from normalize import normalize_landmarks
    HAS_NORMALIZE = True
    print("[NORM] Wrist-relative normalization: ENABLED")
except ImportError:
    HAS_NORMALIZE = False
    print("[NORM] normalize.py not found — using raw landmarks (less accurate)")
    def normalize_landmarks(x): return x

# ─────────────────────────────────────────────
# App
# ─────────────────────────────────────────────
app = FastAPI(title="ASL/ISL Translator API", version="4.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────
BASE_DIR     = Path(__file__).parent
MODEL_DIR    = BASE_DIR / "model"
MODEL_PATH_DENSE = MODEL_DIR / "isl_model.h5"
MODEL_PATH_LSTM  = MODEL_DIR / "isl_model_lstm.h5"
SCALER_PATH  = MODEL_DIR / "scaler.pkl"
FRONTEND_DIR = BASE_DIR.parent / "frontend"
DATASET_PATH = BASE_DIR.parent / "ml" / "dataset.csv"
CLASSES_JSON = MODEL_DIR / "classes.json"
CONFIG_JSON  = MODEL_DIR / "model_config.json"

# ── Load model config ────────────────────────────────────────────────────────
MODEL_TYPE = "dense"   # default fallback
SEQ_LEN    = 1
PREDICT_STRIDE = 5     # for LSTM: predict every N new frames after buffer full

def _load_config():
    global MODEL_TYPE, SEQ_LEN
    if CONFIG_JSON.exists():
        try:
            cfg = json.loads(CONFIG_JSON.read_text())
            MODEL_TYPE = cfg.get("model_type", "dense")
            SEQ_LEN    = cfg.get("seq_len", 20)
            print(f"[CONFIG] Model type: {MODEL_TYPE}, seq_len: {SEQ_LEN}")
            return
        except Exception as e:
            print(f"[CONFIG] Failed to read model_config.json: {e}")
    # Auto-detect from available model files
    if MODEL_PATH_LSTM.exists():
        MODEL_TYPE = "lstm"
        SEQ_LEN    = 20
        print(f"[CONFIG] Auto-detected LSTM model (seq_len={SEQ_LEN})")
    else:
        MODEL_TYPE = "dense"
        SEQ_LEN    = 1
        print("[CONFIG] Using Dense model (single-frame)")

_load_config()

# ── Load CLASSES dynamically ──────────────────────────────────────────────────
def _load_classes() -> list:
    if CLASSES_JSON.exists():
        try:
            data = json.loads(CLASSES_JSON.read_text())
            classes = data.get("classes", [])
            if classes:
                print(f"[CLASSES] Loaded {len(classes)} classes from classes.json")
                print(f"[CLASSES] {classes}")
                return classes
        except Exception as e:
            print(f"[CLASSES] Failed to read classes.json: {e}")
    print("[CLASSES] classes.json not found — defaulting to A-Z letters")
    return list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

CLASSES = _load_classes()

# ─────────────────────────────────────────────
# Model & Scaler Loading
# ─────────────────────────────────────────────
model   = None
scaler  = None
HAS_MODEL = False

def load_artifacts():
    global model, scaler, HAS_MODEL

    # Choose model file based on type
    model_path = MODEL_PATH_LSTM if MODEL_TYPE == "lstm" else MODEL_PATH_DENSE

    if model_path.exists():
        print(f"[MODEL] Loading: {model_path}")
        try:
            model     = tf.keras.models.load_model(str(model_path))
            HAS_MODEL = True
            print(f"[MODEL] OK  Input: {model.input_shape}  Output: {model.output_shape}")
            print(f"[MODEL] Type: {MODEL_TYPE.upper()}")
        except Exception as exc:
            print(f"[MODEL] FAIL Failed to load model: {exc}")
            traceback.print_exc()
    else:
        # Try the other model as fallback
        fallback = MODEL_PATH_DENSE if MODEL_TYPE == "lstm" else MODEL_PATH_LSTM
        if fallback.exists():
            print(f"[MODEL] Primary {model_path.name} not found, loading fallback: {fallback.name}")
            try:
                model     = tf.keras.models.load_model(str(fallback))
                HAS_MODEL = True
                # Update model type based on what we actually loaded
                global MODEL_TYPE, SEQ_LEN
                if "lstm" in fallback.name:
                    MODEL_TYPE = "lstm"
                    SEQ_LEN = model.input_shape[1] if len(model.input_shape) == 3 else 20
                else:
                    MODEL_TYPE = "dense"
                    SEQ_LEN = 1
                print(f"[MODEL] OK (fallback) Input: {model.input_shape} Type: {MODEL_TYPE}")
            except Exception as exc:
                print(f"[MODEL] FAIL {exc}")

    if SCALER_PATH.exists():
        try:
            import joblib
            scaler = joblib.load(str(SCALER_PATH))
            print(f"[SCALER] OK StandardScaler loaded from {SCALER_PATH}")
        except Exception as exc:
            print(f"[SCALER] WARN Could not load scaler: {exc}")

    if not HAS_MODEL:
        print(f"[MODEL] WARN No model found")
        print("[MODEL]   Running in DEMO mode -> train with: python ml/train_model.py")

load_artifacts()

# ─────────────────────────────────────────────
# Frame Buffer for LSTM inference
# ─────────────────────────────────────────────
# Keyed by client IP — simple session management for single/few users
frame_buffers = {}       # client_id → deque of scaled 126-float arrays
frame_counters = {}      # client_id → frames received since last prediction

def get_client_buffer(client_id: str) -> deque:
    """Get or create a frame buffer for a client."""
    if client_id not in frame_buffers:
        frame_buffers[client_id] = deque(maxlen=SEQ_LEN)
        frame_counters[client_id] = 0
    return frame_buffers[client_id]

def clear_client_buffer(client_id: str):
    """Reset a client's frame buffer."""
    frame_buffers.pop(client_id, None)
    frame_counters.pop(client_id, None)

# ─────────────────────────────────────────────
# Prediction
# ─────────────────────────────────────────────
def predict_sign_dense(landmarks: list) -> tuple[str, float, str]:
    """Single-frame Dense NN prediction."""
    if HAS_MODEL and model is not None:
        norm = normalize_landmarks(landmarks)
        arr  = np.array([norm], dtype=np.float32)
        if scaler is not None:
            arr = scaler.transform(arr)
        preds     = model.predict(arr, verbose=0)
        class_idx = int(np.argmax(preds[0]))
        conf      = float(np.max(preds[0]))
        return CLASSES[class_idx], conf, "model"

    # Demo fallback
    val  = abs(sum(landmarks))
    idx  = int(val * 137) % len(CLASSES)
    conf = 0.55 + (idx % 10) * 0.04
    return CLASSES[idx], round(conf, 4), "demo"


def predict_sign_lstm(sequence: np.ndarray) -> tuple[str, float, str]:
    """Sequence-based LSTM prediction. sequence shape: (SEQ_LEN, 126)."""
    if HAS_MODEL and model is not None:
        arr = sequence.reshape(1, SEQ_LEN, 126)  # (1, T, 126)
        preds     = model.predict(arr, verbose=0)
        class_idx = int(np.argmax(preds[0]))
        conf      = float(np.max(preds[0]))
        return CLASSES[class_idx], conf, "model"

    return "", 0.0, "demo"


def process_frame_lstm(landmarks: list, client_id: str) -> dict:
    """
    Add a frame to the client's buffer and predict when ready.
    Returns dict with prediction data + buffer status.
    """
    buf = get_client_buffer(client_id)

    # Normalize + scale the frame
    norm = normalize_landmarks(landmarks)
    arr  = np.array([norm], dtype=np.float32)
    if scaler is not None:
        arr = scaler.transform(arr)
    scaled_frame = arr[0]  # (126,)

    buf.append(scaled_frame)
    frame_counters[client_id] = frame_counters.get(client_id, 0) + 1

    result = {
        "prediction": "",
        "confidence": 0.0,
        "mode": "model" if HAS_MODEL else "demo",
        "model_type": "lstm",
        "buffer_count": len(buf),
        "buffer_total": SEQ_LEN,
        "buffering": len(buf) < SEQ_LEN,
    }

    # Only predict when buffer is full
    if len(buf) < SEQ_LEN:
        return result

    # After buffer is full, predict every PREDICT_STRIDE frames
    if frame_counters[client_id] % PREDICT_STRIDE != 0:
        # Return last prediction if we have one (or empty)
        return result

    # Build sequence from buffer
    sequence = np.array(list(buf), dtype=np.float32)  # (SEQ_LEN, 126)
    label, conf, mode = predict_sign_lstm(sequence)

    result["prediction"] = label
    result["confidence"] = round(conf, 4)
    result["mode"] = mode
    result["buffering"] = False

    return result


# Unified predict function
def predict_sign(landmarks: list, client_id: str = "default") -> dict:
    """Route to appropriate prediction based on model type."""
    if MODEL_TYPE == "lstm":
        return process_frame_lstm(landmarks, client_id)
    else:
        label, conf, mode = predict_sign_dense(landmarks)
        return {
            "prediction": label,
            "confidence": round(conf, 4),
            "mode": mode,
            "model_type": "dense",
            "buffering": False,
            "buffer_count": 1,
            "buffer_total": 1,
        }

# ─────────────────────────────────────────────
# WebSocket
# ─────────────────────────────────────────────
@app.websocket("/ws/stream")
async def ws_endpoint(websocket: WebSocket):
    await websocket.accept()
    client = websocket.client.host if websocket.client else "?"
    client_id = f"ws_{client}"
    print(f"[WS] Connected  ← {client}")

    # Clear buffer on new connection
    clear_client_buffer(client_id)

    try:
        while True:
            raw = await websocket.receive_text()

            try:
                payload = json.loads(raw)
            except json.JSONDecodeError:
                await websocket.send_text(json.dumps({"error": "invalid json"}))
                continue

            landmarks: list = payload.get("landmarks", [])

            if len(landmarks) != 126:
                await websocket.send_text(json.dumps({
                    "prediction": "",
                    "confidence": 0.0,
                    "error": f"Expected 126 landmarks (2-hand), got {len(landmarks)}"
                }))
                continue

            result = predict_sign(landmarks, client_id)
            await websocket.send_text(json.dumps(result))

    except WebSocketDisconnect:
        clear_client_buffer(client_id)
        print(f"[WS] Disconnected ← {client}")
    except Exception as exc:
        clear_client_buffer(client_id)
        print(f"[WS] Error: {exc}")
        traceback.print_exc()

# ─────────────────────────────────────────────
# REST endpoints
# ─────────────────────────────────────────────
import csv as _csv
from pydantic import BaseModel
from typing import List

class PredictRequest(BaseModel):
    landmarks: List[float]

@app.post("/api/predict")
async def predict_endpoint(req: PredictRequest, request: Request):
    """Prediction endpoint — handles both Dense (instant) and LSTM (buffered)."""
    if len(req.landmarks) != 126:
        return JSONResponse({"error": f"Expected 126 landmarks, got {len(req.landmarks)}"}, status_code=400)

    client_id = f"rest_{request.client.host}" if request.client else "rest_default"
    result = predict_sign(req.landmarks, client_id)
    return JSONResponse(result)

class CollectSample(BaseModel):
    label: str
    landmarks: List[float]

def _get_dataset_counts() -> dict:
    """Count samples per label in dataset.csv.
    Returns all labels found in the file (letters + any word gestures already collected),
    pre-seeded with zeros for known CLASSES.
    """
    counts = {c: 0 for c in CLASSES}
    if DATASET_PATH.exists():
        with open(DATASET_PATH, "r", newline="") as f:
            reader = _csv.DictReader(f)
            for row in reader:
                lbl = row.get("label", "").strip().upper()
                if lbl:
                    counts[lbl] = counts.get(lbl, 0) + 1
    return counts

@app.post("/api/collect")
async def collect_sample(sample: CollectSample):
    """
    Save one landmark frame for a given label to dataset.csv.
    Accepts any label — letters (A-Z) or word gestures (HELLO, YES, etc.).
    The label is just uppercased and stored as-is.
    """
    label = sample.label.strip().upper().replace(" ", "_")
    if not label:
        return JSONResponse({"error": "Label cannot be empty"}, status_code=400)
    if len(sample.landmarks) != 126:
        return JSONResponse({"error": f"Expected 126 landmarks (2-hand), got {len(sample.landmarks)}"}, status_code=400)

    file_exists = DATASET_PATH.exists()
    DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(DATASET_PATH, "a", newline="") as f:
        writer = _csv.writer(f)
        if not file_exists:
            header = (
                ["label"]
                + [f"L{ax}_{i}" for i in range(21) for ax in ("x", "y", "z")]
                + [f"R{ax}_{i}" for i in range(21) for ax in ("x", "y", "z")]
            )  # 127 columns: label + 63 left + 63 right
            writer.writerow(header)
        writer.writerow([label] + sample.landmarks)

    return JSONResponse({"ok": True, "label": label})

@app.get("/api/dataset_stats")
def dataset_stats():
    counts = _get_dataset_counts()
    total  = sum(counts.values())
    return JSONResponse({"ok": True, "total": total, "counts": counts})

@app.get("/api/classes")
def get_classes():
    """Return the current class list (letters + word gestures)."""
    if CLASSES_JSON.exists():
        try:
            data = json.loads(CLASSES_JSON.read_text())
            return JSONResponse({"ok": True, **data})
        except Exception:
            pass
    return JSONResponse({
        "ok": True,
        "classes": CLASSES,
        "letter_classes": [c for c in CLASSES if len(c) == 1],
        "word_classes": [c for c in CLASSES if len(c) > 1],
        "num_classes": len(CLASSES),
    })

@app.get("/api/status")
def api_status():
    return JSONResponse({
        "ok":              True,
        "model_loaded":    HAS_MODEL,
        "model_type":      MODEL_TYPE,
        "seq_len":         SEQ_LEN,
        "scaler_loaded":   scaler is not None,
        "normalize":       HAS_NORMALIZE,
        "model_path":      str(MODEL_PATH_LSTM if MODEL_TYPE == "lstm" else MODEL_PATH_DENSE),
        "classes":         CLASSES,
        "num_classes":     len(CLASSES),
        "letter_classes":  [c for c in CLASSES if len(c) == 1],
        "word_classes":    [c for c in CLASSES if len(c) > 1],
        "version":         "4.0.0",
    })

@app.post("/api/reset_buffer")
async def reset_buffer(request: Request):
    """Reset the frame buffer for this client (useful when user stops/restarts camera)."""
    client_id = f"rest_{request.client.host}" if request.client else "rest_default"
    clear_client_buffer(client_id)
    return JSONResponse({"ok": True, "message": "Buffer cleared"})

@app.delete("/api/collect/{label}")
def delete_label(label: str):
    """Delete all samples for a given label (letter or word) from dataset.csv."""
    label = label.strip().upper().replace(" ", "_")
    if not label:
        return JSONResponse({"error": "Label cannot be empty"}, status_code=400)
    if not DATASET_PATH.exists():
        return JSONResponse({"ok": True, "deleted": 0, "label": label})

    with open(DATASET_PATH, "r", newline="") as f:
        rows = list(_csv.DictReader(f))
    header  = list(rows[0].keys()) if rows else []
    kept    = [r for r in rows if r.get("label", "").strip().upper() != label]
    deleted = len(rows) - len(kept)

    with open(DATASET_PATH, "w", newline="") as f:
        writer = _csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        writer.writerows(kept)

    print(f"[DATASET] Deleted {deleted} rows for label '{label}'")
    return JSONResponse({"ok": True, "deleted": deleted, "label": label})

@app.delete("/api/dataset")
def delete_dataset():
    """Wipe the entire dataset.csv."""
    if DATASET_PATH.exists():
        DATASET_PATH.unlink()
        print("[DATASET] Entire dataset deleted.")
    return JSONResponse({"ok": True, "message": "Dataset cleared"})

# ─────────────────────────────────────────────
# Serve Frontend
# ─────────────────────────────────────────────
if FRONTEND_DIR.exists():
    # Serve individual frontend files explicitly (avoids StaticFiles mount conflicts)
    @app.get("/")
    async def index():
        return FileResponse(str(FRONTEND_DIR / "index.html"))

    @app.get("/collect")
    async def collect_page():
        return FileResponse(str(FRONTEND_DIR / "collect.html"))

    @app.get("/style.css")
    async def serve_css():
        return FileResponse(str(FRONTEND_DIR / "style.css"), media_type="text/css")

    @app.get("/script.js")
    async def serve_js():
        return FileResponse(str(FRONTEND_DIR / "script.js"), media_type="application/javascript")

    @app.get("/favicon.ico")
    async def favicon():
        return Response(status_code=204)

    @app.get("/model/hand_landmarker.task")
    async def serve_hand_model():
        """Serve MediaPipe hand model locally — avoids slow storage.googleapis.com CDN."""
        model_file = MODEL_DIR / "hand_landmarker.task"
        if not model_file.exists():
            return JSONResponse({"error": "Model file not found. Run the download script."}, status_code=404)
        return FileResponse(
            str(model_file),
            media_type="application/octet-stream",
            headers={"Cache-Control": "public, max-age=86400"},
        )
else:
    print(f"[WARN] Frontend not found at {FRONTEND_DIR}. Serving API only.")

# ─────────────────────────────────────────────
# Certificate download endpoint (for iOS trust)
# ─────────────────────────────────────────────
CERT_PATH = BASE_DIR / "cert.pem"

@app.get("/cert")
async def download_cert():
    """
    iOS install flow:
      1. Open https://<ip>:8443/cert in Safari
      2. Tap Allow -> Install Profile -> Install
      3. Settings -> General -> About -> Certificate Trust Settings -> Enable
    """
    if CERT_PATH.exists():
        return FileResponse(
            str(CERT_PATH),
            media_type="application/x-x509-ca-cert",
            filename="isl_translator.crt",
        )
    return JSONResponse({"error": "Certificate not found. Run python generate_cert.py first."}, status_code=404)

# ─────────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────────
def get_local_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


if __name__ == "__main__":
    import sys

    USE_TUNNEL = "--tunnel" in sys.argv
    local_ip   = get_local_ip()

    # ── Tunnel mode: always use plain HTTP locally, ngrok adds HTTPS ──
    if USE_TUNNEL:
        PORT = 8080

        print()
        print("=" * 66)
        print("  ASL/ISL Translator -- Backend  v4.0  (TUNNEL MODE)")
        print("=" * 66)
        print(f"  Model : {'LSTM' if MODEL_TYPE == 'lstm' else 'Dense'} "
              f"({'Trained' if HAS_MODEL else 'DEMO mode'})")
        if MODEL_TYPE == "lstm":
            print(f"  Buffer: {SEQ_LEN} frames ({SEQ_LEN/10:.1f}s at 10fps)")
        print()

        try:
            from pyngrok import ngrok, conf
        except ImportError:
            print("  [!] pyngrok not installed. Run: pip install pyngrok")
            input("  Press Enter to exit...")
            sys.exit(1)

        # ── Check if auth token is set, if not ask for it ──
        ngrok_conf = conf.get_default()
        if not ngrok_conf.auth_token:
            print("  ============================================================")
            print("  FIRST-TIME SETUP: You need a free ngrok account")
            print("  ============================================================")
            print()
            print("  1. Go to: https://dashboard.ngrok.com/signup")
            print("     (Sign up free with Google or GitHub)")
            print()
            print("  2. After signing up, copy your authtoken from:")
            print("     https://dashboard.ngrok.com/get-started/your-authtoken")
            print()
            token = input("  Paste your ngrok authtoken here: ").strip()
            if not token:
                print("  [!] No token entered. Cannot start tunnel.")
                input("  Press Enter to exit...")
                sys.exit(1)
            ngrok.set_auth_token(token)
            print("  [OK] Token saved! You won't need to do this again.")
            print()

        print("  Starting ngrok tunnel...")
        try:
            tunnel = ngrok.connect(PORT, "http", bind_tls=True)
            public_url = tunnel.public_url

            print()
            print("  " + "-" * 62)
            print(f"  YOUR UNIVERSAL LINK (works on ALL devices):")
            print()
            print(f"       {public_url}")
            print()
            print("  " + "-" * 62)
            print()
            print("  Open this link on ANY device:")
            print("     PC browser      -> just paste it")
            print("     Android phone   -> paste in Chrome")
            print("     iPhone / iPad   -> paste in Safari")
            print()
            print("  No SSL certs, no firewall, no IP problems!")
            print("  Camera works on ALL platforms automatically.")
            print()
            print(f"  Also available locally: http://localhost:{PORT}")
            print("=" * 66)
            print()
            print("  Keep this window OPEN. Press Ctrl+C to stop.")
            print()

        except Exception as e:
            print(f"  [!] Ngrok tunnel failed: {e}")
            print()
            print("  Common fixes:")
            print("  - Check your internet connection")
            print("  - Your token may be invalid. Reset it with:")
            print("      python -c \"from pyngrok import ngrok; ngrok.set_auth_token('YOUR_TOKEN')\"")
            input("  Press Enter to exit...")
            sys.exit(1)

        uvicorn.run("app:app", host="0.0.0.0", port=PORT, reload=False)

    else:
        # ── Legacy mode: local network with optional SSL ──────────────
        KEY_FILE  = BASE_DIR / "key.pem"
        HAS_SSL   = CERT_PATH.exists() and KEY_FILE.exists()
        PORT      = 8443 if HAS_SSL else 8080
        SCHEME    = "https" if HAS_SSL else "http"
        WS_SCHEME = "wss"   if HAS_SSL else "ws"

        print()
        print("=" * 66)
        print("  ASL/ISL Translator -- Backend  v4.0")
        print("=" * 66)
        print(f"  PC (browser)  : {SCHEME}://localhost:{PORT}")
        print(f"  Mobile (LAN)  : {SCHEME}://{local_ip}:{PORT}")
        print()
        print(f"  Model : {MODEL_TYPE.upper()} "
              f"({'Trained' if HAS_MODEL else 'DEMO mode'})")
        if MODEL_TYPE == "lstm":
            print(f"  Buffer: {SEQ_LEN} frames ({SEQ_LEN/10:.1f}s at 10fps)")
        print()
        if HAS_SSL:
            print("  iOS Safari setup (one-time):")
            print(f"    Step 1 -> Open in Safari: https://{local_ip}:{PORT}/cert")
            print( "    Step 2 -> Tap Allow -> Install Profile -> Install")
            print( "    Step 3 -> Settings -> General -> About ->")
            print( "              Certificate Trust Settings -> Enable ISL Translator")
            print(f"    Step 4 -> Open: https://{local_ip}:{PORT}")
        else:
            print("  No SSL certs found. Run: python generate_cert.py")
            print("  (iOS requires HTTPS for camera access)")
        print()
        print("  💡 TIP: Use  python app.py --tunnel  for a universal link")
        print("          that works on ALL devices without SSL/firewall issues!")
        print("=" * 66)
        print()

        ssl_kwargs = {}
        if HAS_SSL:
            ssl_kwargs = {
                "ssl_keyfile":  str(KEY_FILE),
                "ssl_certfile": str(CERT_PATH),
            }

        uvicorn.run("app:app", host="0.0.0.0", port=PORT, reload=False, **ssl_kwargs)
