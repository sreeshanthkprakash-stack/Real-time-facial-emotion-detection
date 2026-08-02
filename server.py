from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import numpy as np
import cv2
import os
import time
import hashlib
import hmac
import json
import requests as http_requests
from collections import deque
from keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # open during development — tighten for production
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─────────────────────────────────────────────────────────────────────────────
# Emotion detection setup
# ─────────────────────────────────────────────────────────────────────────────
EMOTION_LABELS  = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']
WINDOW_SECONDS  = 10        # seconds to collect frames for one scan
LOCK_DURATION   = 0        # emotion is held for this long

BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH   = os.path.join(BASE_DIR, 'FER', 'open_cv', 'model_78.h5')
WEIGHTS_PATH = os.path.join(BASE_DIR, 'model_weights_78.h5')

print("Loading model...")
classifier   = load_model(MODEL_PATH)
classifier.load_weights(WEIGHTS_PATH)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
print("Model ready.")

prediction_buffer: deque = deque()
window_start_time: float = time.time()

# ── Emotion lock state ────────────────────────────────────────────────────────
locked_emotion: Optional[str] = None
locked_scores:  dict          = {}
locked_conf:    float         = 0.0
lock_until:     float         = 0.0


def flush_old_entries():
    cutoff = time.time() - WINDOW_SECONDS
    while prediction_buffer and prediction_buffer[0][0] < cutoff:
        prediction_buffer.popleft()


def get_dominant_emotion():
    if not prediction_buffer:
        return None, 0.0, {}
    all_preds = np.array([p for _, p in prediction_buffer])
    avg_preds = np.mean(all_preds, axis=0)
    scores    = {label: round(float(avg_preds[i]) * 100, 1) for i, label in enumerate(EMOTION_LABELS)}
    top_index = int(np.argmax(avg_preds))
    return EMOTION_LABELS[top_index], round(float(avg_preds[top_index]) * 100, 1), scores


# ─────────────────────────────────────────────────────────────────────────────
# Emotion detection routes
# ─────────────────────────────────────────────────────────────────────────────

@app.post("/predict")
async def predict(image: UploadFile = File(...)):
    global window_start_time, locked_emotion, locked_scores, locked_conf, lock_until

    now = time.time()

    # ── If emotion is locked, skip scanning and return the locked state ───────
    if locked_emotion and now < lock_until:
        lock_remaining = round(lock_until - now, 1)

        raw   = await image.read()
        arr   = np.frombuffer(raw, np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        face_data = None

        if frame is not None:
            img_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces    = face_cascade.detectMultiScale(img_gray, scaleFactor=1.3, minNeighbors=5)
            if len(faces) > 0:
                (x, y, w, h) = max(faces, key=lambda f: f[2] * f[3])
                face_data = {"x": int(x), "y": int(y), "w": int(w), "h": int(h)}

        return {
            "status":         "locked",
            "emotion":        locked_emotion,
            "confidence":     locked_conf,
            "scores":         locked_scores,
            "face":           face_data,
            "time_remaining": 0,
            "lock_remaining": lock_remaining,
        }

    # ── Lock expired (or never set) — proceed with normal scanning ────────────
    raw   = await image.read()
    arr   = np.frombuffer(raw, np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)

    if frame is None:
        return {"error": "Could not decode image"}

    img_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces    = face_cascade.detectMultiScale(img_gray, scaleFactor=1.3, minNeighbors=5)
    face_data = None

    if len(faces) > 0:
        (x, y, w, h) = max(faces, key=lambda f: f[2] * f[3])
        roi_gray = img_gray[y:y + h, x:x + w]
        roi_gray = cv2.resize(roi_gray, (48, 48), interpolation=cv2.INTER_AREA)
        roi      = roi_gray.astype('float') / 255.0
        roi      = img_to_array(roi)
        roi      = np.expand_dims(roi, axis=0)
        predictions = classifier.predict(roi, verbose=0)[0]
        prediction_buffer.append((time.time(), predictions))
        face_data = {"x": int(x), "y": int(y), "w": int(w), "h": int(h)}

    flush_old_entries()

    elapsed        = now - window_start_time
    time_remaining = max(0.0, round(WINDOW_SECONDS - elapsed, 1))

    if elapsed >= WINDOW_SECONDS:
        dominant_emotion, dominant_confidence, scores = get_dominant_emotion()
        prediction_buffer.clear()
        window_start_time = now

        if dominant_emotion:
            locked_emotion = dominant_emotion
            locked_conf    = dominant_confidence
            locked_scores  = scores
            lock_until     = now + LOCK_DURATION
            print(f"[Lock] Emotion '{dominant_emotion}' locked for {LOCK_DURATION}s "
                  f"(until {time.strftime('%H:%M:%S', time.localtime(lock_until))})")

            try:
                _apply_bulb_for_emotion(dominant_emotion)
            except Exception as e:
                print(f"[Bulb] Failed to apply emotion lighting: {e}")

        return {
            "status":         "result",
            "emotion":        dominant_emotion,
            "confidence":     dominant_confidence,
            "scores":         scores,
            "face":           face_data,
            "time_remaining": 0,
            "lock_remaining": LOCK_DURATION,
        }

    # ── Still collecting frames within the 10-second window ──────────────────
    if len(faces) > 0:
        live_preds  = prediction_buffer[-1][1]
        live_idx    = int(np.argmax(live_preds))
        live_top    = EMOTION_LABELS[live_idx]
        live_conf   = round(float(live_preds[live_idx]) * 100, 1)
        live_scores = {label: round(float(live_preds[i]) * 100, 1) for i, label in enumerate(EMOTION_LABELS)}
    else:
        live_top, live_conf, live_scores = None, 0.0, {}

    return {
        "status":         "collecting",
        "emotion":        live_top,
        "confidence":     live_conf,
        "scores":         live_scores,
        "face":           face_data,
        "time_remaining": time_remaining,
        "lock_remaining": 0,
    }


@app.post("/rescan")
def force_rescan():
    """Immediately expire the emotion lock so the next /predict starts fresh."""
    global lock_until, locked_emotion, locked_scores, locked_conf, window_start_time
    lock_until        = 0.0
    locked_emotion    = None
    locked_scores     = {}
    locked_conf       = 0.0
    window_start_time = time.time()
    prediction_buffer.clear()
    print("[Rescan] Lock cleared — next predict call starts a fresh scan")
    return {"ok": True, "message": "Lock cleared. Scanning will restart on next frame."}


@app.get("/lock_status")
def lock_status():
    """Returns the current lock state — useful for dashboard polling."""
    now       = time.time()
    remaining = max(0.0, round(lock_until - now, 1)) if locked_emotion else 0.0
    return {
        "locked":         locked_emotion is not None and now < lock_until,
        "emotion":        locked_emotion,
        "lock_remaining": remaining,
        "lock_duration":  LOCK_DURATION,
    }


@app.get("/health")
def health():
    return {"status": "ok"}


# ─────────────────────────────────────────────────────────────────────────────
# Tuya Smart Bulb Integration
# ─────────────────────────────────────────────────────────────────────────────
TUYA_BASE_URL = "https://openapi.tuyain.com"   # India data center
CLIENT_ID     = "yajssuah4htvchk3p9w5"
CLIENT_SECRET = "faef9d5a465b461f9d007e647ad4c891"
DEVICE_ID     = "d77e8494faa3bedbcflukw"

_token_cache: dict = {"token": None, "expires_at": 0.0}

# Emotion → HSV mapping (h: 0-360, s: 0-1000, v: 0-1000)
EMOTION_BULB_MAP = {
    "Happy":    {"h": 60,  "s": 900,  "v": 900},   # warm gold
    "Sad":      {"h": 240, "s": 700,  "v": 300},   # soft blue, dim
    "Angry":    {"h": 0,   "s": 1000, "v": 800},   # intense red
    "Fear":     {"h": 270, "s": 800,  "v": 200},   # deep indigo, very dim
    "Surprise": {"h": 180, "s": 900,  "v": 1000},  # bright cyan
    "Disgust":  {"h": 120, "s": 600,  "v": 400},   # muted green
    "Neutral":  {"h": 30,  "s": 200,  "v": 600},   # warm white
}


def _tuya_sign(method: str, path: str, body_str: str, token: str) -> tuple[str, str]:
    ts           = str(int(time.time() * 1000))
    content_hash = hashlib.sha256(body_str.encode()).hexdigest()
    str_to_sign  = "\n".join([method, content_hash, "", path])
    message      = CLIENT_ID + (token or "") + ts + str_to_sign
    sign         = hmac.new(CLIENT_SECRET.encode(), message.encode(), hashlib.sha256).hexdigest().upper()
    return ts, sign


def _get_tuya_token() -> str:
    now = time.time()
    if _token_cache["token"] and now < _token_cache["expires_at"]:
        return _token_cache["token"]

    path     = "/v1.0/token?grant_type=1"
    ts, sign = _tuya_sign("GET", path, "", "")
    headers  = {
        "client_id":   CLIENT_ID,
        "sign":        sign,
        "t":           ts,
        "sign_method": "HMAC-SHA256",
    }

    try:
        resp = http_requests.get(TUYA_BASE_URL + path, headers=headers, timeout=5)
        full = resp.json()
    except Exception as e:
        raise RuntimeError(f"[Tuya] Network error reaching {TUYA_BASE_URL}: {e}")

    print(f"[Tuya] Token response: {full}")

    if not full.get("success", False):
        code = full.get("code", "unknown")
        msg  = full.get("msg",  "unknown")
        hint = {
            1004: "Invalid client_id — check your Access ID in Tuya IoT console",
            1005: "Invalid sign — wrong CLIENT_SECRET or system clock is off",
            2406: "Wrong data center — change TUYA_BASE_URL to match your project region",
            1010: "Token invalid — re-check credentials",
        }.get(code, "Check your Tuya IoT project credentials and region")
        raise RuntimeError(f"[Tuya] Auth failed | code={code} | msg={msg} | hint={hint}")

    result = full.get("result", {})

    if "access_token" not in result:
        raise RuntimeError(f"[Tuya] No access_token in result — full response: {full}")

    _token_cache["token"]      = result["access_token"]
    _token_cache["expires_at"] = now + result.get("expire_time", 7200) - 60
    return _token_cache["token"]


def _send_tuya_commands(commands: list) -> dict:
    token    = _get_tuya_token()
    path     = f"/v1.0/devices/{DEVICE_ID}/commands"
    body     = json.dumps({"commands": commands})
    ts, sign = _tuya_sign("POST", path, body, token)
    headers  = {
        "client_id":    CLIENT_ID,
        "access_token": token,
        "sign":         sign,
        "t":            ts,
        "sign_method":  "HMAC-SHA256",
        "Content-Type": "application/json",
    }
    resp   = http_requests.post(TUYA_BASE_URL + path, headers=headers, data=body, timeout=5)
    result = resp.json()
    print(f"[Tuya] Command response: {result}")
    return result


def _apply_bulb_for_emotion(emotion: str, brightness_pct: Optional[int] = None):
    """Apply emotion-based color + brightness to the Wipro bulb."""
    cfg = dict(EMOTION_BULB_MAP.get(emotion, EMOTION_BULB_MAP["Neutral"]))
    if brightness_pct is not None:
        cfg["v"] = int(brightness_pct / 100 * 1000)

    commands = [
        {"code": "switch_led",     "value": True},
        {"code": "work_mode",      "value": "colour"},
        {"code": "colour_data_v2", "value": cfg},
    ]
    result = _send_tuya_commands(commands)
    print(f"[Bulb] emotion={emotion} cfg={cfg} → {result}")
    return result


def _hex_to_hsv(hex_color: str) -> dict:
    """Convert #RRGGBB → Tuya HSV dict (h: 0-360, s: 0-1000, v: 0-1000)."""
    hex_color = hex_color.lstrip("#")
    r, g, b   = (int(hex_color[i:i+2], 16) / 255.0 for i in (0, 2, 4))
    mx, mn    = max(r, g, b), min(r, g, b)
    d         = mx - mn
    v         = mx
    s         = 0.0 if mx == 0 else d / mx
    h         = 0.0
    if d != 0:
        if mx == r:   h = ((g - b) / d + (6 if g < b else 0)) / 6
        elif mx == g: h = ((b - r) / d + 2) / 6
        else:         h = ((r - g) / d + 4) / 6
    return {
        "h": round(h * 360),
        "s": round(s * 1000),
        "v": round(v * 1000),
    }


# ── Pydantic models ───────────────────────────────────────────────────────────

class BulbRequest(BaseModel):
    emotion:    Optional[str]  = None
    brightness: Optional[int]  = None
    override:   Optional[bool] = False


class ColorRequest(BaseModel):
    hex_color:  str
    brightness: Optional[int] = 60


# ── Bulb routes ───────────────────────────────────────────────────────────────

@app.post("/bulb/update")
def bulb_update(req: BulbRequest):
    """
    Emotion-driven update OR manual brightness override.
      - Emotion mode:    { "emotion": "Happy" }
      - Brightness only: { "brightness": 75, "override": true }
      - Both:            { "emotion": "Happy", "brightness": 80 }
    """
    try:
        if req.override and req.brightness is not None and not req.emotion:
            # Pure brightness override — keep current color, just change brightness
            val    = int(req.brightness / 100 * 1000)
            result = _send_tuya_commands([
                {"code": "switch_led",      "value": True},
                {"code": "work_mode",       "value": "white"},
                {"code": "bright_value_v2", "value": val},
            ])
        elif req.emotion:
            result = _apply_bulb_for_emotion(req.emotion, req.brightness)
        else:
            return {"ok": False, "error": "Provide emotion or brightness"}
        return {"ok": True, "tuya": result}
    except Exception as e:
        print(f"[Bulb] Error: {e}")
        return {"ok": False, "error": str(e)}


@app.post("/bulb/color")
def bulb_color(req: ColorRequest):
    """
    Manual color picker override.
    POST { "hex_color": "#FFD700", "brightness": 80 }
    Accepts any hex color from the frontend color picker swatches or
    free color input, converts to Tuya HSV and sends to the Wipro bulb.
    """
    try:
        hsv      = _hex_to_hsv(req.hex_color)
        # Override V (brightness) from request so slider stays in sync
        hsv["v"] = round(req.brightness / 100 * 1000)

        result = _send_tuya_commands([
            {"code": "switch_led",     "value": True},
            {"code": "work_mode",      "value": "colour"},
            {"code": "colour_data_v2", "value": hsv},
        ])
        print(f"[Bulb] Manual color={req.hex_color} brightness={req.brightness}% hsv={hsv} → {result}")
        return {"ok": True, "hsv": hsv, "tuya": result}
    except Exception as e:
        print(f"[Bulb] Color error: {e}")
        return {"ok": False, "error": str(e)}


@app.get("/bulb/settings")
def bulb_settings():
    """Returns the emotion → bulb HSV mapping for frontend reference."""
    return EMOTION_BULB_MAP


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)