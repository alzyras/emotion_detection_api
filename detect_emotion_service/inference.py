from __future__ import annotations

import functools
import os
from pathlib import Path
import base64
from typing import Any, Dict, List, Tuple
import requests

import cv2
import numpy as np
import onnxruntime as ort


EMOTION_LABELS: List[str] = [
    "neutral",
    "happiness",
    "surprise",
    "sadness",
    "anger",
    "disgust",
    "fear",
    "contempt",
]


def _candidate_model_paths() -> List[Path]:
    candidates: List[Path] = []
    # Highest priority: explicit MODEL_PATH
    model_path_env = os.getenv("MODEL_PATH")
    if model_path_env:
        candidates.append(Path(model_path_env).expanduser().resolve())
    # Next: explicit models directory via env
    cache_dir_env = os.getenv("MODEL_CACHE_DIR")
    if cache_dir_env:
        candidates.append(Path(cache_dir_env).expanduser().resolve() / "emotion-ferplus-8.onnx")
    # Docker image default
    candidates.append(Path("/app/models/emotion-ferplus-8.onnx"))
    # Repo root common locations
    cwd = Path.cwd()
    candidates.append(cwd / "models" / "emotion-ferplus-8.onnx")
    candidates.append(cwd / "emotion-ferplus-8.onnx")
    # Package-adjacent models folder (if running from installed package)
    candidates.append(Path(__file__).resolve().parent.parent / "models" / "emotion-ferplus-8.onnx")
    return candidates


def _resolve_existing_model_path() -> Path:
    for p in _candidate_model_paths():
        try:
            if p.exists() and p.is_file() and p.stat().st_size > 0:
                return p
        except Exception:
            continue
    raise FileNotFoundError(
        "Model file 'emotion-ferplus-8.onnx' not found. Set MODEL_PATH or place it in one of: "
        "/app/models, ./models, project root."
    )


# Model download functionality removed to avoid complexity
# Models should be provided locally


@functools.lru_cache(maxsize=1)
def _get_session() -> ort.InferenceSession:
    model_path = _resolve_existing_model_path()
    providers = [
        ("CUDAExecutionProvider", {}),
        ("CPUExecutionProvider", {}),
    ]
    try:
        session = ort.InferenceSession(model_path.as_posix(), providers=[p[0] for p in providers])
    except Exception:
        session = ort.InferenceSession(model_path.as_posix(), providers=["CPUExecutionProvider"])
    return session


@functools.lru_cache(maxsize=1)
def _get_face_detector() -> cv2.CascadeClassifier:
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    return cv2.CascadeClassifier(cascade_path)


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x)
    e = np.exp(x)
    return e / np.sum(e)


def detect_faces(image_bgr: np.ndarray) -> List[Tuple[int, int, int, int]]:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    faces = _get_face_detector().detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48))
    return [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in faces]


 


def _prepare_ferplus_input(face_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
    # FER+ model expects raw pixel values in range [0, 255] as float32
    arr = resized.astype(np.float32)
    arr = np.expand_dims(np.expand_dims(arr, axis=0), axis=0)  # (1,1,64,64)
    return arr


def classify_emotion(face_bgr: np.ndarray) -> Dict[str, Any]:
    session = _get_session()
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    inp = _prepare_ferplus_input(face_bgr)
    pred = session.run([output_name], {input_name: inp})[0].squeeze()
    # Some FER+ ONNX exports already output probabilities.
    # Use as-is if they look like a valid distribution; otherwise apply softmax.
    if pred.ndim != 1:
        pred = pred.reshape(-1)
    if np.all(pred >= 0) and np.isclose(float(np.sum(pred)), 1.0, atol=1e-3):
        probs = pred.astype(np.float32)
    else:
        probs = _softmax(pred.astype(np.float32))
    scores = {label: float(probs[idx]) for idx, label in enumerate(EMOTION_LABELS)}
    top_emotion = max(scores.items(), key=lambda kv: kv[1])[0]
    return {"scores": scores, "top_emotion": top_emotion}


def analyze_image(image_bytes: bytes) -> Dict[str, Any]:
    np_arr = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Invalid image bytes")

    faces = detect_faces(image)
    results: List[Dict[str, Any]] = []
    if not faces:
        # Fallback: classify the whole image if no face detected
        results.append({
            "box": None,
            **classify_emotion(image),
        })
        return {"faces": results}

    for (x, y, w, h) in faces:
        face_roi = image[y : y + h, x : x + w]
        emo = classify_emotion(face_roi)
        results.append({
            "box": {"x": x, "y": y, "w": w, "h": h},
            **emo,
        })

    return {"faces": results}


def analyze_image_from_path(path: str) -> Dict[str, Any]:
    p = Path(path)
    if not p.exists() or not p.is_file():
        raise ValueError("File path does not exist or is not a file")
    image = cv2.imread(p.as_posix(), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Failed to read image from path")
    faces = detect_faces(image)
    results: List[Dict[str, Any]] = []
    if not faces:
        results.append({"box": None, **classify_emotion(image)})
        return {"faces": results}
    for (x, y, w, h) in faces:
        face_roi = image[y : y + h, x : x + w]
        emo = classify_emotion(face_roi)
        results.append({"box": {"x": x, "y": y, "w": w, "h": h}, **emo})
    return {"faces": results}


def analyze_image_from_base64(b64: str) -> Dict[str, Any]:
    try:
        if "," in b64:
            b64 = b64.split(",", 1)[1]
        data = base64.b64decode(b64)
    except Exception as e:
        raise ValueError("Invalid base64 content") from e
    return analyze_image(data)



def ensure_model_ready() -> None:
    # Initialize the session which loads local model
    _get_session()

