from __future__ import annotations

import os
import json
import traceback
from fastapi import FastAPI, File, HTTPException, UploadFile, Body, Request
from fastapi.middleware.cors import CORSMiddleware

from .inference import analyze_image, analyze_image_from_base64, analyze_image_from_path, ensure_model_ready


app = FastAPI(title="Emotion Detection API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


def _maybe_print_response(result: dict) -> None:
    if os.getenv("PRINT_RESPONSE", "1") == "1":
        try:
            print(json.dumps(result, ensure_ascii=False))
        except Exception:
            # Fallback best-effort
            print(str(result))


@app.post("/detect")
async def detect_emotion(file: UploadFile = File(...)) -> dict:
    try:
        ensure_model_ready()
        content = await file.read()
        result = analyze_image(content)
        _maybe_print_response(result)
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        detail = {"error": "Internal error", "type": type(e).__name__, "message": str(e)}
        if os.getenv("INCLUDE_TRACEBACK", "0") == "1":
            detail["traceback"] = traceback.format_exc()
        raise HTTPException(status_code=500, detail=detail)


@app.post("/detect-bytes", summary="Detect from raw bytes (application/octet-stream)")
async def detect_emotion_bytes(request: Request) -> dict:
    try:
        ensure_model_ready()
        content = await request.body()
        if not content:
            raise HTTPException(status_code=400, detail="Empty request body")
        result = analyze_image(content)
        _maybe_print_response(result)
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        detail = {"error": "Internal error", "type": type(e).__name__, "message": str(e)}
        if os.getenv("INCLUDE_TRACEBACK", "0") == "1":
            detail["traceback"] = traceback.format_exc()
        raise HTTPException(status_code=500, detail=detail)


@app.post("/detect-json", summary="Detect from JSON: file_path or bytes_base64")
async def detect_emotion_json(payload: dict = Body(...)) -> dict:
    try:
        ensure_model_ready()
        if "file_path" in payload:
            result = analyze_image_from_path(str(payload["file_path"]))
            _maybe_print_response(result)
            return result
        if "bytes_base64" in payload:
            result = analyze_image_from_base64(str(payload["bytes_base64"]))
            _maybe_print_response(result)
            return result
        raise HTTPException(status_code=400, detail="Provide file_path or bytes_base64")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        detail = {"error": "Internal error", "type": type(e).__name__, "message": str(e)}
        if os.getenv("INCLUDE_TRACEBACK", "0") == "1":
            detail["traceback"] = traceback.format_exc()
        raise HTTPException(status_code=500, detail=detail)


