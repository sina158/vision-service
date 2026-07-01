"""FastAPI application exposing the vision inference API."""

from __future__ import annotations

import io
import os

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, Response

from . import __version__
from .detector import HaarCascadeDetector, annotate
from .schemas import Box, DetectResponse, HealthResponse

MODEL_NAME = "opencv-haar-cascade"

# Labels are configurable at deploy time, e.g. VISION_LABELS="face,eye,full_body".
_labels_env = os.getenv("VISION_LABELS", "face,eye")
_labels = [l.strip() for l in _labels_env.split(",") if l.strip()]

app = FastAPI(
    title="vision-service",
    version=__version__,
    description=(
        "Offline computer-vision inference API. Detects objects in an uploaded "
        "image using OpenCV Haar cascades (no torch, no model download). "
        "The detector backend is swappable for a YOLO/ONNX model."
    ),
)

detector = HaarCascadeDetector(labels=_labels)


def _decode_upload(raw: bytes) -> np.ndarray:
    """Decode raw upload bytes into a BGR image, raising 400 on bad input."""
    if not raw:
        raise HTTPException(status_code=400, detail="Empty request body")
    arr = np.frombuffer(raw, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(
            status_code=400,
            detail="Could not decode image. Send a valid JPEG/PNG/BMP file.",
        )
    return image


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        version=__version__, model=MODEL_NAME, labels=detector.labels
    )


@app.post("/detect", response_model=DetectResponse)
async def detect(
    file: UploadFile = File(..., description="Image file (JPEG/PNG/BMP)"),
    annotate_image: bool = Query(
        False,
        alias="annotate",
        description="If true, return an annotated PNG instead of JSON.",
    ),
):
    """Detect objects in an uploaded image.

    Returns JSON boxes by default. Pass ``?annotate=true`` to get back a PNG
    with the boxes drawn on it.
    """
    raw = await file.read()
    image = _decode_upload(raw)
    detections = detector.detect(image)

    if annotate_image:
        rendered = annotate(image, detections)
        ok, buf = cv2.imencode(".png", rendered)
        if not ok:
            raise HTTPException(status_code=500, detail="Failed to encode annotation")
        return Response(content=buf.tobytes(), media_type="image/png")

    h, w = image.shape[:2]
    return DetectResponse(
        model=MODEL_NAME,
        width=w,
        height=h,
        count=len(detections),
        detections=[Box(**d.to_dict()) for d in detections],
    )


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return f"""<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>vision-service</title>
<style>
  body {{ font-family: system-ui, sans-serif; max-width: 640px; margin: 3rem auto; padding: 0 1rem; }}
  code {{ background:#f2f2f2; padding:2px 5px; border-radius:4px; }}
  a {{ color:#0b7; }}
</style></head>
<body>
  <h1>vision-service</h1>
  <p>Offline computer-vision inference API (OpenCV Haar cascades, v{__version__}).</p>
  <p>Active labels: <code>{", ".join(detector.labels)}</code></p>
  <form action="/detect?annotate=true" method="post" enctype="multipart/form-data">
    <input type="file" name="file" accept="image/*" required>
    <button type="submit">Detect &amp; annotate</button>
  </form>
  <p>Or use the JSON API:</p>
  <pre>curl -F "file=@app/assets/sample.jpg" http://localhost:8000/detect</pre>
  <p>Interactive docs: <a href="/docs">/docs</a></p>
</body>
</html>"""
