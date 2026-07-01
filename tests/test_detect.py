"""End-to-end tests for the vision-service API.

These run fully offline: the sample image ships in the repo and the Haar
cascades ship inside the opencv-python wheel.
"""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.detector import HaarCascadeDetector, annotate
from app.main import app

SAMPLE = Path(__file__).resolve().parents[1] / "app" / "assets" / "sample.jpg"


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(app)


def test_sample_image_exists():
    assert SAMPLE.is_file(), f"sample image missing at {SAMPLE}"


def test_detector_finds_face_in_sample():
    image = cv2.imread(str(SAMPLE))
    assert image is not None
    detector = HaarCascadeDetector(labels=["face"])
    detections = detector.detect(image)
    assert any(d.label == "face" for d in detections), "no face detected in sample"
    face = next(d for d in detections if d.label == "face")
    assert face.width > 0 and face.height > 0
    assert 0.0 <= face.confidence <= 1.0


def test_unknown_label_rejected():
    with pytest.raises(ValueError):
        HaarCascadeDetector(labels=["banana"])


def test_annotate_preserves_shape():
    image = cv2.imread(str(SAMPLE))
    detector = HaarCascadeDetector(labels=["face"])
    out = annotate(image, detector.detect(image))
    assert out.shape == image.shape
    # annotation should actually change some pixels (boxes were drawn)
    assert not np.array_equal(out, image)


def test_health_endpoint(client: TestClient):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "face" in body["labels"]


def test_detect_endpoint_json(client: TestClient):
    with SAMPLE.open("rb") as fh:
        resp = client.post("/detect", files={"file": ("sample.jpg", fh, "image/jpeg")})
    assert resp.status_code == 200
    body = resp.json()
    assert body["model"] == "opencv-haar-cascade"
    assert body["width"] == 512 and body["height"] == 512
    assert body["count"] == len(body["detections"])
    assert body["count"] >= 1
    labels = {d["label"] for d in body["detections"]}
    assert "face" in labels


def test_detect_endpoint_annotated_png(client: TestClient):
    with SAMPLE.open("rb") as fh:
        resp = client.post(
            "/detect?annotate=true",
            files={"file": ("sample.jpg", fh, "image/jpeg")},
        )
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "image/png"
    decoded = cv2.imdecode(
        np.frombuffer(resp.content, np.uint8), cv2.IMREAD_COLOR
    )
    assert decoded is not None and decoded.shape[0] > 0


def test_detect_rejects_non_image(client: TestClient):
    resp = client.post(
        "/detect", files={"file": ("bad.txt", io.BytesIO(b"not an image"), "text/plain")}
    )
    assert resp.status_code == 400
