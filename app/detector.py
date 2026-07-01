"""Detector abstraction.

The default implementation uses OpenCV's bundled Haar cascade classifiers, so
the service runs fully offline with no model download and no heavyweight deep
learning runtime (no torch/tensorflow). The ``Detector`` protocol is deliberately
tiny so it can be swapped for a YOLO / ONNX backend without touching the API
layer -- see the README for how to plug in ``cv2.dnn`` or ``onnxruntime``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, asdict
from typing import Protocol

import cv2
import numpy as np


@dataclass(frozen=True)
class Detection:
    """A single detected object."""

    label: str
    confidence: float
    # Bounding box in absolute pixel coordinates: x, y (top-left), width, height.
    x: int
    y: int
    width: int
    height: int

    def to_dict(self) -> dict:
        return asdict(self)


class Detector(Protocol):
    """Minimal detector interface. Swap in any backend that satisfies this."""

    def detect(self, image: np.ndarray) -> list[Detection]:
        ...


# Cascades bundled with the opencv-python wheel. Each entry maps a friendly
# label to a cascade file name shipped in ``cv2.data.haarcascades``.
_CASCADE_FILES: dict[str, str] = {
    "face": "haarcascade_frontalface_default.xml",
    "eye": "haarcascade_eye.xml",
    "full_body": "haarcascade_fullbody.xml",
    "cat_face": "haarcascade_frontalcatface.xml",
}


class HaarCascadeDetector:
    """Offline object detector backed by OpenCV Haar cascades.

    Parameters
    ----------
    labels:
        Which cascades to run. Defaults to face + eye detection. Unknown labels
        raise ``ValueError`` at construction time.
    scale_factor, min_neighbors, min_size:
        Standard ``detectMultiScale`` tuning parameters.
    """

    def __init__(
        self,
        labels: list[str] | None = None,
        scale_factor: float = 1.1,
        min_neighbors: int = 5,
        min_size: tuple[int, int] = (30, 30),
    ) -> None:
        labels = labels or ["face", "eye"]
        unknown = [l for l in labels if l not in _CASCADE_FILES]
        if unknown:
            raise ValueError(
                f"Unknown labels {unknown}. Available: {sorted(_CASCADE_FILES)}"
            )

        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.min_size = min_size
        self._classifiers: dict[str, cv2.CascadeClassifier] = {}
        for label in labels:
            path = os.path.join(cv2.data.haarcascades, _CASCADE_FILES[label])
            classifier = cv2.CascadeClassifier(path)
            if classifier.empty():
                raise RuntimeError(f"Failed to load cascade for '{label}' at {path}")
            self._classifiers[label] = classifier

    @property
    def labels(self) -> list[str]:
        return list(self._classifiers)

    def detect(self, image: np.ndarray) -> list[Detection]:
        """Run every configured cascade over ``image`` (a BGR numpy array)."""
        if image is None or image.size == 0:
            raise ValueError("Empty image passed to detector")

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)

        detections: list[Detection] = []
        for label, classifier in self._classifiers.items():
            boxes = classifier.detectMultiScale(
                gray,
                scaleFactor=self.scale_factor,
                minNeighbors=self.min_neighbors,
                minSize=self.min_size,
            )
            for (x, y, w, h) in boxes:
                # Haar cascades don't emit a probability; we surface a proxy
                # confidence derived from box area so downstream consumers get a
                # consistent schema with DNN backends.
                detections.append(
                    Detection(
                        label=label,
                        confidence=_area_confidence(w, h, image.shape),
                        x=int(x),
                        y=int(y),
                        width=int(w),
                        height=int(h),
                    )
                )
        return detections


def _area_confidence(w: int, h: int, shape: tuple[int, ...]) -> float:
    """A stable [0.5, 0.99] proxy score based on relative box size.

    Haar cascades are binary detectors, so this is not a true probability. It
    gives clients a monotonic ranking signal and keeps the JSON schema aligned
    with confidence-producing backends (YOLO/ONNX).
    """
    img_h, img_w = shape[0], shape[1]
    frac = (w * h) / float(img_w * img_h)
    return round(min(0.99, 0.5 + frac), 4)


# Palette for annotation, one BGR colour per label.
_COLOURS: dict[str, tuple[int, int, int]] = {
    "face": (0, 200, 0),
    "eye": (255, 128, 0),
    "full_body": (0, 128, 255),
    "cat_face": (200, 0, 200),
}


def annotate(image: np.ndarray, detections: list[Detection]) -> np.ndarray:
    """Return a copy of ``image`` with boxes + labels drawn on it."""
    out = image.copy()
    for det in detections:
        colour = _COLOURS.get(det.label, (0, 0, 255))
        cv2.rectangle(
            out, (det.x, det.y), (det.x + det.width, det.y + det.height), colour, 2
        )
        caption = f"{det.label} {det.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        y_text = max(det.y - 6, th + 4)
        cv2.rectangle(
            out, (det.x, y_text - th - 4), (det.x + tw + 4, y_text + 2), colour, -1
        )
        cv2.putText(
            out,
            caption,
            (det.x + 2, y_text),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return out
