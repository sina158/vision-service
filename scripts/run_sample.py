"""Run detection on the bundled sample image and write an annotated copy.

Usage:
    python scripts/run_sample.py [input_image] [output_image]

With no arguments it uses app/assets/sample.jpg and writes sample_annotated.png.
This is a convenient offline smoke test that needs no running server.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.detector import HaarCascadeDetector, annotate  # noqa: E402


def main() -> int:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "app" / "assets" / "sample.jpg"
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "sample_annotated.png"

    image = cv2.imread(str(src))
    if image is None:
        print(f"error: could not read image at {src}", file=sys.stderr)
        return 1

    detector = HaarCascadeDetector(labels=["face", "eye"])
    detections = detector.detect(image)

    print(f"Detected {len(detections)} object(s) in {src.name}:")
    for d in detections:
        print(
            f"  - {d.label:9s} conf={d.confidence:.2f} "
            f"box=({d.x},{d.y},{d.width},{d.height})"
        )

    cv2.imwrite(str(dst), annotate(image, detections))
    print(f"Annotated image written to {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
