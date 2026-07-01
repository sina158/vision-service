# vision-service

> A small, offline-capable computer-vision inference API. Upload an image, get back detected bounding boxes as JSON — or an annotated PNG.

`vision-service` is a FastAPI microservice that runs object detection with **OpenCV Haar cascades**. It needs **no GPU, no model download, and no deep-learning runtime** (no PyTorch/TensorFlow) — the classifiers ship inside the `opencv-python` wheel, so the container starts instantly and runs anywhere. The detector is intentionally behind a tiny interface so you can swap in a **YOLO / ONNX** backend without touching the API layer.

## Features

- `POST /detect` — accepts an image upload, returns JSON `{ model, width, height, count, detections[] }`.
- `POST /detect?annotate=true` — returns the same detection as a PNG with boxes + labels drawn on it.
- Multi-class detection: faces, eyes, full body, cat faces (configurable via `VISION_LABELS`).
- `GET /health` — liveness + active model/labels, handy for Kubernetes/Docker health checks.
- `GET /` — minimal upload form; `GET /docs` — auto-generated OpenAPI (Swagger) UI.
- Fully offline: bundled sample image + cascades mean the test suite runs with no network.
- Consistent JSON schema (including a `confidence` field) so a future YOLO/ONNX backend is a drop-in.

## Tech stack

| Concern            | Choice                                   |
|--------------------|------------------------------------------|
| API framework      | FastAPI + Uvicorn (ASGI)                  |
| Vision / inference | OpenCV (`cv2`) Haar cascade classifiers   |
| Numerics           | NumPy                                     |
| Validation         | Pydantic v2                               |
| Tests              | pytest + Starlette `TestClient`           |
| Packaging          | Docker (python:3.12-slim)                 |

## Architecture

```
        HTTP (multipart image)
                │
                ▼
        ┌──────────────┐     decode (cv2.imdecode)
        │  FastAPI app │────────────────────────────┐
        │  app/main.py │                             ▼
        └──────────────┘                     ┌────────────────┐
                │  detections                │  Detector      │
                │◀───────────────────────────│  (Protocol)    │
                ▼                             │  app/detector  │
        JSON  or  annotated PNG              └────────────────┘
                                                     ▲
                                    default: HaarCascadeDetector
                                    swappable: YOLO / ONNX backend
```

`app/detector.py` defines a `Detector` `Protocol` and a `Detection` dataclass. The API layer (`app/main.py`) only depends on that protocol, so replacing the backend is a one-file change — see [Swapping in a YOLO/ONNX model](#swapping-in-a-yoloonnx-model).

## Setup & run

Requires Python 3.10+.

```bash
git clone https://github.com/sina158/vision-service.git
cd vision-service

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# start the API
uvicorn app.main:app --reload
# → http://localhost:8000  (form)   http://localhost:8000/docs  (Swagger)
```

### Try it

```bash
# JSON detections
curl -F "file=@app/assets/sample.jpg" http://localhost:8000/detect

# annotated image
curl -F "file=@app/assets/sample.jpg" "http://localhost:8000/detect?annotate=true" --output out.png
```

Example JSON response:

```json
{
  "model": "opencv-haar-cascade",
  "width": 512,
  "height": 512,
  "count": 3,
  "detections": [
    { "label": "face", "confidence": 0.6155, "x": 216, "y": 202, "width": 174, "height": 174 },
    { "label": "eye",  "confidence": 0.5074, "x": 308, "y": 246, "width": 44,  "height": 44 },
    { "label": "eye",  "confidence": 0.5111, "x": 240, "y": 238, "width": 54,  "height": 54 }
  ]
}
```

### Offline smoke test (no server needed)

```bash
python scripts/run_sample.py
# prints detections and writes sample_annotated.png
```

## Configuration

| Env var         | Default    | Description                                                   |
|-----------------|------------|---------------------------------------------------------------|
| `VISION_LABELS` | `face,eye` | Comma-separated cascades to run. Options: `face`, `eye`, `full_body`, `cat_face`. |

Copy `.env.example` to `.env` to keep your local settings.

## Tests

```bash
pytest -q
```

The suite covers the detector, the annotation renderer, and every endpoint
(`/health`, JSON `/detect`, annotated `/detect`, and 400 handling for non-image
uploads) using the bundled sample image — all offline.

## Docker

```bash
docker build -t vision-service .
docker run --rm -p 8000:8000 -e VISION_LABELS="face,eye" vision-service
curl -F "file=@app/assets/sample.jpg" http://localhost:8000/detect
```

## Swapping in a YOLO/ONNX model

The API only depends on the `Detector` protocol in `app/detector.py`:

```python
class Detector(Protocol):
    def detect(self, image: np.ndarray) -> list[Detection]: ...
```

To use a real deep-learning model, implement that one method with, e.g.,
`cv2.dnn.readNetFromONNX("yolov8n.onnx")` or `onnxruntime`, return `Detection`
objects (which already carry a real `confidence`), and assign it to `detector`
in `app/main.py`. No changes to the routes, schemas, or tests are required.

## Sample image credit

`app/assets/sample.jpg` is the classic **"Lena"** test image distributed with
[OpenCV](https://github.com/opencv/opencv/blob/master/samples/data/lena.jpg),
widely used for image-processing demos.

## License

MIT — see [LICENSE](LICENSE).
