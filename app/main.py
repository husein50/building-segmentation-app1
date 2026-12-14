from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
import base64, os, tempfile
import requests
from fastapi import FastAPI, File, HTTPException, UploadFile, Query
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from .inference import BuildingSegmenter, DEFAULT_MODEL_PATH

segmenter = None
load_error = None


def ensure_model_file():
    """Optionally download the exported ONNX model from a public/private model URL."""
    if DEFAULT_MODEL_PATH.exists():
        return
    url = os.getenv("MODEL_URL")
    if not url:
        raise FileNotFoundError("Model file missing. Set MODEL_URL to the direct ONNX file URL.")
    DEFAULT_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    headers = {}
    token = os.getenv("HF_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    response = requests.get(url, headers=headers, timeout=180, stream=True)
    response.raise_for_status()
    tmp = DEFAULT_MODEL_PATH.with_suffix(".download")
    with open(tmp, "wb") as f:
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            if chunk:
                f.write(chunk)
    tmp.replace(DEFAULT_MODEL_PATH)

@asynccontextmanager
async def lifespan(app: FastAPI):
    global segmenter, load_error
    try:
        ensure_model_file()
        segmenter = BuildingSegmenter()
        load_error = None
    except Exception as exc:
        segmenter = None
        load_error = str(exc)
    yield
    segmenter = None

app = FastAPI(title="BuildScope | Building Segmentation", description="Building segmentation powered by the trained U-Net model.", version="1.0.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"), name="static")

@app.get("/", response_class=HTMLResponse)
def home():
    return (Path(__file__).parent / "static" / "index.html").read_text(encoding="utf-8")

@app.get("/health")
def health():
    return {"status": "running"}

@app.get("/ready")
def ready():
    if segmenter is None:
        raise HTTPException(status_code=503, detail={"status": "model_not_loaded", "reason": load_error})
    return {"status": "ready", "runtime": "ONNX Runtime CPU", "image_size": segmenter.image_size}

@app.post("/predict")
async def predict(file: UploadFile = File(...), threshold: float = Query(0.5, ge=0.05, le=0.95), min_area: int = Query(10, ge=0, le=10000)):
    if segmenter is None:
        raise HTTPException(status_code=503, detail="Model is not loaded. Check MODEL_URL and deployment logs.")
    if file.content_type not in {"image/jpeg", "image/png", "image/webp"}:
        raise HTTPException(status_code=415, detail="Upload a JPG, PNG, or WEBP image.")
    raw = await file.read()
    if len(raw) > 12 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Maximum image size is 12 MB.")
    try:
        image = Image.open(BytesIO(raw))
        image.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="The uploaded file is not a valid image.")
    mask, metrics = segmenter.predict(image, threshold=threshold, min_area=min_area)
    mask_pil = Image.fromarray(mask * 255, mode="L")
    mask_buf = BytesIO(); mask_pil.save(mask_buf, format="PNG")
    rgb = image.convert("RGB")
    rgb_array = __import__('numpy').asarray(rgb).copy()
    overlay = rgb_array.copy()
    import numpy as np
    overlay[mask == 1] = (0.48 * overlay[mask == 1] + 0.52 * np.array([38, 210, 160])).astype(np.uint8)
    overlay_buf = BytesIO(); Image.fromarray(overlay).save(overlay_buf, format="PNG")
    return JSONResponse({
        "filename": file.filename,
        "metrics": metrics,
        "mask_png_base64": base64.b64encode(mask_buf.getvalue()).decode("ascii"),
        "overlay_png_base64": base64.b64encode(overlay_buf.getvalue()).decode("ascii")
    })
