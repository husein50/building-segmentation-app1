from pathlib import Path
import os, time
import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = Path(os.getenv("MODEL_PATH", str(BASE_DIR / "artifacts" / "building_unet.onnx")))

class BuildingSegmenter:
    def __init__(self, model_path: Path = DEFAULT_MODEL_PATH):
        if not model_path.exists():
            raise FileNotFoundError(f"ONNX model not found: {model_path}. Set MODEL_URL or place it in artifacts/building_unet.onnx")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(os.getenv("ORT_THREADS", "2"))
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        shape = self.session.get_inputs()[0].shape
        self.image_size = int(shape[-1]) if isinstance(shape[-1], int) else 256

    def predict(self, image: Image.Image, threshold: float = 0.5, min_area: int = 10):
        original = image.convert("RGB")
        width, height = original.size
        resized = original.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
        array = np.asarray(resized, dtype=np.float32) / 255.0
        tensor = np.transpose(array, (2, 0, 1))[None, ...].astype(np.float32)
        start = time.perf_counter()
        logits = self.session.run([self.output_name], {self.input_name: tensor})[0]
        probabilities = 1.0 / (1.0 + np.exp(-np.clip(logits, -80, 80)))
        small_mask = (probabilities[0, 0] >= threshold).astype(np.uint8)
        elapsed_ms = (time.perf_counter() - start) * 1000
        mask = cv2.resize(small_mask, (width, height), interpolation=cv2.INTER_NEAREST)

        # Match the notebook's post-processing: 3x3 opening, then remove tiny components.
        kernel = np.ones((3, 3), np.uint8)
        opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
        keep = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= min_area]
        cleaned = np.isin(labels, keep).astype(np.uint8)
        component_areas = [int(stats[i, cv2.CC_STAT_AREA]) for i in keep]
        pixels = int(cleaned.sum())
        total = int(cleaned.size)
        return cleaned, {
            "image_width": width,
            "image_height": height,
            "building_area_pixels": pixels,
            "building_area_percentage": round(pixels / total * 100.0, 3) if total else 0.0,
            "building_count": len(keep),
            "component_areas_pixels": component_areas,
            "inference_time_ms": round(elapsed_ms, 2),
            "threshold": threshold,
            "minimum_component_area_pixels": min_area,
            "area_note": "Pixel-area percentage only; not physical area in square meters.",
            "count_note": "Connected components are an approximate building count; touching buildings may be counted as one."
        }
