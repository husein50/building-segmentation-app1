# BuildScope — U-Net Building Segmentation

A complete FastAPI + responsive frontend application. The inference service uses ONNX Runtime CPU, not PyTorch, to reduce deployment size and memory. It loads the trained model once at startup and never trains.

## Model export (run in Colab after training finishes)

```python
!pip -q install onnx
from google.colab import drive
drive.mount('/content/drive')
import os, torch
from pathlib import Path

save_dir = Path('/content/drive/MyDrive/Building_Segmentation')
save_dir.mkdir(parents=True, exist_ok=True)
best_model.eval()
torch.save({
    'model_state_dict': best_model.state_dict(),
    'image_size': IMAGE_SIZE,
    'input_channels': 3,
    'output_channels': 1,
    'best_loss': best_loss_name,
    'threshold': 0.5
}, save_dir / 'building_unet.pth')
dummy = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE, device=DEVICE)
onnx_path = save_dir / 'building_unet.onnx'
with torch.no_grad():
    torch.onnx.export(
        best_model, dummy, str(onnx_path),
        input_names=['image'], output_names=['logits'],
        opset_version=17, do_constant_folding=True, dynamo=False
    )
print('ONNX saved:', onnx_path)
print('Bytes:', onnx_path.stat().st_size)
```

## Put the model on Hugging Face Hub

Create a **public Model repository** and upload `building_unet.onnx`. Copy the direct file URL. Public repo example URL pattern:
`https://huggingface.co/USERNAME/REPO/resolve/main/building_unet.onnx`

For a private model repo, create a read token and set `HF_TOKEN` as a Render secret. Do not put tokens in source code.

## Run locally

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
# Place building_unet.onnx in artifacts\building_unet.onnx
uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000`. API docs: `/docs`; health: `/health`; readiness: `/ready`; prediction: `POST /predict`.

## Deploy on Render free

1. Push this folder to a GitHub repository. Do not commit model weights or tokens.
2. In Render choose **New + → Web Service**, connect the repository.
3. Use Root Directory `.` (or leave blank), Build Command `pip install -r requirements.txt`, Start Command `uvicorn app.main:app --host 0.0.0.0 --port $PORT`, Free instance.
4. In Environment add `MODEL_URL` with the direct ONNX file URL. Add `HF_TOKEN` only for a private model repository.
5. Deploy. Open `/ready` and confirm status is ready, then open the root URL.

## Notes

- Preprocessing matches the notebook: RGB, resize to 256x256, float32 / 255, sigmoid and threshold, resize mask back with nearest-neighbor.
- Post-processing matches the notebook measurement path: 3x3 morphological opening and connected-component removal below the chosen minimum area (default 10 px).
- Building coverage is a percentage of image pixels, not square meters. Connected components approximate building count; touching buildings may be one component.
- Render free web services sleep after 15 minutes idle and wake on the next request; local filesystem is ephemeral. The app downloads the ONNX model at startup from `MODEL_URL`. Free service is suitable for a demo, not guaranteed always-on production.
