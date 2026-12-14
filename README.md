# BuildScope — GitHub Pages edition

Static browser application for U-Net building segmentation.

## Deploy
1. Upload `index.html`, `.nojekyll`, and `.github/workflows/deploy.yml` to the root of `main`.
2. In GitHub repository Settings → Pages, set Source to **GitHub Actions**.
3. Open Actions and wait for **Deploy static site to GitHub Pages** to finish.
4. Site URL: https://husein50.github.io/building-segmentation-app1/

## Model
The page loads:
`https://huggingface.co/husseinNaem1/building-segmentation-unet/resolve/main/building_unet.onnx`

The model must be public and support input `[1, 3, 256, 256]` in RGB float32 with values divided by 255. The page assumes the output is logits and applies sigmoid. Confirm these details against the exported ONNX model and training notebook before treating predictions as validated.

Images are processed in the visitor's browser; no image upload backend is used.
