# Smart Document Scanner (Core Image Processing, OpenCV)

A lightweight, **classical computer vision** pipeline that turns a casually captured frame (phone/webcam) into a clean, deskewed, scanner-like document image — **no deep learning required**.

https://github.com/e-cagan/document-scanner

---

## ✨ Features

- Page detection from a general scene (table, shadows, clutter)  
- Robust **perspective correction (dewarp)**  
- Illumination normalization for uneven lighting / shadows  
- Binarization with **OTSU** or **Adaptive (Gaussian/Sauvola)**  
- Morphological and connected-components cleanup  
- Ready to plug into OCR pipelines (Tesseract/EasyOCR)

---

## 🎯 Why classical CV?
For single-page document capture, **edges + morphology + homography** still go a long way:
- No model weights, no training, tiny footprint.
- Fast on CPU, deterministic, easy to debug and tune.

---

## 🧱 Pipeline Overview

**Input frame → Scanner-like output**  
1. **Normalize & Gray**  
   - Resize (keep aspect), convert to grayscale.  
   - *Why:* Stabilize downstream operations; reduce color noise.

2. **Denoise (preserve edges)**  
   - `GaussianBlur(5×5)` (or `bilateral` if textures are noisy).  
   - *Why:* Canny responds better; edges become continuous.

3. **Edges → Single page mask**  
   - `Canny` → `MORPH_CLOSE` (`5×5`, 1–2 iters).  
   - *Why:* Close gaps so the page contour becomes one big component.

4. **Page contour (quadrilateral)**  
   - `findContours` (external) → filter by area/ratio → `approxPolyDP` → convex 4-gon.  
   - *Why:* Robustly select the actual document, not the table edge or shadow.

5. **Corner ordering & Perspective warp**  
   - Order corners (TL, TR, BR, BL) → `getPerspectiveTransform` + `warpPerspective`.  
   - *Why:* Produce a proper **top-down** document image.

6. **Illumination normalization & Contrast**  
   - Background estimation via large-kernel blur + `divide` (or `subtract`) → optional `CLAHE`.  
   - *Why:* Suppress lighting gradients; highlight ink vs paper.

7. **Binarization**  
   - **OTSU** (uniform light) or **Adaptive Gaussian/Sauvola** (strong local variations).  
   - *Why:* Scanner-like black/white.

8. **Cleanup**  
   - `morphologyEx(OPEN)` for speckle; or **connected-components area filter** for precise speckle removal.  
   - *Why:* Cleaner OCR and visuals.

---

## 📂 Project Structure

```
data/
  raw/frames/          # input frames (subfolders allowed)
  out/                 # results (warped, binarized)
src/
  pipeline.py           # main pipeline
README.md
.gitignore
requirements.txt
```

---

## 🚀 Quick Start

```bash
# 1. Clone repo
git clone https://github.com/e-cagan/document-scanner.git
```

```bash
# 2. Create venv & install dependencies
cd doc-scanner
python -m venv venv
source venv/bin/activate      # Linux/Mac
venv\Scripts\activate.bat     # Windows
pip install -r requirements.txt
```

```bash
# 3. Run pipeline on input frames
python src/pipeline.py 
```

---

## 🧪 Example

**Input frame (scene):**  
*(doc is a small part of the frame)*  
![scene](data/raw/frames/magazine001_frames/0000000116.png)

**Output (scanner-like):**  
*(deskewed + normalized + binarized)*  
![doc_clean](data/out/random_out.png)

> If text looks too bold or broken, switch to **Adaptive** and increase `blockSize`/`C`; if too faint, reduce them a bit.  
> For tiny fonts, ensure **post-warp resolution** is high enough (see *Quality Tips*).

---

## 📈 Quality Tips (important)

- **Warp at high resolution.**  
  The single biggest factor for readability and OCR is **effective DPI** after warping.  
  - Compute the warp size from the quadrilateral **on the original resolution** (not the downscaled one).  
  - Target **short side ≥ 1600–2000 px** (≈ 250–300 DPI for A4), use `INTER_CUBIC` if upscaling.

- **Choose binarization for lighting:**  
  - Uniform light → **OTSU**.  
  - Mixed/shadowy light → **Adaptive Gaussian** or **Sauvola** (`ximgproc.niBlackThreshold`, `k≈-0.2…-0.1`).

- **Pre-threshold denoise:**  
  - `medianBlur(3)` or `fastNlMeansDenoising` to avoid speckle turning into black dots.

- **Cleanup smartly:**  
  - Prefer **connected-components area filtering** for speckle over aggressive morphology that can break glyphs.

---

## 🔤 OCR Integration

- Works with **Tesseract** / **EasyOCR**. For Tesseract:
  - Ensure **post-warp ≥ ~300 DPI** equivalent (see Quality Tips).  
  - Try feeding **grayscale (normalized)** *without* harsh binarization; Tesseract can handle grayscale well.  
  - If binarizing, prefer **Adaptive** tuned for your lighting, not overly aggressive OTSU.

Example (pseudo):
```bash
tesseract data/out/example_doc.png stdout --oem 1 --psm 6 -l eng
```

---

## ⚠️ Common Pitfalls & Fixes

| Symptom | Likely Cause | Fix |
|---|---|---|
| Text unreadable / jagged | Warp resolution too small | Warp using original-res corners; short side ≥ 1600–2000 px; `INTER_CUBIC` |
| Black pepper noise | Adaptive too aggressive on noisy input | `medianBlur(3)` before threshold; increase `blockSize`/`C`; CC area filter |
| Washed out text | Over-normalization or too high `C` | Lower `C`, reduce CLAHE, try OTSU |
| Wrong contour (table edge) | Area/ratio filter too loose | Enforce area range and aspect ratio; require convex 4-gon |

---

## 🗺️ Roadmap

- Auto-tuning (analyze white ratio, sharpness, area)  
- Multi-page detection per frame  
- Sauvola binarization + params grid  
- Optional camera undistort (if needed)

---

## 📜 License

MIT