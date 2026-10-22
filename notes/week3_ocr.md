# Week 3 Note — OCR (Tesseract + OpenCV cleaning)

## Setup
- Tesseract 5.4.1 engine + pytesseract 0.3.13, OpenCV 4.10.0, Python 3.12 (conda env `docclass`)
- 20 synthetic document images in `data/week3/doc_*.png` (ground truth known for scoring)
- Variants: clean text, noise (30/60), skew (10°/15°), low contrast, blur (5px), small font (12–14pt)

## OCR methods tested
- `image_to_string` — full-page text
- `image_to_data` — word-level confidence scores
- Page segmentation modes (`--psm`): 3 (auto), 6 (single block), 11 (sparse text), 12 (sparse text+OSD)

## BGR→RGB trap
OpenCV `cv2.imread` loads images as BGR; pytesseract/PIL expect RGB. Converted with `cv2.cvtColor(img, cv2.COLOR_BGR2RGB)` before OCR on raw images.

## Cleaning pipelines tested
| Pipeline | Steps |
|---|---|
| A: gray + Otsu + deskew | grayscale → Otsu threshold → deskew |
| B: CLAHE + Otsu + deskew | CLAHE contrast → Otsu → deskew |
| C: adaptive threshold + deskew | adaptive Gaussian threshold → deskew |

## Results — CER (character error rate) before vs after cleaning

| File | Raw CER | Clean CER | Pipeline | Best PSM | Skew est. |
|---|---|---|---|---|---|
| doc_00 | 0.1343 | 0.1343 | A | 3 | 0.0 |
| doc_01 | 0.1216 | 0.1216 | A | 3 | 0.0 |
| doc_02 | 0.1406 | 0.1406 | A | 3 | 0.0 |
| doc_03 | 1.0000 | 0.2273 | A | 6 | -9.93 |
| doc_04 | 1.0000 | 1.0000 | A | 3 | 0.0 |
| doc_05 | 0.1636 | 0.1636 | A | 3 | 0.0 |
| doc_06 | 0.1406 | 0.1406 | A | 3 | 0.0 |
| doc_07 | 0.1452 | 0.1452 | A | 3 | 0.0 |
| doc_08 | 0.7377 | 0.1639 | A | 3 | -14.62 |
| doc_09 | 0.9531 | 0.2812 | C | 11 | 0.0 |
| doc_10 | 0.1324 | 0.1324 | A | 3 | 0.0 |
| doc_11 | 0.1475 | 0.1475 | A | 3 | 0.0 |
| doc_12 | 0.1111 | 0.1111 | A | 3 | 0.0 |
| doc_13 | 1.0000 | 0.0978 | A | 3 | -10.01 |
| doc_14 | 1.0000 | 1.0000 | A | 3 | 0.0 |
| doc_15 | 0.1023 | 0.1023 | A | 3 | 0.0 |
| doc_16 | 0.1385 | 0.1385 | A | 6 | 0.0 |
| doc_17 | 0.1475 | 0.1475 | A | 3 | 0.0 |
| doc_18 | 1.0000 | 0.1500 | A | 3 | -15.0 |
| doc_19 | 1.0000 | 0.3860 | C | 3 | 0.0 |
| **MEAN** | **0.4658** | **0.2473** | — | — | — |

Mean CER improved **0.466 → 0.247** (0.22 points lower) after cleaning.

## Where cleaning helps
- **Skewed documents** (doc_03, 08, 13, 18): deskew rotates text back horizontal; CER drops from 1.0 → ~0.10–0.23
- **Low-contrast documents** (doc_09, 19): adaptive threshold (Pipeline C) recovers text; CER drops from ~0.95–1.0 → ~0.28–0.39
- **Clean documents**: cleaning preserves CER (no harm done)

## Where cleaning still fails
- doc_04 and doc_14: low contrast + small font (14pt) → CER still 1.0 even after all pipelines
- These need higher-resolution scans or stronger contrast enhancement

## Best PSM mode
- PSM 3 (fully automatic page segmentation) selected for 17/20 docs
- PSM 6 (single block) for 2 docs, PSM 11 (sparse text) for 1 doc
- Default PSM 3 is a good starting point

## Key trap confirmed
- Forgotting BGR→RGB conversion before `image_to_string`/`image_to_data` produces garbled or empty OCR on OpenCV-loaded images

## Files
- `src/week3_ocr.py` — all OCR experiments + `data/week3/ocr_results.json`
- `data/week3/doc_*.png` — 20 synthetic documents with ground truth
- `notes/week3_ocr.md` — this note

## Next (Week 4)
- Read 5 papers (RVL-CDIP, N24News, CLIP, VLM survey, TabLLM)
- Build Approach A baseline: Tesseract OCR → TF-IDF → logistic regression on RVL-CDIP sample
- Checkpoint 1: baseline accuracy on 400 documents + approved design
