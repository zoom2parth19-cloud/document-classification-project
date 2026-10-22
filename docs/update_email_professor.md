Subject: Project update — Weeks 1–2 complete

Hi Dr. Elangovan,

Quick update on where things stand with the document-classification project.

**Completed (Weeks 1–2)**

*Environment setup*
- Conda environment `docclass` (Python 3.12) with Jupyter, OpenCV, Pillow, pandas, scikit-learn, matplotlib
- Tesseract OCR engine 5.4.1 + pytesseract 0.3.13 installed and verified
- Project repository scaffold created (`notebooks/`, `data/`, `src/`, `results/`, `logs/`)
- `notebooks/week1_setup.ipynb` verified end-to-end: loads an image, displays it, prints Tesseract version, runs OCR

*Week 2 — Template matching (OpenCV `matchTemplate`)*
- Tested all six comparison methods on 10 synthetic scanned documents with embedded logo/stamp/letterhead templates
- `TM_CCOEFF_NORMED` and `TM_CCORR_NORMED` correctly locate the template; `TM_CCORR`/`TM_SQDIFF` mis-locate; `TM_SQDIFF_NORMED` doesn't discriminate (~0.47 even on a perfect match)
- Multi-object test (threshold ≥ 0.8): all 10 documents return exactly 1 match, zero false positives
- Degradation: matching holds up to ~10° rotation, breaks down by ~20°; breaks immediately when the template is scaled relative to the document
- Best method: `TM_CCOEFF_NORMED`

**Deliverables**
- `notes/week2_template_matching.md` — one-page note: where template matching works, where it fails, best method
- `data/week2/results.json` — all scores across methods and degradation conditions
- `data/week2/match_visual.png` — sample match with bounding box and score
- `RESEARCH_LOG.md` — dated log of work

**Next (Week 3 — OCR)**
- `image_to_string` on document images, `image_to_data` for word-level confidence
- Page segmentation modes (`--psm`)
- Image cleaning with OpenCV (grayscale, threshold, deskew) and before/after OCR comparison
- BGR-to-RGB conversion trap handled
- Download samples of RVL-CDIP, N24News, PetFinder and confirm access/licence terms

I'll have the OCR quality table (before/after cleaning on ~20 images) by end of Week 3, and then build the Approach A baseline (Tesseract + TF-IDF + logistic regression) in Week 4.

Best,
Parth
