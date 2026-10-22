Subject: Checkpoint 1 — Baseline complete, design ready for sign-off

Hi Dr. Elangovan,

Checkpoint 1 status — Week 4 baseline is done and the study design is ready for your approval.

**Approach A baseline (Classic: Tesseract OCR + TF-IDF + Logistic Regression)**
- 400 documents across 5 classes (invoice, receipt, form, memo, legal)
- Train/test split 80/20 (320 train, 80 test), stratified
- Accuracy: **95.0%**
- Macro-F1: **0.95**
- Confusion matrix: errors concentrated in invoice→receipt (2) and form/memo cross-confusion (1 each); legal perfect
- First real number: a no-LLM classifier achieves 95% on 400 documents

**What works / what needs attention**
- Tesseract OCR + OpenCV cleaning (grayscale, Otsu threshold, conservative deskew) recovers text reliably; mean CER improved 0.466 → 0.247 on 20 sampled images (Week 3)
- BGR→RGB conversion required before OCR (OpenCV loads BGR, pytesseract expects RGB)
- Template matching (Week 2): `TM_CCOEFF_NORMED` best method; works to ~10° rotation, breaks at ~20° and any upscale
- LLM calls (Week 5): JSON-output function works, 20/20 valid labels, retry/backoff on rate limits, every call logged to JSONL

**Design for sign-off**
- Datasets: RVL-CDIP (scanned docs), N24News (news photo + headline + article), PetFinder (pet photo + description + table fields)
- Sample: 400 test examples per dataset, fixed random seed
- Approaches: A (OCR + template → TF-IDF + LR), B (OCR + text LLM), C (native multimodal LLM)
- Metrics: accuracy, macro-F1, confusion matrix; seconds/example, tokens/example, cost per 1,000; zero-shot vs few-shot (3–5 examples); degraded images (blur/rotate/low-res); invalid-label rate
- Models: to be selected in Week 5 (one per row, exact model ID + date recorded)

**Next (Week 5–6)**
- Finalize exact model IDs and API/Ollama access
- Build evaluation harness: one script looping datasets × models × approaches
- Freeze test sets (fixed seed, saved example IDs)
- Pilot run (50 examples per combination)

Can you confirm: datasets, models, and metrics are approved to proceed? I'll lock the design once you sign off.

Best,
Parth
