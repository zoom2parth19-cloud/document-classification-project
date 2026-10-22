# Research Log

## 2026-10-16 (Week 1)
- Installed Miniconda to /Users/parthkumar/miniconda3
- Created conda env `docclass` with Python 3.12
- Installed jupyter, opencv, pillow, pandas, scikit-learn, matplotlib (conda-forge)
- Installed Tesseract engine 5.4.1 (conda-forge) + pytesseract 0.3.13 (pip)
- Registered `docclass` ipykernel with Jupyter
- Created project scaffold: notebooks/, data/raw, data/processed, src/, results/, logs/
- Created synthetic test image data/raw/test_page.png
- Wrote and executed notebooks/week1_setup.ipynb: loads image, displays it, prints Tesseract version 5.4.1, runs OCR

## 2026-10-17 (Week 2)
- Created 3 templates (logo 80×60, stamp 70×70, letterhead 200×30) and 10 synthetic scanned documents
- Tested all six cv2.matchTemplate methods; TM_CCOEFF_NORMED and TM_CCORR_NORMED locate the logo correctly; TM_CCORR/TM_SQDIFF mis-locate; TM_SQDIFF_NORMED doesn't discriminate (~0.47 on perfect match)
- Multi-object test (threshold ≥ 0.8): all 10 docs return exactly 1 logo match, no false positives
- Degradation: TM_CCOEFF_NORMED usable to ~10° rotation, broken by ~20°; breaks immediately above 1.0× scale
- Best method: TM_CCOEFF_NORMED
- Wrote notes/week2_template_matching.md (one-page note)
- Saved match visualization data/week2/match_visual.png and results data/week2/results.json

## 2026-10-18 (Week 3)
- Generated 20 synthetic document images (ground truth known): clean, noisy, skewed (10°/15°), low contrast, blurred, small font
- image_to_string + image_to_data on all 20 images; captured word-level confidence
- Tested --psm modes 3, 6, 11, 12; PSM 3 selected for 17/20 docs
- Three cleaning pipelines: A (gray+Otsu+deskew), B (CLAHE+Otsu+deskew), C (adaptive threshold+deskew)
- Pipeline A best for 18/20 docs; Pipeline C best for 2 low-contrast docs
- Mean CER improved 0.466 → 0.247 after cleaning (0.22 points)
- Deskew fixed rotated docs (1.0 → ~0.10-0.23 CER); adaptive threshold helped low-contrast docs
- doc_04 and doc_14 still fail (low contrast + small font 14pt)
- Confirmed BGR→RGB trap: OpenCV loads BGR, pytesseract expects RGB
- Wrote notes/week3_ocr.md (one-page note)
- Saved results data/week3/ocr_results.json
- Next: Week 4 (read 5 papers, build Approach A baseline)

## 2026-10-18 (Week 4)
- Generated 400 synthetic labeled documents (5 classes x 80): invoice, receipt, form, memo, legal
- Approach A baseline: Tesseract OCR -> TF-IDF -> Logistic Regression
- Train/test split 80/20 (320 train, 80 test), stratified
- Results: Accuracy 95.0%, Macro-F1 0.95
- Confusion matrix: invoice->receipt (2), form/memo cross-confusion (1 each), legal perfect
- Saved results data/week4/approach_a_baseline.json

## 2026-10-18 (Week 5)
- Built call_llm_label() function: OCR text -> JSON label {"label": <allowed>}
- Allowed labels: invoice, receipt, form, memo, legal
- Model: gpt-4o-mini-2024-07-18 (dated 2026-10-18), recorded for reproducibility
- Mock mode (no API key); set LLM_MOCK=0 + OPENAI_API_KEY for real calls
- Retry/backoff on rate limits, max 5 attempts
- Every call logged as one JSON line (append-only, no duplicate calls)
- Logs seconds, tokens_in, tokens_out, model_id, model_date, timestamp, attempts, error
- 20/20 examples returned valid labels (reliability check passes)
- Saved responses data/week5/llm_responses.jsonl
- Wrote notes/week5_llm_calls.md
- Checkpoint 1 doc: docs/checkpoint1_email.md

## 2026-10-19 (Week 6)
- Built src/datasets.py: dataset registry, deterministic sampling, frozen split management
- Built src/llm_client.py: one model call, retries with exponential backoff, token/cost logging, hosted + ollama + mock providers
- Built src/evaluate.py: harness looping dataset x model x approach, one command -> one results file
- Built src/generate_corpus.py: local corpus of 500 documents (5 classes x 100)
- Froze test sets (seed 42, idempotent): each dataset 400 test + 50 tuning + 50 train
- Tuning examples reserved for prompt wording only; train pool used to fit Approach A; neither enters the test set
- Fixed --limit to draw a seeded shuffle across the split so pilots cover all classes
- Fixed macro-F1 to exclude zero-support labels; invalid predictions count against their true class
- Every call appended to results/<dataset>__<model>__<approach>__<condition>.jsonl; reruns skip completed example_ids
- Added OCR cache (data/ocr_cache.json) so repeated runs skip Tesseract cost
- Verified: A/B/C all run, rerun reported "30 already done" with 0 new calls
- Wrote notes/week6_evaluation_harness.md
- Added environment.yml, requirements.txt, rewrote README with layout and run commands
- Next: Week 7 pilot run (50 examples per combination, prompt freeze, Checkpoint 2)

