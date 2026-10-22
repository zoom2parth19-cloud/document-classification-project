# Week 2 Note — Template Matching (OpenCV)

## Setup
- OpenCV 4.10.0, Python 3.12 (conda env `docclass`)
- Six `cv2.matchTemplate` comparison methods tested on synthetic scanned documents (900×1100) with an embedded 80×60 "logo" template, plus a 70×70 "stamp" and 200×30 "letterhead".
- 10 documents generated with varying noise; each contains exactly one logo at (650, 300).

## Six comparison methods (logo in doc_00)

| Method | Score | Location | Correct? |
|---|---|---|---|
| TM_CCOEFF | 1.11e8 | (650, 300) | yes |
| TM_CCOEFF_NORMED | 0.9983 | (650, 300) | yes |
| TM_CCORR | 7.91e8 | (162, 547) | **no** |
| TM_CCORR_NORMED | 0.9997 | (650, 300) | yes |
| TM_SQDIFF | 3.44e8 | (129, 28) | **no** |
| TM_SQDIFF_NORMED | 0.4747 | (133, 28) | **no** |

Unnormalized TM_CCORR and TM_SQDIFF are biased toward bright/low-variance regions and mis-locate. TM_SQDIFF_NORMED returns ~0.47 even on a perfect match, so it does not discriminate. The normalized methods (CCOEFF_NORMED, CCORR_NORMED) both locate the logo correctly.

## Multi-object test (threshold ≥ 0.8, TM_CCOEFF_NORMED)
Ran on all 10 documents. Every document returned exactly 1 match above 0.8 — the embedded logo. No false positives, no missed detections.

## Degradation — when matching breaks

Document resize (logo scales with the document), TM_CCOEFF_NORMED:
- 1.0×: 0.9983   1.1×: 0.3936   1.2×: 0.3004   1.3×: 0.2784   1.5×: 0.2550
→ Breaks immediately above 1.0×; template no longer matches the scaled logo.

Document rotation (logo rotates with the document), TM_CCOEFF_NORMED:
- 0°: 0.9983   5°: 0.8460   10°: 0.7143   15°: 0.6084   20°: 0.5237   30°: 0.3589   45°: 0.2837
→ Usable to ~5–10°; clearly broken by 20° (score < 0.53).

Template rotation (document upright, template rotated), TM_CCOEFF_NORMED mirrors the document-rotation curve (0°: 0.9983 → 45°: 0.2845).

## Where template matching works
- Exact same-scale, same-orientation template inside a document (score ≈ 0.99+).
- Multiple distinct template instances above a 0.8 threshold.
- Clean scans with high contrast between template and background.

## Where template matching fails
- Scale changes (template vs. logo size mismatch) — score collapses above ~1.05×.
- Rotation — usable ≤ ~10°, broken by ~20°.
- Any affine distortion not present in the template (skew, perspective).
- Low contrast / heavy noise (template blends into background).

## Best method
**TM_CCOEFF_NORMED** — correct localization on every document, degrades gracefully and predictably with rotation/scale (useful for detecting breakage), and thresholding at 0.8 cleanly separates matches from non-matches. TM_CCORR_NORMED locates correctly but stays artificially high (~0.93) under degradation, so it hides breakage. TM_SQDIFF variants are not reliable here.

## Files
- `src/week2_template_matching.py` — all experiments + results.json
- `src/week2_visualize.py` + `data/week2/match_visual.png` — logo match with bounding box
- `data/week2/template_*.png` — logo / stamp / letterhead templates
- `data/week2/doc_*.png` — 10 synthetic scanned documents
