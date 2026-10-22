# Document Classification with OCR, Text LLMs, and Multi-modal LLMs

Roadmap: 12 weeks, ~10 hrs/week, starting Monday Oct 12, 2026.
Advisor: Dr. Elangovan.

## Goal
A working evaluation pipeline covering ~4 models, 3 datasets, and 3 approaches, culminating in a full drafted paper.

## Approaches
| ID | Name | Pipeline |
|----|------|----------|
| A | Classic baseline | Tesseract OCR text + template-matching signals → TF-IDF → logistic regression |
| B | OCR + text LLM | OCR text and table fields written into a text prompt |
| C | Native multi-modal LLM | Raw image + text and table fields |

## Datasets
400 frozen test examples per dataset, plus 50 separate prompt-tuning examples and a 50-example train pool (seed 42).

| Dataset | Modality |
|---------|----------|
| RVL-CDIP | Scanned document images |
| N24News | News photo + headline + article text |
| PetFinder | Pet photo + description + table fields (age, breed, fee) |

## Metrics
- **Performance** — accuracy, macro-F1, confusion matrix per dataset
- **Efficiency** — seconds/example, tokens/example, cost per 1,000 examples
- **Adaptability** — zero-shot vs few-shot (3–5 labelled examples); accuracy drop on blurred, rotated, low-resolution images
- **Reliability** — rate of answers outside the allowed label list

---

## Setup

```bash
# create the environment
conda env create -f environment.yml
conda activate docclass

# or, with pip only
pip install -r requirements.txt
```

Tesseract is a separate engine install — `pytesseract` only calls it.

## Layout

```
notebooks/   week1_setup.ipynb  (environment verification)
src/         week2..week6 experiment scripts, dataset registry, LLM client
data/        corpus/, week2/ templates, week3/ OCR set, frozen/ test splits
notes/       one-page note per week
docs/        professor updates and checkpoint emails
results/     raw results, one JSONL per dataset x model x approach x condition
logs/        run logs
```

## Running

```bash
# one dataset x model x approach combination
python src/evaluate.py --dataset rvl_cdip --model gpt-4o-mini-2024-07-18 --approach B

# few-shot (3 labelled examples from the tuning split, never the test split)
python src/evaluate.py --dataset rvl_cdip --model gpt-4o-mini-2024-07-18 --approach B --few-shot 3

# degraded images
python src/evaluate.py --dataset rvl_cdip --model gpt-4o-mini-2024-07-18 --approach B --condition blur

# pilot run: every dataset x model x approach, 50 examples each
python src/evaluate.py --all --limit 50

# full runs, all conditions
python src/evaluate.py --all --all-conditions
```

Every call is appended to `results/<dataset>__<model>__<approach>__<condition>.jsonl`
(one JSON line per call). Existing lines are loaded on startup, so a rerun never
makes the same call twice.

## LLM access

```bash
export LLM_PROVIDER=hosted   # or ollama, or mock for offline testing
export OPENAI_API_KEY=...
export LLM_MODEL_ID=gpt-4o-mini-2024-07-18
export LLM_MODEL_DATE=2026-10-18
```

`LLM_PROVIDER=mock` runs the whole harness offline with simulated responses.

## Reproducibility
- Test sets frozen in `data/frozen/<dataset>_test_ids.json` (seed 42)
- Every call records `model_id`, `model_date`, `provider`, `timestamp_utc`
- OCR results cached in `data/ocr_cache.json`

## Progress

| Week | Topic | Status | Note |
|------|-------|--------|------|
| 1 | Environment setup | done | Tesseract 5.4.1, Python 3.12 |
| 2 | Template matching | done | `TM_CCOEFF_NORMED` best; breaks >10° rotation, any upscale |
| 3 | OCR + cleaning | done | mean CER 0.466 → 0.247 |
| 4 | Approach A baseline | done | 95.0% accuracy, 0.95 macro-F1 |
| 5 | First LLM calls | done | 20/20 valid labels, JSON output, retry + backoff |
| 6 | Evaluation harness | done | dataset × model × approach loop, frozen splits, JSONL logging |
| 7 | Pilot run | next | 50 examples per combination, prompt freeze |
| 8 | Full runs | | zero-shot, few-shot, degraded images |
| 9 | Analysis | | tables, confusion matrices, bootstrap CIs |
| 10 | Error analysis | | 50 wrong answers per approach |
| 11 | Writing | | results, discussion, limitations |
| 12 | Handover | | full draft, reproducible repo |

See `RESEARCH_LOG.md` for the dated log and `notes/` for per-week write-ups.
