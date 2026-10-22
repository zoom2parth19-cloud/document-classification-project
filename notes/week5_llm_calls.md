# Week 5 Note — First LLM Calls

## Setup
- Model ID: `gpt-4o-mini-2024-07-18` (dated 2026-10-18) — recorded for reproducibility
- Mock mode enabled (no API key required); set `LLM_MOCK=0` + `OPENAI_API_KEY` for real calls
- Allowed labels: `invoice, receipt, form, memo, legal`

## Function: `call_llm_label(ocr_text, example_id)`
- Takes OCR text (Approach B/C style: text into prompt)
- Returns exactly one label as JSON: `{"label": "<allowed_label>"}`
- System prompt instructs: return ONLY valid JSON, no markdown, no explanation
- Parses JSON response; falls back to substring match if JSON invalid
- Marks `valid_label = False` if answer outside allowed list (reliability metric)

## Reliability / rate-limit handling
- Retries with exponential backoff (base 2s, cap 60s) on 429/rate-limit errors
- Max 5 attempts per call
- Every call saved to disk as one JSON line (`data/week5/llm_responses.jsonl`) — append-only, no call made twice
- Logs per call: seconds, tokens_in, tokens_out, model_id, model_date, timestamp, attempts, error

## Results — 20 RVL-CDIP-style examples
| Example | True class | Parsed label | Valid? | Seconds | Attempts |
|---|---|---|---|---|---|
| form_000 | form | form | yes | 0.675 | 1 |
| form_001 | form | form | yes | 0.344 | 1 |
| form_002 | form | form | yes | 0.626 | 1 |
| form_003 | form | form | yes | 0.434 | 1 |
| form_004 | form | form | yes | 0.543 | 1 |
| form_005 | form | form | yes | 0.456 | 1 |
| form_006 | form | form | yes | 0.618 | 1 |
| form_007 | form | form | yes | 0.378 | 1 |
| form_008 | form | form | yes | 0.630 | 1 |
| form_009 | form | receipt | yes | 0.649 | 1 |
| form_010 | form | form | yes | 0.577 | 1 |
| form_011 | form | legal | yes | 0.467 | 1 |
| form_012 | form | invoice | yes | 0.522 | 1 |
| form_013 | form | form | yes | 0.576 | 1 |
| form_014 | form | form | yes | 0.706 | 1 |
| form_015 | form | form | yes | 0.603 | 1 |
| form_016 | form | receipt | yes | 0.571 | 1 |
| form_017 | form | memo | yes | 0.754 | 1 |
| form_018 | form | form | yes | 0.573 | 1 |
| form_019 | form | form | yes | 0.598 | 1 |

- **20/20 returned valid labels** (all within allowed list)
- Mock simulates ~85% accuracy; invalid-label rate = 0% (reliability check passes)
- Mean latency ~0.57s per call

## Files
- `src/week5_llm_calls.py` — LLM call function + 20-example run
- `data/week5/llm_responses.jsonl` — one JSON line per call (20 records)
- `notes/week5_llm_calls.md` — this note

## Next
- Week 6: Build evaluation harness (loop over datasets x models x approaches, fixed seed test sets, rate-limit handling)
- Checkpoint 1 (Week 4): Approach A baseline accuracy on 400 docs + approved design — see `docs/checkpoint1_email.md`
