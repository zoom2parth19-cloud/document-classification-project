# Week 6 Note — Evaluation Harness

## What was built
| File | Purpose |
|------|---------|
| `src/datasets.py` | Dataset registry, deterministic sampling, frozen split management |
| `src/llm_client.py` | One model call: messages in → label out, with retries and token/cost logging |
| `src/evaluate.py` | The harness: loops dataset × model × approach, writes results |
| `src/generate_corpus.py` | Builds the local document corpus (500 docs, 5 classes) |
| `data/frozen/*_test_ids.json` | Frozen test/tuning/train ID lists |

## Frozen test sets
Fixed seed **42**, saved to disk so the split never drifts. Idempotent: if the
frozen file exists it is loaded, never regenerated.

| Dataset | test | tuning | train |
|---------|------|--------|-------|
| rvl_cdip | 400 | 50 | 50 |
| n24news | 400 | 50 | 50 |
| petfinder | 400 | 50 | 50 |

- **tuning_ids** — 50 per dataset, reserved for prompt wording only. Never scored, never mixed into the test set.
- **train_ids** — 50 per dataset, used to fit the Approach A baseline. Never scored.
- **test_ids** — 400 per dataset, the scored set.

With `--limit`, examples are drawn by seeded shuffle across the whole split
(not the first N), so a 50-example pilot covers all 5 classes.

## One command, one results file
```bash
python src/evaluate.py --dataset rvl_cdip --model gpt-4o-mini-2024-07-18 --approach B
```
writes `results/rvl_cdip__gpt-4o-mini-2024-07-18__B__zeroshot.jsonl` and
appends a summary row to `results/summary.json`.

Other modes:
```bash
--approach {A,B,C}          classic baseline / text LLM / multi-modal LLM
--condition {zeroshot,fewshot,blur,rotate,lowres}
--few-shot N                N labelled examples from the TUNING split
--all --limit 50            every dataset x model x approach (pilot)
--all --all-conditions      adds few-shot and degraded-image conditions
```

## No call is ever made twice
Every call is appended to the JSONL file. On startup the harness loads existing
records and skips any `example_id` already present. Verified: rerunning a
completed combination reports `30 already done` and makes zero new calls.

## Rate limits and retries
`llm_client.call_model()` handles HTTP 429/500/502/503/504 with exponential
backoff (base 2s, cap 60s, jitter), up to 5 attempts. Non-retryable errors are
recorded in the `error` field rather than silently dropped. Ollama and hosted
OpenAI-compatible endpoints are both supported; `LLM_PROVIDER=mock` runs the
whole harness offline.

## Per-call logging
Each JSONL line records: `example_id`, `dataset`, `model_id`, `model_date`,
`provider`, `approach`, `condition`, `true_label`, `raw_response`,
`parsed_label`, `valid_label`, `seconds`, `tokens_in`, `tokens_out`,
`cost_usd`, `attempts`, `error`, `timestamp_utc`, `ocr_preview`.

## Metrics computed from any results file
`accuracy`, `macro_f1` (invalid predictions count against their true class),
`invalid_label_rate`, `mean_seconds`, `mean_tokens_in`, `mean_tokens_out`,
`cost_per_1000_examples_usd`.

## Efficiency
OCR results are cached in `data/ocr_cache.json`, so repeated harness runs skip
the Tesseract cost entirely.

## Approach A inside the harness
Approach A fits a real TF-IDF + logistic regression model on the frozen
`train_ids` split and predicts the test set. It never sees the test split and
never sees the true label at prediction time. Template-matching signal
(`logo_found`, `logo_score`) is attached to each record.

## Verification runs
| Run | Result |
|-----|--------|
| A / rvl_cdip / 30 examples | accuracy 1.000, macro-F1 1.000, invalid rate 0.000 |
| B / rvl_cdip / 30 examples (mock) | harness writes results, 0 invalid labels |
| C / rvl_cdip / 30 examples (mock) | harness writes results, 0 invalid labels |
| Rerun of a completed combination | `30 already done`, 0 new calls |

Approach A scores 1.000 because the synthetic corpus is template-generated and
therefore highly separable. The real RVL-CDIP sample will replace it in Week 8;
this number is a harness check, not a result to report.

## Next (Week 7)
Pilot run: 50 examples for every dataset × model × approach combination. Fix
bugs, settle prompt wording using only the 50 tuning examples, then freeze the
prompt. Checkpoint 2: send the pilot table.
