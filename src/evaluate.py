"""
Evaluation harness.

One command runs a dataset x model x approach combination and writes a
results file. Every call is appended to a JSONL file (one JSON line per
call) and existing lines are loaded on startup, so a rerun never makes the
same call twice.

Usage:
  python src/evaluate.py --dataset rvl_cdip --model gpt-4o-mini-2024-07-18 --approach B
  python src/evaluate.py --dataset rvl_cdip --model gpt-4o-mini-2024-07-18 --approach C --few-shot 5
  python src/evaluate.py --dataset rvl_cdip --model gpt-4o-mini-2024-07-18 --approach B --degradation blur
  python src/evaluate.py --all            # every dataset x model x approach
  python src/evaluate.py --all --limit 50 # pilot run
"""
import os
import sys
import json
import glob
import time
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
import numpy as np
from PIL import Image
import pytesseract

from datasets import DATASETS, get_examples, load_split, freeze_splits
import llm_client
from llm_client import build_messages, call_model

OUT = Path(__file__).resolve().parent.parent
RESULTS = OUT / "results"
RESULTS.mkdir(exist_ok=True)

SEED = 42

# ---------------------------------------------------------------- models
MODELS = {
    "gpt-4o-mini-2024-07-18": {"date": "2026-10-18", "provider": "hosted"},
    "gpt-4o-2024-08-06": {"date": "2026-10-18", "provider": "hosted"},
    "llama3.1-vision:8b": {"date": "2026-10-18", "provider": "ollama"},
    "qwen2.5-vl-7b": {"date": "2026-10-18", "provider": "ollama"},
}

APPROACHES = ["A", "B", "C"]


# ---------------------------------------------------------------- image prep
OCR_CACHE_PATH = OUT / "data" / "ocr_cache.json"
_ocr_cache = {}


def _load_cache():
    global _ocr_cache
    if OCR_CACHE_PATH.exists():
        try:
            _ocr_cache = json.loads(OCR_CACHE_PATH.read_text())
        except json.JSONDecodeError:
            _ocr_cache = {}
    return _ocr_cache


def _save_cache():
    OCR_CACHE_PATH.write_text(json.dumps(_ocr_cache))


def ocr_image(image_path, degrade=None, use_cache=True):
    """
    Load image, optionally degrade it, clean it, and return the OCR text.
    degrade: None | 'blur' | 'rotate' | 'lowres'
    Results are cached on disk so repeated harness runs skip the OCR cost.
    """
    if use_cache:
        if not _ocr_cache:
            _load_cache()
        key = f"{image_path}|{degrade or 'none'}"
        if key in _ocr_cache:
            return _ocr_cache[key], None

    img = cv2.imread(image_path)
    if img is None:
        return "", None
    if degrade == "blur":
        img = cv2.GaussianBlur(img, (7, 7), 0)
    elif degrade == "rotate":
        h, w = img.shape[:2]
        M = cv2.getRotationMatrix2D((w // 2, h // 2), 12.0, 1.0)
        img = cv2.warpAffine(img, M, (w, h), borderValue=(255, 255, 255))
    elif degrade == "lowres":
        h, w = img.shape[:2]
        img = cv2.resize(img, (w // 4, h // 4))
        img = cv2.resize(img, (w, h))

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # conservative deskew
    coords = np.column_stack(np.where(cv2.bitwise_not(thresh) > 0))
    if len(coords) > 0:
        a = cv2.minAreaRect(coords)[-1]
        a = -(90 + a) if a < -45 else -a
        if 0.5 < abs(a) <= 30:
            h, w = img.shape[:2]
            M = cv2.getRotationMatrix2D((w // 2, h // 2), a, 1.0)
            thresh = cv2.warpAffine(thresh, M, (w, h), flags=cv2.INTER_CUBIC,
                                    borderMode=cv2.BORDER_REPLICATE)
    pil = Image.fromarray(cv2.cvtColor(thresh, cv2.COLOR_GRAY2RGB))
    text = pytesseract.image_to_string(pil).strip()

    if use_cache:
        _load_cache()
        _ocr_cache[f"{image_path}|{degrade or 'none'}"] = text
    return text, None


def template_signal(image_path):
    """Approach A: template-matching signal (logo found: yes/no)."""
    tpl_path = OUT / "data" / "week2" / "template_logo.png"
    if not tpl_path.exists():
        return {"logo_found": False, "logo_score": 0.0}
    doc = cv2.imread(image_path)
    tpl = cv2.imread(str(tpl_path))
    if doc is None or tpl is None or tpl.shape[0] > doc.shape[0] or tpl.shape[1] > doc.shape[1]:
        return {"logo_found": False, "logo_score": 0.0}
    res = cv2.matchTemplate(doc, tpl, cv2.TM_CCOEFF_NORMED)
    _, maxv, _, _ = cv2.minMaxLoc(res)
    return {"logo_found": bool(maxv >= 0.8), "logo_score": round(float(maxv), 4)}


# ---------------------------------------------------------------- results io
def result_path(dataset, model, approach, condition):
    safe_model = model.replace(":", "").replace("/", "_")
    return RESULTS / f"{dataset}__{safe_model}__{approach}__{condition}.jsonl"


def load_done(path):
    """Load completed example_ids so a rerun never re-calls them."""
    done = {}
    if not path.exists():
        return done
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("error") is None and rec.get("parsed_label") is not None:
                done[rec["example_id"]] = rec
    return done


def summarize(path, allowed_labels):
    """Accuracy, macro-F1, invalid-label rate, efficiency from a results file."""
    from sklearn.metrics import accuracy_score, f1_score
    recs = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                recs.append(json.loads(line))
    if not recs:
        return None
    y_true = [r["true_label"] for r in recs]
    y_pred = [r["parsed_label"] if r["parsed_label"] in allowed_labels else "INVALID" for r in recs]
    valid = sum(1 for r in recs if r["valid_label"])
    secs = [r["seconds"] for r in recs if r.get("seconds") is not None]
    tin = [r["tokens_in"] for r in recs if r.get("tokens_in") is not None]
    tout = [r["tokens_out"] for r in recs if r.get("tokens_out") is not None]
    costs = [r["cost_usd"] for r in recs if r.get("cost_usd") is not None]
    return {
        "n_calls": len(recs),
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        # invalid predictions count as errors against their true class
        "macro_f1": round(f1_score(y_true, y_pred, average="macro", labels=allowed_labels,
                                   zero_division=0), 4),
        "invalid_label_rate": round(1 - valid / len(recs), 4),
        "mean_seconds": round(float(np.mean(secs)), 3) if secs else None,
        "mean_tokens_in": round(float(np.mean(tin)), 1) if tin else None,
        "mean_tokens_out": round(float(np.mean(tout)), 1) if tout else None,
        "cost_per_1000_examples_usd": round(float(np.sum(costs)) / len(recs) * 1000, 4) if costs else None,
    }


# ---------------------------------------------------------------- runner
def run_combination(dataset_name, model_id, approach, condition="zeroshot",
                    few_shot_k=0, limit=None, split="test", provider=None):
    """Run one dataset x model x approach combination. Returns the summary."""
    model_meta = MODELS.get(model_id, {"date": "2026-10-18", "provider": "hosted"})
    provider = provider or model_meta["provider"]
    allowed_labels = DATASETS[dataset_name].labels
    out_path = result_path(dataset_name, model_id, approach, condition)

    freeze_splits(dataset_name)
    examples = get_examples(dataset_name, split=split, limit=limit)
    done = load_done(out_path)

    # few-shot examples come from the TUNING split, never the test split
    few_shot_pool = []
    if few_shot_k > 0:
        for ex in get_examples(dataset_name, split="tuning", limit=few_shot_k):
            txt, _ = ocr_image(ex["image_path"])
            few_shot_pool.append({"text": txt, "label": ex["label"]})

    print(f"\n[{dataset_name} | {model_id} | approach {approach} | {condition}"
          f"{f' | few-shot {few_shot_k}' if few_shot_k else ''}]")
    print(f"  {len(examples)} examples, {len(done)} already done, provider={provider}")
    print(f"  -> {out_path.relative_to(OUT)}")

    # Approach A trains a real TF-IDF + logistic regression model on the
    # frozen TRAIN split. It never sees the test split.
    baseline = None
    if approach == "A":
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        train_ex = get_examples(dataset_name, split="train")
        X_train, y_train = [], []
        for ex in train_ex:
            txt, _ = ocr_image(ex["image_path"])
            X_train.append(txt)
            y_train.append(ex["label"])
        vec = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), stop_words="english")
        Xt = vec.fit_transform(X_train)
        clf = LogisticRegression(max_iter=2000)
        clf.fit(Xt, y_train)
        baseline = (vec, clf)
        print(f"  baseline trained on {len(train_ex)} train examples "
              f"({len(set(y_train))} classes)")

    for ex in examples:
        if ex["id"] in done:
            continue
        ocr_text, _ = ocr_image(ex["image_path"], degrade=condition if condition in
                                ("blur", "rotate", "lowres") else None)

        if approach == "A":
            # classic baseline: TF-IDF + logistic regression (no LLM call)
            vec, clf = baseline
            sig = template_signal(ex["image_path"])
            pred = clf.predict(vec.transform([ocr_text]))[0]
            rec = {
                "example_id": ex["id"],
                "dataset": dataset_name,
                "model_id": "tfidf_logreg",
                "model_date": model_meta["date"],
                "provider": "local",
                "approach": approach,
                "condition": condition,
                "true_label": ex["label"],
                "parsed_label": pred,
                "valid_label": pred in allowed_labels,
                "seconds": 0.0,
                "tokens_in": None,
                "tokens_out": None,
                "cost_usd": 0.0,
                "attempts": 1,
                "error": None,
                "template_signal": sig,
                "ocr_preview": ocr_text[:200],
            }
        else:
            use_image = (approach == "C")
            messages = build_messages(
                ocr_text, allowed_labels,
                image_path=ex["image_path"] if use_image else None,
                text_fields=ex.get("text_fields") if use_image else None,
                table_fields=ex.get("table_fields") if use_image else None,
                few_shot=few_shot_pool if few_shot_k else None,
            )
            call = call_model(messages, allowed_labels, model_id=model_id,
                              model_date=model_meta["date"], provider=provider)
            rec = {
                "example_id": ex["id"],
                "dataset": dataset_name,
                "model_id": model_id,
                "model_date": model_meta["date"],
                "provider": provider,
                "approach": approach,
                "condition": condition,
                "true_label": ex["label"],
                "ocr_preview": ocr_text[:200],
                **call,
            }

        with open(out_path, "a") as f:
            f.write(json.dumps(rec) + "\n")

    _save_cache()

    summary = summarize(out_path, allowed_labels)
    if summary:
        summary.update({
            "dataset": dataset_name,
            "model_id": model_id,
            "approach": approach,
            "condition": condition,
            "few_shot": few_shot_k,
            "results_file": str(out_path.relative_to(OUT)),
        })
        print(f"  accuracy={summary['accuracy']} macro_f1={summary['macro_f1']} "
              f"invalid_rate={summary['invalid_label_rate']} "
              f"mean_s={summary['mean_seconds']}")
    return summary


def main():
    p = argparse.ArgumentParser(description="Evaluation harness")
    p.add_argument("--dataset", default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--approach", default=None, choices=APPROACHES)
    p.add_argument("--condition", default="zeroshot",
                   help="zeroshot | fewshot | blur | rotate | lowres")
    p.add_argument("--few-shot", type=int, default=0, help="number of labelled examples in prompt")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--split", default="test", choices=["test", "tuning", "dev"])
    p.add_argument("--provider", default=None, help="hosted | ollama | mock")
    p.add_argument("--all", action="store_true", help="run every dataset x model x approach")
    p.add_argument("--all-conditions", action="store_true",
                   help="also run few-shot and degraded-image conditions")
    args = p.parse_args()

    if not args.all and not (args.dataset and args.model and args.approach):
        p.error("provide --dataset --model --approach, or --all")

    summaries = []
    if args.all:
        for dname in DATASETS:
            for model_id in MODELS:
                for approach in APPROACHES:
                    summaries.append(run_combination(
                        dname, model_id, approach, condition="zeroshot",
                        limit=args.limit, provider=args.provider))
                    if args.all_conditions:
                        for cond, k in [("fewshot", args.few_shot or 3),
                                        ("blur", 0), ("rotate", 0), ("lowres", 0)]:
                            summaries.append(run_combination(
                                dname, model_id, approach, condition=cond, few_shot_k=k,
                                limit=args.limit, provider=args.provider))
    else:
        summaries.append(run_combination(
            args.dataset, args.model, args.approach, condition=args.condition,
            few_shot_k=args.few_shot, limit=args.limit, split=args.split,
            provider=args.provider))

    if summaries:
        idx = RESULTS / "summary.json"
        existing = json.loads(idx.read_text()) if idx.exists() else []
        existing.extend([s for s in summaries if s])
        idx.write_text(json.dumps(existing, indent=2))
        print(f"\nSummary appended to {idx.relative_to(OUT)}")


if __name__ == "__main__":
    main()
