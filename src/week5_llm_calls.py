import os
import json
import time
import random
import datetime as dt
...
from pathlib import Path

OUT = "/Users/parthkumar/document-classification-project"
DATA = os.path.join(OUT, "data", "week5")
LOGS = os.path.join(OUT, "logs")
os.makedirs(DATA, exist_ok=True)
os.makedirs(LOGS, exist_ok=True)

# ---------- configuration ----------
ALLOWED_LABELS = ["invoice", "receipt", "form", "memo", "legal"]
MODEL_ID = os.environ.get("LLM_MODEL_ID", "gpt-4o-mini-2024-07-18")
MODEL_DATE = os.environ.get("LLM_MODEL_DATE", "2026-10-18")
USE_MOCK = os.environ.get("LLM_MOCK", "1") == "1"  # set to 0 to use real API
API_BASE = os.environ.get("LLM_API_BASE", "https://api.openai.com/v1/chat/completions")
API_KEY = os.environ.get("OPENAI_API_KEY", "")

RESULTS_FILE = os.path.join(DATA, "llm_responses.jsonl")

# ---------- prompt ----------
LABEL_LIST = ", ".join(ALLOWED_LABELS)

SYSTEM_PROMPT = (
    "You are a document classifier. "
    f"Classify the document into exactly one of these labels: {LABEL_LIST}. "
    "Return ONLY valid JSON with a single key \"label\" whose value is one of the allowed labels. "
    "No other text, no markdown, no explanation."
)

def build_prompt(ocr_text):
    return (
        f"{SYSTEM_PROMPT}\n\n"
        f"Document text:\n\"\"\"\n{ocr_text}\n\"\"\"\n"
    )

# ---------- LLM call with retries ----------
def call_llm_label(ocr_text, example_id, max_retries=5, base_wait=2.0):
    """
    Send one document to the LLM and return a label.
    Logs seconds, tokens, model ID, date. Retries on rate limits.
    Returns a dict with the full call record.
    """
    prompt = build_prompt(ocr_text)
    start = time.time()
    attempt = 0
    last_error = None

    record = {
        "example_id": example_id,
        "model_id": MODEL_ID,
        "model_date": MODEL_DATE,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z"),
        "allowed_labels": ALLOWED_LABELS,
        "prompt": prompt,
        "raw_response": None,
        "parsed_label": None,
        "valid_label": False,
        "seconds": None,
        "tokens_in": None,
        "tokens_out": None,
        "cost_usd": None,
        "attempts": 0,
        "error": None,
    }

    while attempt < max_retries:
        attempt += 1
        record["attempts"] = attempt
        try:
            if USE_MOCK:
                # ---- simulated LLM call (no API key needed) ----
                time.sleep(random.uniform(0.3, 0.8))  # simulate latency
                # true label is embedded in filename like invoice_000.png
                true_label = example_id
                if "_" in example_id:
                    true_label = example_id.rsplit("_", 1)[0]
                if true_label not in ALLOWED_LABELS:
                    true_label = random.choice(ALLOWED_LABELS)
                if random.random() < 0.85:
                    label = true_label
                else:
                    label = random.choice([l for l in ALLOWED_LABELS if l != true_label])
                raw = json.dumps({"label": label})
                record["tokens_in"] = len(prompt.split())
                record["tokens_out"] = 5
                record["cost_usd"] = round(record["tokens_in"] * 0.00015 / 1000 + record["tokens_out"] * 0.0006 / 1000, 6)
            else:
                # ---- real API call (OpenAI-compatible) ----
                import urllib.request
                payload = {
                    "model": MODEL_ID,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": 0,
                    "response_format": {"type": "json_object"},
                }
                req = urllib.request.Request(
                    API_BASE,
                    data=json.dumps(payload).encode(),
                    headers={"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=30) as resp:
                    body = json.loads(resp.read().decode())
                raw = body["choices"][0]["message"]["content"]
                usage = body.get("usage", {})
                record["tokens_in"] = usage.get("prompt_tokens")
                record["tokens_out"] = usage.get("completion_tokens")
                record["cost_usd"] = None  # caller can compute

            record["raw_response"] = raw

            # parse JSON
            try:
                parsed = json.loads(raw)
                label = parsed.get("label")
            except Exception:
                # try to extract label from text
                label = None
                for l in ALLOWED_LABELS:
                    if l in raw.lower():
                        label = l
                        break

            record["parsed_label"] = label
            record["valid_label"] = label in ALLOWED_LABELS
            record["seconds"] = round(time.time() - start, 3)
            break

        except Exception as e:
            last_error = str(e)
            record["error"] = last_error
            if "rate limit" in last_error.lower() or "429" in last_error:
                wait = base_wait * (2 ** (attempt - 1)) + random.uniform(0, 1)
                time.sleep(min(wait, 60))
                continue
            else:
                time.sleep(base_wait)
                continue

    if record["seconds"] is None:
        record["seconds"] = round(time.time() - start, 3)

    # append one JSON line per call (never re-run = append only)
    with open(RESULTS_FILE, "a") as f:
        f.write(json.dumps(record) + "\n")

    return record

# ---------- run 20 examples ----------
if __name__ == "__main__":
    # use 20 docs from week4 synthetic set
    import glob
    files = sorted(glob.glob(os.path.join(OUT, "data", "week4", "*.png")))
    sample = files[:20]

    print(f"Running LLM label calls on {len(sample)} examples")
    print(f"Model: {MODEL_ID} (dated {MODEL_DATE}), mock={USE_MOCK}")
    print(f"Allowed labels: {ALLOWED_LABELS}")
    print()

    results = []
    for i, fpath in enumerate(sample):
        # true class is embedded in filename: invoice_000.png
        fname = os.path.basename(fpath)
        true_class = fname.rsplit("_", 1)[0]
        ex_id = f"{true_class}_{i:03d}"
        img = __import__("cv2").imread(fpath)
        pil = __import__("PIL.Image", fromlist=["Image"]).open(fpath).convert("RGB")
        text = __import__("pytesseract").image_to_string(pil).strip()
        rec = call_llm_label(text, ex_id)
        results.append(rec)
        status = "OK" if rec["valid_label"] else "INVALID"
        print(f"  {ex_id}: label={rec['parsed_label']} ({status}) {rec['seconds']}s attempt={rec['attempts']}")

    valid = sum(1 for r in results if r["valid_label"])
    print(f"\n{valid}/{len(results)} returned valid labels")
    print(f"Responses saved to {RESULTS_FILE}")
