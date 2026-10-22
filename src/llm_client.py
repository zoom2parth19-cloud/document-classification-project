"""
LLM client: one function, example in -> label out.

Handles rate limits with waits and retries, logs seconds and tokens per call,
and records the exact model ID and date for every request.
Supports a hosted OpenAI-compatible endpoint and a local Ollama server.
"""
import os
import json
import time
import random
import datetime as dt
import base64
import urllib.request
import urllib.error

# ---------------------------------------------------------------- config
MODEL_ID = os.environ.get("LLM_MODEL_ID", "gpt-4o-mini-2024-07-18")
MODEL_DATE = os.environ.get("LLM_MODEL_DATE", "2026-10-18")
PROVIDER = os.environ.get("LLM_PROVIDER", "hosted")  # "hosted" | "ollama" | "mock"
API_BASE = os.environ.get("LLM_API_BASE", "https://api.openai.com/v1/chat/completions")
OLLAMA_BASE = os.environ.get("OLLAMA_BASE", "http://localhost:11434/api/generate")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.1-vision:8b")
API_KEY = os.environ.get("OPENAI_API_KEY", "")

MAX_RETRIES = int(os.environ.get("LLM_MAX_RETRIES", "5"))
BASE_WAIT = float(os.environ.get("LLM_BASE_WAIT", "2.0"))
REQUEST_TIMEOUT = int(os.environ.get("LLM_TIMEOUT", "60"))

# cost per 1M tokens (input, output) in USD; override per model as needed
COST_PER_MTOK = {
    "gpt-4o-mini-2024-07-18": (0.15, 0.60),
    "gpt-4o-2024-08-06": (2.50, 10.00),
}
DEFAULT_COST_PER_MTOK = (1.00, 3.00)


def _now():
    return dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z")


def encode_image(path):
    """Base64-encode an image file for multimodal requests."""
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def build_messages(ocr_text, allowed_labels, image_path=None, text_fields=None,
                   table_fields=None, few_shot=None):
    """
    Approach A/B/C prompt construction.
      Approach B -> ocr_text (+ optional text/table fields)
      Approach C -> ocr_text + raw image
    """
    label_list = ", ".join(allowed_labels)
    system = (
        "You are a document classifier. "
        f"Classify the document into exactly one of these labels: {label_list}. "
        'Return ONLY valid JSON of the form {"label": "<one allowed label>"}. '
        "No markdown, no explanation, no extra keys."
    )

    user_parts = []
    if image_path:
        user_parts.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{encode_image(image_path)}"},
        })
    if ocr_text:
        user_parts.append({"type": "text", "text": f"Document OCR text:\n\"\"\"\n{ocr_text}\n\"\"\""})
    if text_fields:
        fields = "\n".join(f"{k}: {v}" for k, v in text_fields.items())
        user_parts.append({"type": "text", "text": f"Text fields:\n{fields}"})
    if table_fields:
        fields = "\n".join(f"{k}: {v}" for k, v in table_fields.items())
        user_parts.append({"type": "text", "text": f"Table fields:\n{fields}"})

    content = user_parts if len(user_parts) > 1 else user_parts[0]["text"]

    messages = [{"role": "system", "content": system}]
    if few_shot:
        for ex in few_shot:
            messages.append({"role": "user", "content": f"Document text:\n{ex['text']}"})
            messages.append({"role": "assistant", "content": json.dumps({"label": ex["label"]})})
    messages.append({"role": "user", "content": content})
    return messages


def _parse_label(raw, allowed_labels):
    """Parse JSON label; fall back to substring scan; mark validity."""
    if raw is None:
        return None, False
    try:
        parsed = json.loads(raw)
        label = parsed.get("label") if isinstance(parsed, dict) else None
    except Exception:
        label = None
    if label is None and isinstance(raw, str):
        low = raw.lower()
        for l in allowed_labels:
            if l in low:
                label = l
                break
    return label, (label in allowed_labels)


def call_model(messages, allowed_labels, model_id=None, model_date=None,
               provider=None, max_retries=None):
    """
    Make one model call and return a call record.
    Retries on rate limits (429) and transient errors with exponential backoff.
    """
    model_id = model_id or MODEL_ID
    model_date = model_date or MODEL_DATE
    provider = provider or PROVIDER
    max_retries = max_retries or MAX_RETRIES

    start = time.time()
    record = {
        "model_id": model_id,
        "model_date": model_date,
        "provider": provider,
        "timestamp_utc": _now(),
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

    attempt = 0
    while attempt < max_retries:
        attempt += 1
        record["attempts"] = attempt
        try:
            if provider == "mock":
                time.sleep(random.uniform(0.2, 0.6))
                label = random.choice(allowed_labels)
                raw = json.dumps({"label": label})
                record["tokens_in"] = 20
                record["tokens_out"] = 5

            elif provider == "ollama":
                payload = {
                    "model": OLLAMA_MODEL,
                    "prompt": messages[-1]["content"] if isinstance(messages[-1]["content"], str)
                              else json.dumps(messages),
                    "format": "json",
                    "stream": False,
                    "options": {"temperature": 0},
                }
                req = urllib.request.Request(
                    OLLAMA_BASE, data=json.dumps(payload).encode(),
                    headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
                    body = json.loads(resp.read().decode())
                raw = body.get("response", "")
                record["tokens_in"] = body.get("prompt_eval_count")
                record["tokens_out"] = body.get("eval_count")

            else:  # hosted, OpenAI-compatible
                payload = {
                    "model": model_id,
                    "messages": messages,
                    "temperature": 0,
                    "response_format": {"type": "json_object"},
                }
                req = urllib.request.Request(
                    API_BASE,
                    data=json.dumps(payload).encode(),
                    headers={"Authorization": f"Bearer {API_KEY}",
                             "Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
                    body = json.loads(resp.read().decode())
                raw = body["choices"][0]["message"]["content"]
                usage = body.get("usage", {})
                record["tokens_in"] = usage.get("prompt_tokens")
                record["tokens_out"] = usage.get("completion_tokens")

            record["raw_response"] = raw
            label, valid = _parse_label(raw, allowed_labels)
            record["parsed_label"] = label
            record["valid_label"] = valid
            record["seconds"] = round(time.time() - start, 3)

            in_t, out_t = COST_PER_MTOK.get(model_id, DEFAULT_COST_PER_MTOK)
            if record["tokens_in"] and record["tokens_out"]:
                record["cost_usd"] = round(
                    (record["tokens_in"] * in_t + record["tokens_out"] * out_t) / 1_000_000, 6)
            break

        except urllib.error.HTTPError as e:
            body_text = ""
            try:
                body_text = e.read().decode()[:200]
            except Exception:
                pass
            last = f"HTTP {e.code}: {body_text}"
            record["error"] = last
            if e.code in (429, 500, 502, 503, 504):
                wait = min(BASE_WAIT * (2 ** (attempt - 1)) + random.uniform(0, 1), 60)
                time.sleep(wait)
                continue
            time.sleep(BASE_WAIT)
        except Exception as e:
            record["error"] = str(e)
            time.sleep(BASE_WAIT * attempt)

    if record["seconds"] is None:
        record["seconds"] = round(time.time() - start, 3)
    return record
