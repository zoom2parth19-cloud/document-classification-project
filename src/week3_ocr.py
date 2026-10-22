import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pytesseract
import os
import json
import random

OUT = "/Users/parthkumar/document-classification-project"
DATA = os.path.join(OUT, "data", "week3")
os.makedirs(DATA, exist_ok=True)

random.seed(42)
np.random.seed(42)

# ---------- ground truth documents ----------
GROUND_TRUTHS = [
    "INVOICE", "INVOICE NO: 10293", "DATE: 2026-01-15", "BILL TO: Acme Corp",
    "ITEM: Widget A", "QTY: 10", "UNIT PRICE: $12.50", "TOTAL: $125.00",
    "RECEIPT", "STORE: FreshMart", "DATE: 2026-02-20", "TOTAL: $47.83",
    "TAX: $3.83", "PAYMENT: Credit Card", "FORM 1040", "U.S. INDIVIDUAL INCOME TAX RETURN",
    "FILING STATUS: Single", "INCOME: $52000", "TAX DUE: $0", "REFUND: $0",
    "CONFIDENTIAL MEMO", "TO: All Staff", "FROM: HR", "SUBJECT: Policy Update",
    "EFFECTIVE DATE: 2026-03-01", "PLEASE READ CAREFULLY", "CLASSIFIED",
    "LEGAL NOTICE", "CASE NUMBER: CV-2026-004", "PLAINTIFF: John Doe",
    "DEFENDANT: Roe Corp", "HEARING DATE: 2026-04-10", "JUDGE: Smith",
    "PRESIDING: Courtroom 3", "RULING: GRANTED", "NOTICE OF APPEAL",
]

def render_document(path, text_lines, noise=0, skew_angle=0, low_contrast=False,
                    blur=0, font_size=20):
    """Render a document image with ground-truth text lines."""
    W, H = 900, 1200
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", font_size)
    except Exception:
        font = ImageFont.load_default()
    y = 60
    for line in text_lines:
        d.text((40, y), line, fill="black", font=font)
        y += 55
    arr = np.array(img)
    if low_contrast:
        arr = (arr * 0.5 + 128).astype(np.uint8)
    if noise:
        arr = np.clip(arr.astype(int) + np.random.randint(-noise, noise + 1, arr.shape), 0, 255).astype(np.uint8)
    if blur:
        k = blur if blur % 2 == 1 else blur + 1
        arr = cv2.GaussianBlur(arr, (k, k), 0)
    img = Image.fromarray(arr)
    if skew_angle:
        img = img.rotate(skew_angle, expand=True, fillcolor="white")
    img.save(path)
    return cv2.imread(path)

# ---------- create 20 documents ----------
docs = []
specs = []
for i in range(20):
    name = f"doc_{i:02d}.png"
    path = os.path.join(DATA, name)
    lines = GROUND_TRUTHS[i % len(GROUND_TRUTHS): i % len(GROUND_TRUTHS) + 4]
    if len(lines) < 4:
        lines = GROUND_TRUTHS[:4]
    noise = [0, 0, 30, 30, 60, 0, 0, 30, 30, 60][i % 10]
    skew = [0, 0, 0, 10, 0, 0, 0, 0, 15, 0][i % 10]
    lc = i % 5 == 4
    bl = [0, 0, 0, 0, 0, 5, 0, 0, 0, 5][i % 10]
    fs = [20, 14, 20, 20, 20, 20, 12, 20, 20, 14][i % 10]
    img = render_document(path, lines, noise=noise, skew_angle=skew,
                          low_contrast=lc, blur=bl, font_size=fs)
    docs.append(img)
    specs.append({
        "file": name,
        "ground_truth": " | ".join(lines),
        "noise": noise,
        "skew": skew,
        "low_contrast": lc,
        "blur": bl,
        "font_size": fs,
    })

print(f"Generated {len(docs)} documents in {DATA}")

# ---------- deskew helper ----------
def deskew(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.bitwise_not(gray)
    thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
    coords = np.column_stack(np.where(thresh > 0))
    if len(coords) == 0:
        return img.copy(), 0.0
    angle = cv2.minAreaRect(coords)[-1]
    # Normalize OpenCV angle (range [-90, 0)) to a rotation angle
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle
    # Only rotate for plausible skew; skip near-0 and extreme artifacts
    if abs(angle) < 0.5 or abs(angle) > 30:
        return img.copy(), 0.0
    (h, w) = img.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC,
                             borderMode=cv2.BORDER_REPLICATE)
    return rotated, angle

# ---------- cleaning pipelines ----------
def clean_pipeline_a(img):
    """grayscale + Otsu threshold + deskew (conservative)"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    deskewed, angle = deskew(cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR))
    gray2 = cv2.cvtColor(deskewed, cv2.COLOR_BGR2GRAY)
    _, thresh2 = cv2.threshold(gray2, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return Image.fromarray(cv2.cvtColor(thresh2, cv2.COLOR_GRAY2RGB)), angle

def clean_pipeline_b(img):
    """grayscale + CLAHE + Otsu threshold + deskew (for low contrast)"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    deskewed, angle = deskew(cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR))
    gray2 = cv2.cvtColor(deskewed, cv2.COLOR_BGR2GRAY)
    gray2 = clahe.apply(gray2)
    _, thresh2 = cv2.threshold(gray2, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return Image.fromarray(cv2.cvtColor(thresh2, cv2.COLOR_GRAY2RGB)), angle

def clean_pipeline_c(img):
    """grayscale + adaptive threshold + deskew (handles uneven illumination)"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, 31, 11)
    deskewed, angle = deskew(cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR))
    gray2 = cv2.cvtColor(deskewed, cv2.COLOR_BGR2GRAY)
    thresh2 = cv2.adaptiveThreshold(gray2, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY, 31, 11)
    return Image.fromarray(cv2.cvtColor(thresh2, cv2.COLOR_GRAY2RGB)), angle

CLEAN_PIPELINES = {"A_gray_otsu_deskew": clean_pipeline_a,
                   "B_clahe_otsu_deskew": clean_pipeline_b,
                   "C_adaptive_deskew": clean_pipeline_c}

# ---------- OCR runner ----------
def ocr_string(pil_img, config=""):
    return pytesseract.image_to_string(pil_img, config=config).strip()

def ocr_data(pil_img, config=""):
    data = pytesseract.image_to_data(pil_img, config=config, output_type=pytesseract.Output.DICT)
    confs = [float(c) for c in data["conf"] if int(c) != -1]
    words = [w for w, c in zip(data["text"], data["conf"]) if int(c) != -1 and w.strip()]
    return words, confs

def char_error_rate(pred, truth):
    if not truth:
        return 1.0 if pred else 0.0
    m, n = len(pred), len(truth)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if pred[i - 1] == truth[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[m][n] / max(n, 1)

# ---------- PSM modes to test ----------
PSM_MODES = ["3", "6", "11", "12"]  # 3=auto, 6=single block, 11=sparse text, 12=sparse text+OSD

results = []

for i, (img, spec) in enumerate(zip(docs, specs)):
    name = spec["file"]
    truth = spec["ground_truth"]
    pil_orig = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

    # raw OCR (no cleaning), default psm
    raw_text = ocr_string(pil_orig)
    raw_words, raw_confs = ocr_data(pil_orig)
    raw_cer = char_error_rate(raw_text, truth)

    # try all cleaning pipelines, pick best by CER
    best_clean = None
    for pname, pfunc in CLEAN_PIPELINES.items():
        pil_clean, skew_est = pfunc(img)
        clean_text = ocr_string(pil_clean)
        clean_words, clean_confs = ocr_data(pil_clean)
        c_cer = char_error_rate(clean_text, truth)
        if best_clean is None or c_cer < best_clean["cer"]:
            best_clean = {
                "pipeline": pname,
                "cer": c_cer,
                "avg_conf": float(np.mean(clean_confs)) if clean_confs else 0.0,
                "n_words": len(clean_words),
                "text": clean_text,
                "skew_est": skew_est,
            }

    # PSM sweep on best-cleaned image
    psm_results = {}
    for psm in PSM_MODES:
        config = f"--psm {psm}"
        pil_clean, _ = CLEAN_PIPELINES[best_clean["pipeline"]](img)
        txt = ocr_string(pil_clean, config=config)
        _, confs = ocr_data(pil_clean, config=config)
        psm_results[psm] = {
            "cer": char_error_rate(txt, truth),
            "avg_conf": float(np.mean(confs)) if confs else 0.0,
            "n_words": len(txt.split()),
        }

    best_psm = min(psm_results, key=lambda p: psm_results[p]["cer"])

    results.append({
        "file": name,
        "ground_truth": truth,
        "raw_cer": round(raw_cer, 4),
        "raw_avg_conf": round(float(np.mean(raw_confs)) if raw_confs else 0.0, 3),
        "raw_n_words": len(raw_words),
        "clean_cer": round(best_clean["cer"], 4),
        "clean_pipeline": best_clean["pipeline"],
        "clean_avg_conf": round(best_clean["avg_conf"], 3),
        "clean_n_words": best_clean["n_words"],
        "skew_est": round(best_clean["skew_est"], 2),
        "best_psm": best_psm,
        "best_psm_cer": round(psm_results[best_psm]["cer"], 4),
        "psm": psm_results,
        "raw_text_preview": raw_text[:120],
        "clean_text_preview": best_clean["text"][:120],
    })

# ---------- summary table ----------
print("\n" + "=" * 100)
print(f"{'File':<8} {'Raw CER':<9} {'Raw Conf':<9} {'Clean CER':<10} {'Clean Conf':<11} {'Skew':<6} {'BestPSM':<8} {'BestPSM CER':<12}")
print("-" * 100)
for r in results:
    print(f"{r['file']:<8} {r['raw_cer']:<9} {r['raw_avg_conf']:<9} {r['clean_cer']:<10} "
          f"{r['clean_avg_conf']:<11} {r['skew_est']:<6} {r['best_psm']:<8} {r['best_psm_cer']:<12}")

raw_cers = [r["raw_cer"] for r in results]
clean_cers = [r["clean_cer"] for r in results]
print("-" * 100)
print(f"{'MEAN':<8} {np.mean(raw_cers):<9.4f} {'':<9} {np.mean(clean_cers):<10.4f} "
      f"{'':<11} {'':<6} {'':<8} {'':<12}")
print(f"{'IMPROVEMENT':<8} {np.mean(raw_cers) - np.mean(clean_cers):<9.4f} CER points lower after cleaning")

with open(os.path.join(DATA, "ocr_results.json"), "w") as f:
    json.dump({"specs": specs, "results": results}, f, indent=2)

print(f"\nSaved detailed results to {os.path.join(DATA, 'ocr_results.json')}")
