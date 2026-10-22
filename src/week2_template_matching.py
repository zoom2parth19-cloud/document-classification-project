import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import os
import json

OUT = "/Users/parthkumar/document-classification-project"
DATA = os.path.join(OUT, "data", "week2")
os.makedirs(DATA, exist_ok=True)

# ---------- synthetic template assets ----------
def make_logo(path, size=(80, 60)):
    """Distinctive 'logo' template: concentric circles + a star-ish cross."""
    img = Image.new("RGB", size, "white")
    d = ImageDraw.Draw(img)
    cx, cy = size[0] // 2, size[1] // 2
    d.ellipse([cx - 25, cy - 20, cx + 25, cy + 20], outline="black", width=3)
    d.ellipse([cx - 15, cy - 12, cx + 15, cy + 12], outline="black", width=2)
    d.line([cx, cy - 20, cx, cy + 20], fill="black", width=2)
    d.line([cx - 20, cy, cx + 20, cy], fill="black", width=2)
    d.text((cx - 14, cy - 8), "L", fill="black")
    img.save(path)
    return cv2.imread(path)

def make_stamp(path, size=(70, 70)):
    """'Stamp' template: rounded rectangle border with text inside."""
    img = Image.new("RGB", size, "white")
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([5, 5, size[0] - 6, size[1] - 6], radius=8, outline="black", width=3)
    d.ellipse([size[0] // 2 - 10, size[1] // 2 - 10, size[0] // 2 + 10, size[1] // 2 + 10], outline="black", width=2)
    d.text((size[0] // 2 - 12, size[1] // 2 - 6), "S", fill="black")
    img.save(path)
    return cv2.imread(path)

def make_letterhead(path, size=(200, 30)):
    """'Letterhead' template: horizontal bar with a small badge on left."""
    img = Image.new("RGB", size, "white")
    d = ImageDraw.Draw(img)
    d.rectangle([0, 8, size[0], size[1] - 8], fill="black")
    d.rectangle([5, 4, 40, size[1] - 4], fill="white")
    d.text((10, 6), "DOC", fill="black")
    img.save(path)
    return cv2.imread(path)

logo = make_logo(os.path.join(DATA, "template_logo.png"))
stamp = make_stamp(os.path.join(DATA, "template_stamp.png"))
letterhead = make_letterhead(os.path.join(DATA, "template_letterhead.png"))

print("templates:", logo.shape, stamp.shape, letterhead.shape)

# ---------- synthetic scanned documents ----------
def make_document(path, include_logo=True, include_stamp=True, include_letterhead=True,
                  noise=0, text_lines=6):
    """A4-ish scanned document with optional embedded templates."""
    W, H = 900, 1100
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    # letterhead strip at top
    if include_letterhead:
        lh = Image.open(os.path.join(DATA, "template_letterhead.png")).convert("RGB")
        img.paste(lh, (20, 20))
    # body text lines
    y = 80
    for i in range(text_lines):
        d.text((40, y), f"Line {i+1}: document content placeholder text here.", fill="black")
        y += 40
    # logo mid-page right
    if include_logo:
        lg = Image.open(os.path.join(DATA, "template_logo.png")).convert("RGB")
        img.paste(lg, (650, 300))
    # stamp bottom-left
    if include_stamp:
        st = Image.open(os.path.join(DATA, "template_stamp.png")).convert("RGB")
        img.paste(st, (50, 950))
    # add noise
    if noise:
        arr = np.array(img)
        arr = np.clip(arr.astype(int) + np.random.randint(-noise, noise + 1, arr.shape), 0, 255).astype(np.uint8)
        img = Image.fromarray(arr)
    img.save(path)
    return cv2.imread(path)

docs = []
for i in range(10):
    p = os.path.join(DATA, f"doc_{i:02d}.png")
    docs.append(make_document(p, noise=15 + i * 3, text_lines=5 + i % 4))

print("documents:", len(docs))

# ---------- matchTemplate: all six methods ----------
METHODS = {
    "TM_CCOEFF": cv2.TM_CCOEFF,
    "TM_CCOEFF_NORMED": cv2.TM_CCOEFF_NORMED,
    "TM_CCORR": cv2.TM_CCORR,
    "TM_CCORR_NORMED": cv2.TM_CCORR_NORMED,
    "TM_SQDIFF": cv2.TM_SQDIFF,
    "TM_SQDIFF_NORMED": cv2.TM_SQDIFF_NORMED,
}

SQDIFF = {"TM_SQDIFF", "TM_SQDIFF_NORMED"}

def match_one(doc, tmpl, method):
    res = cv2.matchTemplate(doc, tmpl, method)
    minv, maxv, minloc, maxloc = cv2.minMaxLoc(res)
    if method in SQDIFF:
        best = minv
        bestloc = minloc
    else:
        best = maxv
        bestloc = maxloc
    return best, bestloc, res

print("\n=== Single-template match on doc_00 (logo) ===")
for name, method in METHODS.items():
    val, loc, _ = match_one(docs[0], logo, method)
    print(f"{name:20s} score={val: .4f} loc={loc}")

# ---------- multi-object: all matches above 0.8 threshold ----------
print("\n=== Multi-object logo matches (threshold 0.8) on doc_00 ===")
res = cv2.matchTemplate(docs[0], logo, cv2.TM_CCOEFF_NORMED)
locs = np.where(res >= 0.8)
matches = list(zip(*locs[::-1]))  # (x, y)
print("matches above 0.8:", matches, "count:", len(matches))

# ---------- degradation: resize and rotate ----------
def rotate_image(img, angle):
    (h, w) = img.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), borderValue=(255, 255, 255))

results = {"methods": {}, "multi_object": {}, "degradation": {}}

# method scores on logo across all docs
for name, method in METHODS.items():
    scores = []
    for doc in docs:
        val, loc, _ = match_one(doc, logo, method)
        scores.append(val)
    results["methods"][name] = {"scores": scores, "mean": float(np.mean(scores))}

# multi-object on all docs
for i, doc in enumerate(docs):
    res = cv2.matchTemplate(doc, logo, cv2.TM_CCOEFF_NORMED)
    locs = np.where(res >= 0.8)
    matches = list(zip(*locs[::-1]))
    results["multi_object"][f"doc_{i:02d}"] = len(matches)

# ---------- degradation: document-level resize and rotate ----------
print("\n=== Degradation: document resize (logo scales with doc) ===")
doc_resize = {}
for scale in [1.0, 1.1, 1.2, 1.3, 1.5]:
    h, w = docs[0].shape[:2]
    scaled_doc = cv2.resize(docs[0], (int(w * scale), int(h * scale)))
    row = {}
    for name, method in METHODS.items():
        if "NORMED" in name:
            val, loc, _ = match_one(scaled_doc, logo, method)
            row[name] = float(val)
    doc_resize[f"scale_{scale}"] = row
    print(f"doc scale {scale}: " + "  ".join(f"{k}={v:.4f}" for k, v in row.items()))
results["degradation"]["doc_resize"] = doc_resize

print("\n=== Degradation: document rotation (logo rotates with doc) ===")
doc_rotate = {}
for angle in [0, 5, 10, 15, 20, 30, 45]:
    rot_doc = rotate_image(docs[0], angle)
    row = {}
    for name, method in METHODS.items():
        if "NORMED" in name:
            val, loc, _ = match_one(rot_doc, logo, method)
            row[name] = float(val)
    doc_rotate[f"rotate_{angle}"] = row
    print(f"doc rotate {angle}: " + "  ".join(f"{k}={v:.4f}" for k, v in row.items()))
results["degradation"]["doc_rotate"] = doc_rotate

# also template-side rotation (template rotated, doc upright) for completeness
print("\n=== Degradation: template rotation (doc upright, template rotated) ===")
tmpl_rotate = {}
for angle in [0, 5, 10, 15, 20, 30, 45]:
    rot_tmpl = rotate_image(logo, angle)
    val, loc, _ = match_one(docs[0], rot_tmpl, cv2.TM_CCOEFF_NORMED)
    tmpl_rotate[f"rotate_{angle}"] = float(val)
    print(f"template rotate {angle}: score={val:.4f}")
results["degradation"]["tmpl_rotate"] = tmpl_rotate


with open(os.path.join(DATA, "results.json"), "w") as f:
    json.dump(results, f, indent=2)

print("\nSaved results to", os.path.join(DATA, "results.json"))
