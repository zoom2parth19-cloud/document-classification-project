import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pytesseract
import os
import json
import random
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

OUT = "/Users/parthkumar/document-classification-project"
DATA = os.path.join(OUT, "data", "week4")
os.makedirs(DATA, exist_ok=True)

random.seed(42)
np.random.seed(42)

# ---------- document classes (mimicking RVL-CDIP categories) ----------
CLASSES = ["invoice", "receipt", "form", "memo", "legal"]

CLASS_TEMPLATES = {
    "invoice": [
        "INVOICE", "INVOICE NO: {num}", "DATE: {date}", "BILL TO: {company}",
        "ITEM: {item}", "QTY: {qty}", "UNIT PRICE: ${price}", "TOTAL: ${total}",
        "PAYMENT TERMS: Net 30", "TAX ID: {taxid}",
    ],
    "receipt": [
        "RECEIPT", "STORE: {company}", "DATE: {date}", "TOTAL: ${total}",
        "TAX: ${tax}", "PAYMENT: {method}", "ITEMS: {nitems}", "THANK YOU",
    ],
    "form": [
        "FORM 1040", "U.S. INDIVIDUAL INCOME TAX RETURN", "FILING STATUS: {status}",
        "INCOME: ${income}", "TAX DUE: ${due}", "REFUND: ${refund}", "SIGNATURE: {name}",
        "DATE: {date}", "SSN: {ssn}",
    ],
    "memo": [
        "CONFIDENTIAL MEMO", "TO: {recipient}", "FROM: {sender}", "SUBJECT: {subject}",
        "DATE: {date}", "BODY: {body}", "PLEASE READ CAREFULLY", "ACTION REQUIRED",
    ],
    "legal": [
        "LEGAL NOTICE", "CASE NUMBER: {case}", "PLAINTIFF: {plaintiff}",
        "DEFENDANT: {defendant}", "HEARING DATE: {date}", "JUDGE: {judge}",
        "COURTROOM: {room}", "RULING: {ruling}", "NOTICE OF APPEAL",
    ],
}

COMPANIES = ["Acme Corp", "Globex", "Stark Industries", "Wayne Enterprises", "Umbrella Corp"]
ITEMS = ["Widget A", "Gadget B", "Service C", "License D", "Support E"]
METHODS = ["Credit Card", "Cash", "Check", "Debit Card", "Transfer"]
STATUSES = ["Single", "Married", "Head of Household"]
SUBJECTS = ["Policy Update", "Meeting Reschedule", "Budget Review", "Office Closure", "Training"]
BODIES = ["Please review the attached document.", "Kindly acknowledge receipt.", "Action required by EOD.", "No further action needed."]
NAMES = ["John Doe", "Jane Smith", "Robert Johnson", "Emily Davis", "Michael Chen"]
JUDGES = ["Judge Smith", "Judge Williams", "Judge Brown", "Judge Jones", "Judge Miller"]
RULINGS = ["GRANTED", "DENIED", "PENDING", "DISMISSED"]

def rand_date():
    m = random.randint(1, 12)
    d = random.randint(1, 28)
    y = random.randint(2024, 2026)
    return f"{y:04d}-{m:02d}-{d:02d}"

def render_document(path, class_name, noise=0, skew_angle=0, font_size=18):
    template = CLASS_TEMPLATES[class_name]
    lines = []
    for t in template:
        line = t.format(
            num=random.randint(1000, 99999),
            date=rand_date(),
            company=random.choice(COMPANIES),
            item=random.choice(ITEMS),
            qty=random.randint(1, 100),
            price=round(random.uniform(1, 200), 2),
            total=round(random.uniform(10, 5000), 2),
            taxid=random.randint(10000000, 99999999),
            method=random.choice(METHODS),
            tax=round(random.uniform(1, 500), 2),
            nitems=random.randint(1, 20),
            status=random.choice(STATUSES),
            income=round(random.uniform(30000, 150000), 2),
            due=round(random.uniform(0, 5000), 2),
            refund=round(random.uniform(0, 3000), 2),
            name=random.choice(NAMES),
            ssn=f"{random.randint(100,999)}-{random.randint(10,99)}-{random.randint(1000,9999)}",
            recipient=random.choice(NAMES),
            sender=random.choice(NAMES),
            subject=random.choice(SUBJECTS),
            body=random.choice(BODIES),
            case=f"CV-{random.randint(2024,2026)}-{random.randint(100,999)}",
            plaintiff=random.choice(NAMES),
            defendant=random.choice(NAMES),
            judge=random.choice(JUDGES),
            room=f"Courtroom {random.randint(1, 10)}",
            ruling=random.choice(RULINGS),
        )
        lines.append(line)

    W, H = 900, 1200
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", font_size)
    except Exception:
        font = ImageFont.load_default()
    y = 60
    for line in lines:
        d.text((40, y), line, fill="black", font=font)
        y += 50
    arr = np.array(img)
    if noise:
        arr = np.clip(arr.astype(int) + np.random.randint(-noise, noise + 1, arr.shape), 0, 255).astype(np.uint8)
    img = Image.fromarray(arr)
    if skew_angle:
        img = img.rotate(skew_angle, expand=True, fillcolor="white")
    img.save(path)
    return cv2.imread(path)

# ---------- generate 400 documents ----------
N_PER_CLASS = 80  # 5 classes x 80 = 400
doc_records = []
for cls in CLASSES:
    for j in range(N_PER_CLASS):
        name = f"{cls}_{j:03d}.png"
        path = os.path.join(DATA, name)
        noise = random.choice([0, 0, 30, 60])
        skew = random.choice([0, 0, 0, 5, 10])
        fs = random.choice([18, 14, 18])
        render_document(path, cls, noise=noise, skew_angle=skew, font_size=fs)
        doc_records.append({"file": name, "label": cls, "path": path})

print(f"Generated {len(doc_records)} documents across {CLASSES}")

# ---------- OCR + cleaning ----------
def clean_image_for_ocr(img):
    """grayscale -> Otsu threshold -> conservative deskew -> RGB PIL"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # conservative deskew
    gray_not = cv2.bitwise_not(thresh)
    coords = np.column_stack(np.where(gray_not > 0))
    angle = 0.0
    if len(coords) > 0:
        a = cv2.minAreaRect(coords)[-1]
        if a < -45:
            a = -(90 + a)
        else:
            a = -a
        if 0.5 < abs(a) <= 30:
            (h, w) = img.shape[:2]
            center = (w // 2, h // 2)
            M = cv2.getRotationMatrix2D(center, a, 1.0)
            thresh = cv2.warpAffine(thresh, M, (w, h), flags=cv2.INTER_CUBIC,
                                    borderMode=cv2.BORDER_REPLICATE)
            angle = a
    return Image.fromarray(cv2.cvtColor(thresh, cv2.COLOR_GRAY2RGB)), angle

ocr_texts = []
labels = []
skip = 0
for rec in doc_records:
    img = cv2.imread(rec["path"])
    if img is None:
        skip += 1
        continue
    pil_clean, _ = clean_image_for_ocr(img)
    text = pytesseract.image_to_string(pil_clean).strip()
    ocr_texts.append(text)
    labels.append(rec["label"])

print(f"OCR complete. {len(ocr_texts)} texts, {skip} skipped")

# ---------- TF-IDF + Logistic Regression ----------
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), stop_words="english")
X = vectorizer.fit_transform(ocr_texts)
y = np.array(labels)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

clf = LogisticRegression(max_iter=2000)
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)
acc = accuracy_score(y_test, y_pred)
macro_f1 = f1_score(y_test, y_pred, average="macro")
cm = confusion_matrix(y_test, y_pred, labels=CLASSES)

print("\n=== Approach A Baseline Results ===")
print(f"Train docs: {len(y_train)}, Test docs: {len(y_test)}")
print(f"Accuracy: {acc:.4f}")
print(f"Macro-F1: {macro_f1:.4f}")
print("\nClassification report:")
print(classification_report(y_test, y_pred, labels=CLASSES))
print("\nConfusion matrix (rows=true, cols=pred):")
print(cm)

results = {
    "n_docs": len(ocr_texts),
    "n_classes": len(CLASSES),
    "classes": CLASSES,
    "train_size": int(len(y_train)),
    "test_size": int(len(y_test)),
    "accuracy": float(acc),
    "macro_f1": float(macro_f1),
    "confusion_matrix": cm.tolist(),
    "classification_report": classification_report(y_test, y_pred, labels=CLASSES, output_dict=True),
    "approach": "A",
    "description": "Tesseract OCR -> TF-IDF -> Logistic Regression",
}

with open(os.path.join(DATA, "approach_a_baseline.json"), "w") as f:
    json.dump(results, f, indent=2)

print(f"\nSaved results to {os.path.join(DATA, 'approach_a_baseline.json')}")
