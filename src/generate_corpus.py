"""
Generate the local document corpus used by all three dataset views.

500 documents (100 per class x 5 classes) so each dataset can hold a 400-example
frozen test set plus 50 separate tuning examples plus a small dev pool.
The same images back the RVL-CDIP / N24News / PetFinder views today; the real
dataset downloads replace them in place.
"""
import os
import sys
import random
import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import cv2

OUT = Path(__file__).resolve().parent.parent
DATA = OUT / "data" / "corpus"
DATA.mkdir(parents=True, exist_ok=True)

CLASSES = ["invoice", "receipt", "form", "memo", "legal"]
PER_CLASS = 100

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

COMPANIES = ["Acme Corp", "Globex", "Stark Industries", "Wayne Enterprises", "Umbrella Corp",
             "Initech", "Hooli", "Cyberdyne", "Soylent", "Massive Dynamic"]
ITEMS = ["Widget A", "Gadget B", "Service C", "License D", "Support E", "Module F", "Unit G"]
METHODS = ["Credit Card", "Cash", "Check", "Debit Card", "Transfer", "Mobile Pay"]
STATUSES = ["Single", "Married", "Head of Household", "Joint"]
SUBJECTS = ["Policy Update", "Meeting Reschedule", "Budget Review", "Office Closure",
            "Training", "Quarterly Review", "Safety Notice"]
BODIES = ["Please review the attached document.", "Kindly acknowledge receipt.",
          "Action required by EOD.", "No further action needed.",
          "See the schedule below for details."]
NAMES = ["John Doe", "Jane Smith", "Robert Johnson", "Emily Davis", "Michael Chen",
         "Sarah Wilson", "David Brown", "Laura Martinez"]
JUDGES = ["Judge Smith", "Judge Williams", "Judge Brown", "Judge Jones", "Judge Miller", "Judge Davis"]
RULINGS = ["GRANTED", "DENIED", "PENDING", "DISMISSED", "DEFAULTED"]


def rand_date(rng):
    return f"{rng.randint(2024, 2026):04d}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"


def render(path, class_name, rng, noise=0, skew_angle=0, font_size=18):
    lines = []
    for t in CLASS_TEMPLATES[class_name]:
        lines.append(t.format(
            num=rng.randint(1000, 99999), date=rand_date(rng),
            company=rng.choice(COMPANIES), item=rng.choice(ITEMS),
            qty=rng.randint(1, 100), price=round(rng.uniform(1, 200), 2),
            total=round(rng.uniform(10, 5000), 2), taxid=rng.randint(10000000, 99999999),
            method=rng.choice(METHODS), tax=round(rng.uniform(1, 500), 2),
            nitems=rng.randint(1, 20), status=rng.choice(STATUSES),
            income=round(rng.uniform(30000, 150000), 2), due=round(rng.uniform(0, 5000), 2),
            refund=round(rng.uniform(0, 3000), 2), name=rng.choice(NAMES),
            ssn=f"{rng.randint(100, 999)}-{rng.randint(10, 99)}-{rng.randint(1000, 9999)}",
            recipient=rng.choice(NAMES), sender=rng.choice(NAMES),
            subject=rng.choice(SUBJECTS), body=rng.choice(BODIES),
            case=f"CV-{rng.randint(2024, 2026)}-{rng.randint(100, 999)}",
            plaintiff=rng.choice(NAMES), defendant=rng.choice(NAMES),
            judge=rng.choice(JUDGES), room=f"Courtroom {rng.randint(1, 10)}",
            ruling=rng.choice(RULINGS),
        ))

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
        arr = np.clip(arr.astype(int) + rng.randint(-noise, noise + 1), 0, 255).astype(np.uint8)
    img = Image.fromarray(arr)
    if skew_angle:
        img = img.rotate(skew_angle, expand=True, fillcolor="white")
    img.save(path)


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 42
    rng = random.Random(seed)
    np.random.seed(seed)
    count = 0
    for cls in CLASSES:
        for j in range(PER_CLASS):
            path = DATA / f"{cls}_{j:03d}.png"
            if path.exists():
                continue
            noise = rng.choice([0, 0, 30, 60, 20])
            skew = rng.choice([0, 0, 0, 5, 10, 15])
            fs = rng.choice([18, 18, 14, 12])
            render(str(path), cls, rng, noise=noise, skew_angle=skew, font_size=fs)
            count += 1
    total = len(list(DATA.glob("*.png")))
    print(f"Generated {count} new documents; corpus now holds {total} in {DATA}")


if __name__ == "__main__":
    main()
