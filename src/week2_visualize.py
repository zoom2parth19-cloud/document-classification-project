import cv2
import numpy as np
import os

DATA = "/Users/parthkumar/document-classification-project/data/week2"
OUT = "/Users/parthkumar/document-classification-project/data/week2"

doc = cv2.imread(os.path.join(DATA, "doc_00.png"))
tmpl = cv2.imread(os.path.join(DATA, "template_logo.png"))
res = cv2.matchTemplate(doc, tmpl, cv2.TM_CCOEFF_NORMED)
minv, maxv, minloc, maxloc = cv2.minMaxLoc(res)
h, w = tmpl.shape[:2]
top_left = maxloc
bottom_right = (top_left[0] + w, top_left[1] + h)
cv2.rectangle(doc, top_left, bottom_right, (0, 255, 0), 3)
cv2.putText(doc, f"TM_CCOEFF_NORMED = {maxv:.3f}", (top_left[0], top_left[1] - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
cv2.imwrite(os.path.join(OUT, "match_visual.png"), doc)
print("saved match_visual.png")
