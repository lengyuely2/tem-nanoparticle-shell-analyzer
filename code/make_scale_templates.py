from pathlib import Path

import cv2
import numpy as np


PACKAGE_DIR = Path(__file__).resolve().parents[1]
TEMPLATE_DIR = PACKAGE_DIR / "scale_templates"
TEMPLATE_DIR.mkdir(exist_ok=True)

SOURCES = {
    "70": PACKAGE_DIR / "scale_debug" / "04222026 AuNRs@SiO2 20h__Thurs_E6_59_scale.png",
    "100": PACKAGE_DIR / "scale_debug" / "AuNRs@SiO2 48h-3__JHK07B_084_scale.png",
    "200": PACKAGE_DIR / "scale_debug" / "AuNRs@SiO2 48h-3__JHK07B_081_scale.png",
    "500": PACKAGE_DIR / "scale_debug" / "04222026 AuNRs@SiO2 20h__Thurs_E6_45_scale.png",
}


def extract_label_template(img):
    bright = (img > 245).astype("uint8") * 255
    contours, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
    inner = img[y + int(h * 0.42) : y + int(h * 0.92), x + int(w * 0.18) : x + int(w * 0.85)]
    binary = (inner < 120).astype("uint8") * 255
    ys, xs = np.where(binary > 0)
    if len(xs) == 0:
        return None
    pad = 8
    crop = binary[max(0, ys.min() - pad) : min(binary.shape[0], ys.max() + pad + 1), max(0, xs.min() - pad) : min(binary.shape[1], xs.max() + pad + 1)]
    return cv2.resize(crop, (160, 55), interpolation=cv2.INTER_NEAREST)


for label, src in SOURCES.items():
    img = cv2.imread(str(src), cv2.IMREAD_GRAYSCALE)
    if img is None:
        continue
    template = extract_label_template(img)
    if template is not None:
        cv2.imwrite(str(TEMPLATE_DIR / f"{label}.png"), template)
        print(f"wrote {label}.png")
