from pathlib import Path

import cv2
import numpy as np


for path in Path("d:/my_project/LAK_C014_S3_PF_18_package/scale_debug").glob("*_scale.png"):
    img = cv2.imread(str(path), 0)
    th = (img < 80).astype("uint8") * 255
    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for contour in contours:
        if cv2.contourArea(contour) > 20:
            boxes.append(cv2.boundingRect(contour))
    boxes = sorted(boxes, key=lambda b: (b[1], b[0]))
    print()
    print(path.name)
    print(boxes)
