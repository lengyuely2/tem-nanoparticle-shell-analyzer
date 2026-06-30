import sys
import types
from pathlib import Path

import cv2
import numpy as np


PACKAGE_DIR = Path(__file__).resolve().parents[1]
IDE_ROOT = PACKAGE_DIR / "external_tools" / "imagedataextractor" / "imagedataextractor"


def load_particle_segmenter():
    # Avoid importing imagedataextractor.__init__, which pulls document OCR deps
    # that are not needed for the BPartIS segmentation model.
    pkg = types.ModuleType("imagedataextractor")
    pkg.__path__ = [str(IDE_ROOT)]
    sys.modules["imagedataextractor"] = pkg
    from imagedataextractor.segment.model import ParticleSegmenter

    return ParticleSegmenter


def to_uint8(gray):
    if gray.dtype == np.uint8:
        return gray
    return cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype("uint8")


def main():
    image_path = PACKAGE_DIR / "extracted_tif" / "043026_3_1mM CTAB 30 TEOS" / "043026_038.tif"
    out_path = PACKAGE_DIR / "batch_results" / "bpartis_043026_038_result.png"

    gray = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if gray is None:
        raise RuntimeError(f"cannot read {image_path}")
    gray = to_uint8(gray)
    image = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)

    ParticleSegmenter = load_particle_segmenter()
    segmenter = ParticleSegmenter(bayesian=False, device="cpu")
    segmentation, _, _ = segmenter.segment(image)

    overlay = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    count = 0
    for label in np.unique(segmentation):
        if label == 0:
            continue
        mask = (segmentation == label).astype("uint8") * 255
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            if cv2.contourArea(contour) < 20:
                continue
            cv2.drawContours(overlay, [contour], 0, (0, 255, 255), 2)
            count += 1

    cv2.imwrite(str(out_path), overlay)
    print(f"bpartis_objects={count}")
    print(f"result={out_path}")


if __name__ == "__main__":
    main()
