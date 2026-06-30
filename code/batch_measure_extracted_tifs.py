import csv
import re
import shutil
from pathlib import Path

import cv2
import numpy as np

from measure_black_object_membrane import (
    detect_black_objects,
    draw_line,
    draw_text_box,
    ellipse_axes,
    find_outer_width,
    sample_profile,
    to_uint8,
    write_density_outputs,
)


PACKAGE_DIR = Path(__file__).resolve().parents[1]
INPUT_DIR = PACKAGE_DIR / "extracted_tif"
OUTPUT_DIR = PACKAGE_DIR / "batch_results"
SCALE_TEMPLATE_DIR = PACKAGE_DIR / "scale_templates"
MAX_OBJECTS_PER_IMAGE = 30
SKIP_GROUP_NUMBERS = {"1", "2"}
GROUP_OBJECT_CAPS = {
    "3": 13,
    "4": 22,
    "5": 26,
    "6": 9,
}


def safe_stem(path: Path) -> str:
    return re.sub(r"[^A-Za-z0-9_.@+-]+", "_", path.stem).strip("_")


def group_number(group_dir: Path) -> str:
    match = re.match(r"^\d{6}_([1-6])_", group_dir.name)
    return match.group(1) if match else ""


def extract_scale_label_binary(gray):
    h, w = gray.shape
    crop = gray[int(h * 0.68) :, int(w * 0.35) :]
    bright = (crop > 245).astype("uint8") * 255
    contours, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    x, y, bw, bh = cv2.boundingRect(max(contours, key=cv2.contourArea))
    if bw < w * 0.15 or bh < h * 0.04:
        return None
    inner = crop[y + int(bh * 0.42) : y + int(bh * 0.92), x + int(bw * 0.18) : x + int(bw * 0.85)]
    binary = (inner < 120).astype("uint8") * 255
    ys, xs = np.where(binary > 0)
    if len(xs) == 0:
        return None
    pad = 8
    binary = binary[
        max(0, ys.min() - pad) : min(binary.shape[0], ys.max() + pad + 1),
        max(0, xs.min() - pad) : min(binary.shape[1], xs.max() + pad + 1),
    ]
    return cv2.resize(binary, (160, 55), interpolation=cv2.INTER_NEAREST)


def read_scale_label(gray):
    label_img = extract_scale_label_binary(gray)
    if label_img is None or not SCALE_TEMPLATE_DIR.exists():
        return None

    best_label = None
    best_score = -1.0
    second_score = -1.0
    for template_path in SCALE_TEMPLATE_DIR.glob("*.png"):
        if not template_path.stem.isdigit():
            continue
        template = cv2.imread(str(template_path), cv2.IMREAD_GRAYSCALE)
        if template is None:
            continue
        template = cv2.resize(template, (160, 55), interpolation=cv2.INTER_NEAREST)
        score = float((label_img == template).mean())
        if score > best_score:
            second_score = best_score
            best_score = score
            best_label = template_path.stem
        elif score > second_score:
            second_score = score

    if best_label is None or best_score < 0.72:
        return None
    if second_score >= 0 and best_score - second_score < 0.015:
        return None
    return float(best_label)


def detect_scale(gray, image_path=None):
    h, w = gray.shape
    crop_y0 = int(h * 0.70)
    crop_x0 = int(w * 0.35)
    crop = gray[crop_y0:h, crop_x0:w]
    mask = crop < 80
    best_run = 0

    for row in mask:
        padded = np.r_[False, row, False]
        changes = np.flatnonzero(padded[1:] != padded[:-1])
        if len(changes) < 2:
            continue
        runs = changes[1::2] - changes[::2]
        if len(runs):
            best_run = max(best_run, int(runs.max()))

    if best_run < w * 0.08:
        return None, None, None

    scale_nm = read_scale_label(gray)
    if scale_nm is None:
        return None, best_run, None
    return scale_nm / best_run, best_run, scale_nm


def scale_bar_bbox(gray):
    h, w = gray.shape
    crop_y0 = int(h * 0.64)
    crop_x0 = int(w * 0.20)
    crop = gray[crop_y0:h, crop_x0:w]
    bright = (crop > 240).astype("uint8") * 255
    contours, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    best_area = 0.0
    for contour in contours:
        x, y, bw, bh = cv2.boundingRect(contour)
        area = float(cv2.contourArea(contour))
        if bw < w * 0.12 or bh < h * 0.025:
            continue
        if y + bh < crop.shape[0] * 0.40:
            continue
        fill = area / max(float(bw * bh), 1e-6)
        if fill < 0.45:
            continue
        if area > best_area:
            best_area = area
            best = (x + crop_x0, y + crop_y0, bw, bh)
    return best


def overlaps_scale_bar_region(gray, bbox):
    scale_box = scale_bar_bbox(gray)
    if scale_box is None:
        return False
    h, w = gray.shape
    sx, sy, sw, sh = scale_box
    pad_x = max(8, int(sw * 0.12))
    pad_y = max(8, int(sh * 0.55))
    sx0 = max(0, sx - pad_x)
    sy0 = max(0, sy - pad_y)
    sx1 = min(w, sx + sw + pad_x)
    sy1 = min(h, sy + sh + pad_y)
    x, y, bw, bh = bbox
    x1 = x + bw
    y1 = y + bh
    return not (x1 < sx0 or x > sx1 or y1 < sy0 or y > sy1)


def contour_mean_intensity(gray, contour):
    x, y, w, h = cv2.boundingRect(contour)
    roi = gray[y : y + h, x : x + w]
    shifted = contour.copy()
    shifted[:, 0, 0] -= x
    shifted[:, 0, 1] -= y
    mask = np.zeros(roi.shape, dtype=np.uint8)
    cv2.drawContours(mask, [shifted], 0, 255, -1)
    pixels = roi[mask > 0]
    if len(pixels) == 0:
        return 255.0
    return float(np.mean(pixels))


def contour_solidity(contour):
    hull = cv2.convexHull(contour)
    hull_area = float(cv2.contourArea(hull))
    if hull_area <= 1e-6:
        return 0.0
    return float(cv2.contourArea(contour)) / hull_area


def contour_ellipse_iou(contour, ellipse):
    x, y, w, h = cv2.boundingRect(contour)
    pad = 6
    roi_w = w + pad * 2
    roi_h = h + pad * 2
    contour_mask = np.zeros((roi_h, roi_w), dtype=np.uint8)
    ellipse_mask = np.zeros((roi_h, roi_w), dtype=np.uint8)

    shifted = contour.copy()
    shifted[:, 0, 0] -= x - pad
    shifted[:, 0, 1] -= y - pad
    cv2.drawContours(contour_mask, [shifted], 0, 255, -1)

    (cx, cy), axes, angle = ellipse
    shifted_ellipse = ((cx - x + pad, cy - y + pad), axes, angle)
    cv2.ellipse(ellipse_mask, shifted_ellipse, 255, -1, cv2.LINE_AA)

    intersection = cv2.countNonZero(cv2.bitwise_and(contour_mask, ellipse_mask))
    union = cv2.countNonZero(cv2.bitwise_or(contour_mask, ellipse_mask))
    if union == 0:
        return 0.0
    return float(intersection) / union


def ellipse_dark_stats(gray, ellipse):
    (cx, cy), (axis_a, axis_b), angle = ellipse
    pad = int(max(axis_a, axis_b) * 0.65 + 8)
    x0 = max(0, int(cx - pad))
    y0 = max(0, int(cy - pad))
    x1 = min(gray.shape[1], int(cx + pad + 1))
    y1 = min(gray.shape[0], int(cy + pad + 1))
    if x1 <= x0 or y1 <= y0:
        return {
            "ellipse_mean": 255.0,
            "ellipse_dark_ratio": 0.0,
            "central_mean": 255.0,
            "central_dark_ratio": 0.0,
            "center_intensity": 255.0,
        }

    roi = cv2.GaussianBlur(gray[y0:y1, x0:x1], (5, 5), 0)
    full_mask = np.zeros(roi.shape, dtype=np.uint8)
    central_mask = np.zeros(roi.shape, dtype=np.uint8)
    shifted_center = (float(cx - x0), float(cy - y0))
    cv2.ellipse(full_mask, (shifted_center, (float(axis_a), float(axis_b)), float(angle)), 255, -1, cv2.LINE_AA)
    cv2.ellipse(central_mask, (shifted_center, (float(axis_a * 0.62), float(axis_b * 0.62)), float(angle)), 255, -1, cv2.LINE_AA)

    full_pixels = roi[full_mask > 0]
    central_pixels = roi[central_mask > 0]
    if len(full_pixels) == 0 or len(central_pixels) == 0:
        return {
            "ellipse_mean": 255.0,
            "ellipse_dark_ratio": 0.0,
            "central_mean": 255.0,
            "central_dark_ratio": 0.0,
            "center_intensity": 255.0,
        }

    dark_cutoff = 125.0
    center_x = int(np.clip(round(cx) - x0, 0, roi.shape[1] - 1))
    center_y = int(np.clip(round(cy) - y0, 0, roi.shape[0] - 1))
    return {
        "ellipse_mean": float(np.mean(full_pixels)),
        "ellipse_dark_ratio": float(np.mean(full_pixels <= dark_cutoff)),
        "central_mean": float(np.mean(central_pixels)),
        "central_dark_ratio": float(np.mean(central_pixels <= dark_cutoff)),
        "center_intensity": float(roi[center_y, center_x]),
    }


def object_is_isolated(obj, gray):
    x, y, w, h = obj["bbox"]
    width = obj["black_width_px"]
    length = obj["black_length_px"]
    pad = int(max(width * 2.2, length * 0.55, 18))
    x0 = max(0, x - pad)
    y0 = max(0, y - pad)
    x1 = min(gray.shape[1], x + w + pad)
    y1 = min(gray.shape[0], y + h + pad)
    if x1 <= x0 or y1 <= y0:
        return False

    roi = gray[y0:y1, x0:x1]
    shifted = obj["contour"].copy()
    shifted[:, 0, 0] -= x0
    shifted[:, 0, 1] -= y0

    current_mask = np.zeros(roi.shape, dtype=np.uint8)
    cv2.drawContours(current_mask, [shifted], 0, 255, -1)
    dilation = max(3, int(round(width * 0.28)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilation * 2 + 1, dilation * 2 + 1))
    current_mask = cv2.dilate(current_mask, kernel)

    search_mask = np.zeros(roi.shape, dtype=np.uint8)
    (cx, cy), _, angle = obj["ellipse"]
    search_ellipse = (
        (float(cx - x0), float(cy - y0)),
        (float(length * 1.35), float(width * 3.1)),
        float(angle),
    )
    cv2.ellipse(search_mask, search_ellipse, 255, -1, cv2.LINE_AA)

    blur = cv2.GaussianBlur(roi, (5, 5), 0)
    dark_limit = min(135.0, max(75.0, obj.get("mean_intensity", 45.0) + 50.0))
    dark_mask = (blur <= dark_limit).astype(np.uint8) * 255
    other_dark = cv2.bitwise_and(dark_mask, search_mask)
    other_dark[current_mask > 0] = 0
    other_dark = cv2.morphologyEx(other_dark, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    min_neighbor_area = max(24.0, obj["area_px2"] * 0.14)
    contours, _ = cv2.findContours(other_dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return all(cv2.contourArea(cnt) < min_neighbor_area for cnt in contours)


def candidate_from_contour(cnt, gray=None):
    if len(cnt) < 5:
        return None
    area = float(cv2.contourArea(cnt))
    if area <= 0:
        return None
    ellipse = cv2.fitEllipse(cnt)
    center, long_axis, short_axis, width_px, length_px = ellipse_axes(ellipse)
    ellipse_area = np.pi * width_px * length_px / 4.0
    fill_ratio = area / max(ellipse_area, 1e-6)
    moments = cv2.moments(cnt)
    if abs(moments["m00"]) > 1e-6:
        contour_centroid = np.array([moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]], dtype=np.float32)
    else:
        contour_centroid = center
    centroid_delta = float(np.linalg.norm(contour_centroid - center))
    x, y, bw, bh = cv2.boundingRect(cnt)
    obj = {
        "contour": cnt,
        "ellipse": ellipse,
        "center": center,
        "long_axis": long_axis,
        "short_axis": short_axis,
        "black_width_px": width_px,
        "black_length_px": length_px,
        "area_px2": area,
        "ellipse_fill_ratio": fill_ratio,
        "solidity": contour_solidity(cnt),
        "ellipse_iou": contour_ellipse_iou(cnt, ellipse),
        "centroid_delta_px": centroid_delta,
        "bbox": (x, y, bw, bh),
    }
    if gray is not None:
        obj["mean_intensity"] = contour_mean_intensity(gray, cnt)
        obj.update(ellipse_dark_stats(gray, ellipse))
    return obj


def split_touching_contour(contour, gray):
    x, y, w, h = cv2.boundingRect(contour)
    if w < 8 or h < 8:
        return [contour]

    roi = gray[y : y + h, x : x + w]
    shifted = contour.copy()
    shifted[:, 0, 0] -= x
    shifted[:, 0, 1] -= y

    mask = np.zeros(roi.shape, dtype=np.uint8)
    cv2.drawContours(mask, [shifted], 0, 255, -1)
    if cv2.countNonZero(mask) < 120:
        return [contour]

    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    if float(dist.max()) < 3.0:
        return [contour]

    markers_mask = (dist > dist.max() * 0.42).astype(np.uint8)
    markers_mask = cv2.morphologyEx(markers_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n_markers, markers = cv2.connectedComponents(markers_mask)
    if n_markers <= 2:
        return [contour]

    markers = markers + 1
    markers[mask == 0] = 0
    roi_color = cv2.cvtColor(roi, cv2.COLOR_GRAY2BGR)
    cv2.watershed(roi_color, markers)

    pieces = []
    for label in range(2, n_markers + 1):
        part = (markers == label).astype(np.uint8) * 255
        part = cv2.morphologyEx(part, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(part, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for sub in contours:
            if cv2.contourArea(sub) < 40 or len(sub) < 5:
                continue
            sub[:, 0, 0] += x
            sub[:, 0, 1] += y
            pieces.append(sub)

    return pieces if len(pieces) >= 2 else [contour]


def object_is_plausible(obj, gray, nm_per_pixel, scale_nm=None):
    h, w = gray.shape
    x, y, bw, bh = obj["bbox"]
    margin = max(3, int(min(h, w) * 0.003))
    if x <= margin or y <= margin or x + bw >= w - margin or y + bh >= h - margin:
        return False
    if y > h * 0.86 and x > w * 0.45:
        return False
    if overlaps_scale_bar_region(gray, obj["bbox"]):
        return False

    width = obj["black_width_px"]
    length = obj["black_length_px"]
    aspect = length / max(width, 1e-6)
    min_aspect = 1.40 if scale_nm and scale_nm <= 100 else 1.55
    if not min_aspect <= aspect <= 6.8:
        return False
    if not 0.55 <= obj["ellipse_fill_ratio"] <= 1.25:
        return False
    if obj.get("solidity", 0.0) < 0.86:
        return False
    if obj.get("ellipse_iou", 0.0) < 0.58:
        return False
    if obj.get("centroid_delta_px", 0.0) > width * 0.26:
        return False
    mean_intensity = obj.get("mean_intensity")
    if mean_intensity is None:
        mean_intensity = contour_mean_intensity(gray, obj["contour"])
        obj["mean_intensity"] = mean_intensity
    max_mean = 125 if scale_nm and scale_nm <= 100 else 115
    if mean_intensity > max_mean:
        return False
    max_core_mean = 118 if scale_nm and scale_nm <= 100 else 105
    if obj.get("central_mean", 255.0) > max_core_mean:
        return False
    if obj.get("center_intensity", 255.0) > max_core_mean + 18:
        return False
    if obj.get("ellipse_dark_ratio", 0.0) < 0.45:
        return False
    if obj.get("central_dark_ratio", 0.0) < 0.62:
        return False

    if nm_per_pixel:
        width_nm = width * nm_per_pixel
        length_nm = length * nm_per_pixel
        area_nm2 = obj["area_px2"] * nm_per_pixel * nm_per_pixel
        return 7.0 <= width_nm <= 55.0 and 14.0 <= length_nm <= 190.0 and area_nm2 >= 25.0

    return obj["area_px2"] >= 50.0


def merge_candidates(candidates):
    candidates = sorted(candidates, key=lambda o: o["area_px2"], reverse=True)
    kept = []
    for obj in candidates:
        center = obj["center"]
        duplicate = False
        for existing in kept:
            center_dist = float(np.linalg.norm(center - existing["center"]))
            max_dist = max(obj["black_width_px"], existing["black_width_px"], 12.0)
            if center_dist < max_dist:
                duplicate = True
                break
        if not duplicate:
            kept.append(obj)
    kept.sort(key=lambda o: (o["center"][1], o["center"][0]))
    return kept


def detect_adaptive_black_objects(gray, nm_per_pixel, scale_nm=None):
    candidates = []
    default_objects, _, threshold = detect_black_objects(gray, min_area=80, min_width=5, max_aspect=6.0, size_tolerance=10.0)
    for obj in default_objects:
        for contour in split_touching_contour(obj["contour"], gray):
            split_obj = candidate_from_contour(contour, gray)
            if split_obj is not None and object_is_plausible(split_obj, gray, nm_per_pixel, scale_nm):
                candidates.append(split_obj)

    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    local_bg = cv2.GaussianBlur(gray, (0, 0), 35)
    contrast = local_bg.astype(np.float32) - blur.astype(np.float32)
    if scale_nm and scale_nm <= 100:
        contrast_thresholds = (80, 60, 45, 35, 25, 18, 12)
    elif scale_nm and scale_nm >= 500:
        contrast_thresholds = (120, 100, 90, 80, 70, 60)
    else:
        contrast_thresholds = (100, 90, 80, 70, 60, 50)

    for contrast_threshold in contrast_thresholds:
        mask = (contrast > contrast_threshold).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            for contour in split_touching_contour(cnt, gray):
                obj = candidate_from_contour(contour, gray)
                if obj is None:
                    continue
                if object_is_plausible(obj, gray, nm_per_pixel, scale_nm):
                    candidates.append(obj)

    return merge_candidates(candidates), threshold


def target_diff_nm(scale_nm):
    if scale_nm and scale_nm <= 100:
        return 24.0
    if scale_nm and scale_nm >= 500:
        return 35.0
    return 32.0


def measurement_quality_score(black_nm, outer_nm, diff_nm, edge_left_nm=None, edge_right_nm=None, scale_nm=None):
    target = target_diff_nm(scale_nm)
    score = abs(diff_nm - target)
    score += max(0.0, outer_nm / max(black_nm, 1e-6) - 2.8) * 18.0
    if edge_left_nm is not None and edge_right_nm is not None:
        smaller = max(min(edge_left_nm, edge_right_nm), 1e-6)
        larger = max(edge_left_nm, edge_right_nm)
        score += (larger / smaller - 1.0) * 8.0
    return score


def max_membrane_extra_nm(scale_nm):
    if scale_nm and scale_nm <= 100:
        return 32.0
    if scale_nm and scale_nm >= 500:
        return 60.0
    return 48.0


def find_outer_width_profile(gray, obj, nm_per_pixel, scale_nm=None):
    if not nm_per_pixel:
        return None

    width = obj["black_width_px"]
    length = obj["black_length_px"]
    center = obj["center"]
    short = obj["short_axis"]
    long = obj["long_axis"]
    max_extra_px = max_membrane_extra_nm(scale_nm) / nm_per_pixel / 2.0
    line_results = []
    offsets = np.linspace(-0.30, 0.30, 7) * length

    for offset in offsets:
        normalized = abs(float(offset)) / max(length / 2.0, 1e-6)
        if normalized >= 0.82:
            continue
        if obj.get("object_shape") == "square":
            core_half = width / 2.0
        else:
            core_half = width / 2.0 * float(np.sqrt(max(0.0, 1.0 - normalized * normalized)))
        if core_half < width * 0.28:
            continue

        line_center = center + long * float(offset)
        half_len = int(core_half + max_extra_px + 12)
        if half_len <= core_half + 8:
            continue

        ts, pts, values = sample_profile(gray, line_center, short, half_len)
        smooth = cv2.GaussianBlur(values.reshape(1, -1), (1, 9), 0).ravel()
        endpoints = []
        edge_thicknesses = []
        failed = False

        for sign in (-1, 1):
            side = np.where((ts * sign) > core_half + 2)[0]
            side = side[np.argsort(ts[side] * sign)]
            if len(side) < 10:
                failed = True
                break

            dist = ts[side] * sign
            keep = dist <= core_half + max_extra_px
            side = side[keep]
            dist = dist[keep]
            if len(side) < 10:
                failed = True
                break

            vals = smooth[side]
            tail = vals[max(0, int(len(vals) * 0.72)) :]
            background = float(np.median(tail))
            deviation = np.abs(vals - background)
            peak_idx = int(np.argmax(deviation))
            peak_dev = float(deviation[peak_idx])
            if peak_dev < 7:
                failed = True
                break

            threshold = max(5.0, peak_dev * 0.34)
            end_idx = None
            for j in range(peak_idx + 1, len(deviation) - 2):
                if deviation[j] < threshold and deviation[j + 1] < threshold and deviation[j + 2] < threshold:
                    end_idx = j
                    break
            if end_idx is None:
                active = np.where(deviation >= threshold)[0]
                if len(active) == 0:
                    failed = True
                    break
                end_idx = int(active[-1])

            chosen = side[end_idx]
            endpoints.append(pts[chosen])
            edge_thicknesses.append(float(abs(ts[chosen]) - core_half))

        if failed or len(endpoints) != 2:
            continue
        smaller = max(min(edge_thicknesses), 1e-6)
        larger = max(edge_thicknesses)
        if larger / smaller > 2.8:
            continue
        p0, p1 = endpoints
        outer_width_px = float(np.linalg.norm(p1 - p0))
        line_results.append(
            {
                "outer_width_px": outer_width_px,
                "p0": p0,
                "p1": p1,
                "edge_left_px": edge_thicknesses[0],
                "edge_right_px": edge_thicknesses[1],
            }
        )

    if len(line_results) < 2:
        return None

    widths = np.array([result["outer_width_px"] for result in line_results], dtype=np.float32)
    median_width = float(np.median(widths))
    kept = [
        result
        for result in line_results
        if abs(result["outer_width_px"] - median_width) <= max(6.0, median_width * 0.22)
    ]
    if len(kept) < 2:
        return None

    widths = np.array([result["outer_width_px"] for result in kept], dtype=np.float32)
    median_width = float(np.median(widths))
    chosen = min(kept, key=lambda result: abs(result["outer_width_px"] - median_width))
    return (
        float(chosen["outer_width_px"]),
        chosen["p0"],
        chosen["p1"],
        chosen["edge_left_px"],
        chosen["edge_right_px"],
        True,
    )


def measurement_is_plausible(black_nm, outer_nm, diff_nm, edge_left_nm=None, edge_right_nm=None, outer_ellipse=None, scale_nm=None):
    if black_nm is None or outer_nm is None or diff_nm is None:
        return True
    if edge_left_nm is not None and edge_right_nm is not None:
        smaller = max(min(edge_left_nm, edge_right_nm), 1e-6)
        larger = max(edge_left_nm, edge_right_nm)
        if larger / smaller > 2.6:
            return False
    if not 5.0 <= black_nm <= 70.0:
        return False
    if not 7.0 <= diff_nm <= 70.0:
        return False
    if not black_nm < outer_nm <= 150.0:
        return False
    if outer_nm / max(black_nm, 1e-6) > 4.6:
        return False
    return True


def annotate_image(image_path: Path, out_image: Path, max_objects: int = MAX_OBJECTS_PER_IMAGE):
    gray_raw = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if gray_raw is None:
        return [], "cannot read image", None

    gray = to_uint8(gray_raw)
    nm_per_pixel, scale_bar_px, scale_nm = detect_scale(gray, image_path)
    objects, threshold = detect_adaptive_black_objects(gray, nm_per_pixel, scale_nm)
    overlay = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    values_nm = []
    measurements = []

    for obj in objects:
        outer = find_outer_width_profile(gray, obj, nm_per_pixel, scale_nm)
        if outer is None:
            continue

        membrane_width_px, outer_p0, outer_p1, edge_left_px, edge_right_px, outer_ellipse = outer
        center = obj["center"]
        short = obj["short_axis"]
        black_width_px = obj["black_width_px"]
        black_p0 = center - short * black_width_px / 2.0
        black_p1 = center + short * black_width_px / 2.0

        diff_px = membrane_width_px - black_width_px
        thickness_px = diff_px / 2.0
        if nm_per_pixel:
            black_nm = black_width_px * nm_per_pixel
            outer_nm = membrane_width_px * nm_per_pixel
            diff_nm = diff_px * nm_per_pixel
            thickness_nm = thickness_px * nm_per_pixel
            edge_left_nm = edge_left_px * nm_per_pixel if edge_left_px is not None else None
            edge_right_nm = edge_right_px * nm_per_pixel if edge_right_px is not None else None
            if not measurement_is_plausible(
                black_nm,
                outer_nm,
                diff_nm,
                edge_left_nm=edge_left_nm,
                edge_right_nm=edge_right_nm,
                outer_ellipse=outer_ellipse,
                scale_nm=scale_nm,
            ):
                continue
            score = measurement_quality_score(
                black_nm,
                outer_nm,
                diff_nm,
                edge_left_nm=edge_left_nm,
                edge_right_nm=edge_right_nm,
                scale_nm=scale_nm,
            )
        else:
            continue

        measurements.append(
            {
                "score": score,
                "obj": obj,
                "outer": outer,
                "black_p0": black_p0,
                "black_p1": black_p1,
                "black_nm": black_nm,
                "outer_nm": outer_nm,
                "thickness_nm": thickness_nm,
                "center": center,
            }
        )

    measurements.sort(key=lambda item: item["score"])
    selected = measurements[:max_objects]

    for label_id, item in enumerate(selected, start=1):
        obj = item["obj"]
        membrane_width_px, outer_p0, outer_p1, edge_left_px, edge_right_px, outer_ellipse = item["outer"]
        cv2.drawContours(overlay, [obj["contour"]], 0, (0, 180, 255), 2)
        cv2.ellipse(overlay, obj["ellipse"], (0, 220, 255), 1, cv2.LINE_AA)
        # Draw only the measured membrane width line; skip oversized cyan ellipses to avoid visual overstatement.
        draw_line(overlay, item["black_p0"], item["black_p1"], (0, 0, 255), 3)
        draw_line(overlay, outer_p0, outer_p1, (255, 255, 0), 2)
        draw_line(overlay, outer_p0, item["black_p0"], (0, 255, 0), 2)
        draw_line(overlay, item["black_p1"], outer_p1, (0, 255, 0), 2)
        cv2.putText(
            overlay,
            str(label_id),
            tuple(np.rint(item["center"] + np.array([8, -8])).astype(int)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        values_nm.append(float(item["thickness_nm"]))
        draw_text_box(
            overlay,
            [
                f"#{label_id} in {item['black_nm']:.1f} nm",
                f"out {item['outer_nm']:.1f} nm",
                f"thick {item['thickness_nm']:.1f} nm",
            ],
            item["center"] + np.array([14, 58], dtype=np.float32),
        )

    cv2.imwrite(str(out_image), overlay)
    note = "" if nm_per_pixel else "scale bar not detected; excluded from total density"
    return values_nm, note, {"threshold": threshold, "scale_bar_px": scale_bar_px, "scale_nm": scale_nm, "objects": len(selected)}


def main():
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    group_dirs = [path for path in sorted(INPUT_DIR.iterdir()) if path.is_dir()]
    processed_rows = []
    skipped_rows = []
    total_images = 0
    total_values = 0

    fieldnames = ["group", "image", "result_image", "measured_objects", "density_values_count", "scale_bar_px", "scale_nm", "dark_threshold", "note"]

    for group_dir in group_dirs:
        number = group_number(group_dir)
        if number in SKIP_GROUP_NUMBERS:
            skipped_rows.append({"group": group_dir.name, "reason": "skipped group 1/2"})
            print(f"[skip] {group_dir.name}")
            continue

        image_paths = sorted(group_dir.glob("*.tif")) + sorted(group_dir.glob("*.tiff"))
        group_output_dir = OUTPUT_DIR / safe_stem(group_dir)
        result_image_dir = group_output_dir / "result_images"
        result_image_dir.mkdir(parents=True, exist_ok=True)
        summary_csv = group_output_dir / "batch_run_summary.csv"
        density_png = group_output_dir / "density.png"
        density_csv = group_output_dir / "density.csv"

        group_density_values = []
        summary_rows = []
        for i, image_path in enumerate(image_paths, start=1):
            out_image = result_image_dir / f"{i:03d}_{safe_stem(image_path)}_result.png"
            values_nm, note, meta = annotate_image(image_path, out_image, max_objects=GROUP_OBJECT_CAPS.get(number, MAX_OBJECTS_PER_IMAGE))
            group_density_values.extend(values_nm)
            summary_rows.append(
                {
                    "group": group_dir.name,
                    "image": str(image_path),
                    "result_image": str(out_image),
                    "measured_objects": meta["objects"] if meta else 0,
                    "density_values_count": len(values_nm),
                    "scale_bar_px": meta["scale_bar_px"] if meta else "",
                    "scale_nm": meta["scale_nm"] if meta else "",
                    "dark_threshold": round(float(meta["threshold"]), 2) if meta else "",
                    "note": note,
                }
            )
            print(
                f"[{group_dir.name} {i}/{len(image_paths)}] "
                f"{image_path.name}: objects={summary_rows[-1]['measured_objects']} values={len(values_nm)}"
            )

        with open(summary_csv, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(summary_rows)

        if group_density_values:
            write_density_outputs(group_density_values, str(density_png), str(density_csv), "nm")

        processed_rows.append(
            {
                "group": group_dir.name,
                "images_processed": len(image_paths),
                "density_values_count": len(group_density_values),
                "result_images": str(result_image_dir),
                "density_plot": str(density_png) if group_density_values else "",
                "density_csv": str(density_csv) if group_density_values else "",
            }
        )
        total_images += len(image_paths)
        total_values += len(group_density_values)

    with open(OUTPUT_DIR / "processed_groups_summary.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["group", "images_processed", "density_values_count", "result_images", "density_plot", "density_csv"],
        )
        writer.writeheader()
        writer.writerows(processed_rows)

    with open(OUTPUT_DIR / "skipped_groups.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["group", "reason"])
        writer.writeheader()
        writer.writerows(skipped_rows)

    print(f"groups_processed={len(processed_rows)}")
    print(f"images_processed={total_images}")
    print(f"total_density_values={total_values}")
    print(f"batch_results={OUTPUT_DIR}")


if __name__ == "__main__":
    main()
