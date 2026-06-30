import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


def to_uint8(gray: np.ndarray) -> np.ndarray:
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    if gray.dtype == np.uint8:
        return gray
    gray = gray.astype(np.float32)
    lo, hi = np.percentile(gray, (0.5, 99.5))
    gray = np.clip((gray - lo) * 255.0 / max(hi - lo, 1e-6), 0, 255)
    return gray.astype(np.uint8)


def unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-6:
        return np.array([1.0, 0.0], dtype=np.float32)
    return (v / n).astype(np.float32)


def ellipse_axes(ellipse):
    (cx, cy), (axis_a, axis_b), angle = ellipse
    theta = np.deg2rad(angle)
    axis_for_a = unit(np.array([np.cos(theta), np.sin(theta)], dtype=np.float32))
    axis_for_b = unit(np.array([-np.sin(theta), np.cos(theta)], dtype=np.float32))
    if axis_a >= axis_b:
        long_axis, short_axis = axis_for_a, axis_for_b
    else:
        long_axis, short_axis = axis_for_b, axis_for_a
    return (
        np.array([cx, cy], dtype=np.float32),
        long_axis,
        short_axis,
        min(float(axis_a), float(axis_b)),
        max(float(axis_a), float(axis_b)),
    )


def detect_scale_nm_per_pixel(gray, scale_nm):
    h, w = gray.shape
    crop_y0 = int(h * 0.70)
    crop_x0 = int(w * 0.45)
    crop = gray[crop_y0:h, crop_x0:w]
    mask = crop < 60
    mask = cv2.morphologyEx(mask.astype(np.uint8) * 255, cv2.MORPH_CLOSE, np.ones((3, 15), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best_width = None
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw < w * 0.10 or bh == 0:
            continue
        aspect = bw / max(bh, 1)
        if aspect < 5:
            continue
        if best_width is None or bw > best_width:
            best_width = bw

    if not best_width:
        return None, None
    return scale_nm / best_width, best_width


def detect_black_objects(
    gray,
    dark_threshold=None,
    dark_percentile=2.5,
    min_area=500,
    min_width=18,
    max_aspect=4.0,
    size_tolerance=0.45,
    border_margin=12,
    max_area_ratio=0.02,
):
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    if dark_threshold is None:
        dark_threshold = min(80, float(np.percentile(blur, dark_percentile)))

    mask = (blur <= dark_threshold).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    h, w = gray.shape
    max_area = int(h * w * max_area_ratio)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidates = []
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < min_area or area > max_area:
            continue
        if len(cnt) < 5:
            continue

        ellipse = cv2.fitEllipse(cnt)
        center, long_axis, short_axis, width_px, length_px = ellipse_axes(ellipse)
        if width_px < min_width:
            continue

        aspect = length_px / max(width_px, 1e-6)
        if aspect > max_aspect:
            continue

        x, y, bw, bh = cv2.boundingRect(cnt)
        if x <= border_margin or y <= border_margin or x + bw >= w - border_margin or y + bh >= h - border_margin:
            continue

        ellipse_area = np.pi * width_px * length_px / 4.0
        fill_ratio = area / max(ellipse_area, 1e-6)
        if not 0.45 <= fill_ratio <= 1.25:
            continue

        candidates.append(
            {
                "contour": cnt,
                "ellipse": ellipse,
                "center": center,
                "long_axis": long_axis,
                "short_axis": short_axis,
                "black_width_px": width_px,
                "black_length_px": length_px,
                "area_px2": area,
                "ellipse_fill_ratio": fill_ratio,
                "bbox": (x, y, bw, bh),
            }
        )

    if not candidates:
        return [], mask, dark_threshold

    median_width = float(np.median([o["black_width_px"] for o in candidates]))
    median_area = float(np.median([o["area_px2"] for o in candidates]))
    objects = []
    for obj in candidates:
        width_delta = abs(obj["black_width_px"] - median_width) / max(median_width, 1e-6)
        area_delta = abs(obj["area_px2"] - median_area) / max(median_area, 1e-6)
        if width_delta > size_tolerance or area_delta > size_tolerance * 1.6:
            continue
        objects.append(obj)

    objects.sort(key=lambda o: (o["center"][1], o["center"][0]))
    return objects, mask, dark_threshold


def sample_profile(gray, center, direction, half_len):
    ts = np.arange(-int(half_len), int(half_len) + 1, dtype=np.float32)
    pts = center[None, :] + ts[:, None] * direction[None, :]
    xs = np.clip(np.rint(pts[:, 0]).astype(np.int32), 0, gray.shape[1] - 1)
    ys = np.clip(np.rint(pts[:, 1]).astype(np.int32), 0, gray.shape[0] - 1)
    values = gray[ys, xs].astype(np.float32)
    return ts, pts, values


def find_outer_width(gray, obj, max_expand_ratio=0.95):
    width = obj["black_width_px"]
    length = obj["black_length_px"]
    center = obj["center"]
    short = obj["short_axis"]
    long = obj["long_axis"]
    core_half = width / 2.0

    h, w = gray.shape
    pad = int(max(70, length * 0.85, width * 2.2))
    x0 = max(0, int(center[0] - pad))
    y0 = max(0, int(center[1] - pad))
    x1 = min(w, int(center[0] + pad + 1))
    y1 = min(h, int(center[1] + pad + 1))
    if x1 <= x0 or y1 <= y0:
        return None

    roi = gray[y0:y1, x0:x1]
    shifted_contour = obj["contour"].copy()
    shifted_contour[:, 0, 0] -= x0
    shifted_contour[:, 0, 1] -= y0

    black_mask = np.zeros(roi.shape, np.uint8)
    cv2.drawContours(black_mask, [shifted_contour], 0, 255, -1)

    outer_radius = int(max(width * max_expand_ratio, 30))
    inner_radius = int(max(width * 0.12, 5))
    outer_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (outer_radius * 2 + 1, outer_radius * 2 + 1))
    inner_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (inner_radius * 2 + 1, inner_radius * 2 + 1))
    search_mask = cv2.dilate(black_mask, outer_kernel)
    inner_mask = cv2.dilate(black_mask, inner_kernel)
    annulus = cv2.subtract(search_mask, inner_mask)

    blur = cv2.GaussianBlur(roi, (5, 5), 0)
    annulus_values = blur[annulus > 0]
    if len(annulus_values) < 20:
        return None

    # The outer membrane is a bright local ring around the black ellipse.
    bright_threshold = max(float(np.percentile(annulus_values, 72)), float(np.median(annulus_values) + 0.35 * np.std(annulus_values)))
    membrane_mask = ((blur >= bright_threshold) & (annulus > 0)).astype(np.uint8) * 255
    membrane_mask = cv2.morphologyEx(membrane_mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    membrane_mask = cv2.morphologyEx(membrane_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    ys, xs = np.where(membrane_mask > 0)
    if len(xs) < 20:
        return None

    global_xy = np.column_stack((xs + x0, ys + y0)).astype(np.float32)
    rel = global_xy - center[None, :]
    along_short = rel @ short
    along_long = rel @ long

    band = np.abs(along_long) <= max(length * 0.28, 14)
    max_dist = core_half + max(width * max_expand_ratio, 30)
    endpoints = []
    edge_thicknesses = []
    for sign in (-1, 1):
        side = band & ((along_short * sign) > core_half) & ((along_short * sign) <= max_dist)
        if not np.any(side):
            return None
        dist = float(np.percentile(along_short[side] * sign, 88))
        endpoints.append(center + short * sign * dist)
        edge_thicknesses.append(dist - core_half)

    ellipse = None
    points = global_xy.reshape(-1, 1, 2)
    if len(points) >= 5:
        fitted = cv2.fitEllipse(points)
        fit_center, _, _, fit_width, fit_length = ellipse_axes(fitted)
        center_delta = float(np.linalg.norm(fit_center - center))
        if (
            center_delta <= max(width * 0.8, 30)
            and width * 1.10 <= fit_width <= width * (1.0 + 2 * max_expand_ratio)
            and fit_length <= length * 2.2
        ):
            ellipse = fitted

    p0, p1 = endpoints
    return float(np.linalg.norm(p1 - p0)), p0, p1, edge_thicknesses[0], edge_thicknesses[1], ellipse


def draw_line(img, p0, p1, color, thickness=3):
    p0 = tuple(np.rint(p0).astype(int))
    p1 = tuple(np.rint(p1).astype(int))
    cv2.line(img, p0, p1, color, thickness, cv2.LINE_AA)


def draw_text_box(img, lines, origin, font_scale=0.42, text_color=(255, 255, 255), bg_color=(20, 20, 20)):
    x, y = map(int, np.rint(origin))
    line_height = int(18 * font_scale / 0.42)
    sizes = [cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)[0] for line in lines]
    box_w = max(size[0] for size in sizes) + 8
    box_h = line_height * len(lines) + 8
    x = max(0, min(x, img.shape[1] - box_w - 1))
    y = max(box_h + 1, min(y, img.shape[0] - 2))

    overlay = img.copy()
    cv2.rectangle(overlay, (x, y - box_h), (x + box_w, y), bg_color, -1)
    cv2.addWeighted(overlay, 0.65, img, 0.35, 0, img)
    for i, line in enumerate(lines):
        text_y = y - box_h + 16 + i * line_height
        cv2.putText(img, line, (x + 4, text_y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_color, 1, cv2.LINE_AA)


def gaussian_kde_1d(values, points=200):
    values = np.asarray(values, dtype=np.float64)
    if len(values) == 0:
        return np.array([]), np.array([])
    if len(values) == 1 or np.std(values) < 1e-9:
        center = float(values[0])
        xs = np.linspace(max(0.0, center - 1.0), center + 1.0, points)
        sigma = 0.25
    else:
        std = float(np.std(values, ddof=1))
        bandwidth = 1.06 * std * (len(values) ** (-1 / 5))
        sigma = max(bandwidth, std * 0.15, 1e-6)
        pad = sigma * 3
        xs = np.linspace(max(0.0, float(values.min()) - pad), float(values.max()) + pad, points)

    diffs = (xs[:, None] - values[None, :]) / sigma
    density = np.exp(-0.5 * diffs * diffs).sum(axis=1) / (len(values) * sigma * np.sqrt(2 * np.pi))
    return xs, density


def write_density_outputs(values, out_image, out_csv, unit_label):
    xs, density = gaussian_kde_1d(values)
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=[f"outer_minus_inner_width_{unit_label}", "density"])
        writer.writeheader()
        for x, y in zip(xs, density):
            writer.writerow({f"outer_minus_inner_width_{unit_label}": round(float(x), 6), "density": round(float(y), 10)})

    canvas_w, canvas_h = 1000, 650
    left, right, top, bottom = 95, 45, 70, 95
    plot_w = canvas_w - left - right
    plot_h = canvas_h - top - bottom
    canvas = np.full((canvas_h, canvas_w, 3), 255, dtype=np.uint8)

    values = np.asarray(values, dtype=np.float64)
    if len(values) == 0 or len(xs) == 0:
        cv2.imwrite(out_image, canvas)
        return

    x_min, x_max = float(xs.min()), float(xs.max())
    y_max = max(float(density.max()), 1e-9)

    def map_point(x, y):
        px = int(left + (float(x) - x_min) / max(x_max - x_min, 1e-9) * plot_w)
        py = int(top + plot_h - float(y) / y_max * plot_h)
        return px, py

    for frac in np.linspace(0, 1, 6):
        y = top + int(plot_h * frac)
        cv2.line(canvas, (left, y), (left + plot_w, y), (230, 230, 230), 1)
    for frac in np.linspace(0, 1, 6):
        x = left + int(plot_w * frac)
        cv2.line(canvas, (x, top), (x, top + plot_h), (240, 240, 240), 1)

    if len(values) > 1:
        bins = min(max(int(np.sqrt(len(values))) + 2, 5), 12)
        hist, edges = np.histogram(values, bins=bins, range=(x_min, x_max), density=True)
        for count, a, b in zip(hist, edges[:-1], edges[1:]):
            x_a, y_a = map_point(a, count)
            x_b, y_0 = map_point(b, 0)
            cv2.rectangle(canvas, (x_a, y_a), (x_b, y_0), (168, 120, 76), -1)
            cv2.rectangle(canvas, (x_a, y_a), (x_b, y_0), (255, 255, 255), 1)

    points = np.array([map_point(x, y) for x, y in zip(xs, density)], dtype=np.int32)
    if len(points) >= 2:
        cv2.polylines(canvas, [points], False, (24, 133, 245), 3, cv2.LINE_AA)

    cv2.rectangle(canvas, (left, top), (left + plot_w, top + plot_h), (40, 40, 40), 2)
    cv2.putText(canvas, "Density of membrane thickness: (outer width - inner width) / 2", (left, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (30, 30, 30), 2, cv2.LINE_AA)
    cv2.putText(canvas, f"Membrane thickness ({unit_label})", (left + 250, canvas_h - 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (30, 30, 30), 2, cv2.LINE_AA)

    for frac in np.linspace(0, 1, 6):
        x_val = x_min + frac * (x_max - x_min)
        px, py = map_point(x_val, 0)
        cv2.line(canvas, (px, py), (px, py + 8), (40, 40, 40), 1)
        cv2.putText(canvas, f"{x_val:.1f}", (px - 25, py + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 40, 40), 1, cv2.LINE_AA)

    for frac in np.linspace(0, 1, 5):
        y_val = frac * y_max
        px, py = map_point(x_min, y_val)
        cv2.line(canvas, (px - 8, py), (px, py), (40, 40, 40), 1)
        cv2.putText(canvas, f"{y_val:.3f}", (10, py + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (40, 40, 40), 1, cv2.LINE_AA)

    mean_val = float(values.mean())
    median_val = float(np.median(values))
    cv2.putText(canvas, f"n={len(values)}  mean={mean_val:.2f} {unit_label}  median={median_val:.2f} {unit_label}", (left, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (60, 60, 60), 1, cv2.LINE_AA)
    cv2.imwrite(out_image, canvas)


def main():
    parser = argparse.ArgumentParser(description="Measure black object width and matching outer membrane width.")
    parser.add_argument("image", nargs="?", default="LAK.C.014_S3_PF_18.tif", help="input TIFF/image path")
    parser.add_argument("--out-csv", default="LAK.C.014_S3_PF_18_measurements.csv")
    parser.add_argument("--out-image", default="LAK.C.014_S3_PF_18_measurements.png")
    parser.add_argument("--out-density-image", default="LAK.C.014_S3_PF_18_density.png")
    parser.add_argument("--out-density-csv", default="LAK.C.014_S3_PF_18_density.csv")
    parser.add_argument("--dark-threshold", type=float, default=None, help="manual black-object threshold, 0-255")
    parser.add_argument("--dark-percentile", type=float, default=2.5, help="auto threshold percentile")
    parser.add_argument("--min-area", type=float, default=500, help="minimum black object area in pixels")
    parser.add_argument("--min-width", type=float, default=18, help="minimum black object width in pixels")
    parser.add_argument("--max-aspect", type=float, default=4.0, help="maximum length/width ratio for black objects")
    parser.add_argument("--size-tolerance", type=float, default=0.45, help="allowed relative size difference from median")
    parser.add_argument("--border-margin", type=int, default=12, help="ignore incomplete black objects touching image border")
    parser.add_argument("--scale-nm", type=float, default=500.0, help="scale bar label in nm")
    parser.add_argument("--nm-per-pixel", type=float, default=None, help="manual calibration; overrides scale-bar detection")
    parser.add_argument("--no-auto-scale", action="store_true", help="do not detect the scale bar automatically")
    args = parser.parse_args()

    image_path = Path(args.image)
    gray_raw = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if gray_raw is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    gray = to_uint8(gray_raw)
    objects, black_mask, threshold = detect_black_objects(
        gray,
        dark_threshold=args.dark_threshold,
        dark_percentile=args.dark_percentile,
        min_area=args.min_area,
        min_width=args.min_width,
        max_aspect=args.max_aspect,
        size_tolerance=args.size_tolerance,
        border_margin=args.border_margin,
    )

    nm_per_pixel = args.nm_per_pixel
    scale_bar_px = None
    if nm_per_pixel is None and not args.no_auto_scale:
        nm_per_pixel, scale_bar_px = detect_scale_nm_per_pixel(gray, args.scale_nm)

    overlay = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    rows = []
    density_values_nm = []
    density_values_px = []
    for idx, obj in enumerate(objects, start=1):
        outer = find_outer_width(gray, obj)
        if outer is None:
            membrane_width_px, outer_p0, outer_p1 = None, None, None
            edge_left_px, edge_right_px = None, None
            outer_ellipse = None
        else:
            membrane_width_px, outer_p0, outer_p1, edge_left_px, edge_right_px, outer_ellipse = outer

        c = obj["center"]
        short = obj["short_axis"]
        black_p0 = c - short * obj["black_width_px"] / 2.0
        black_p1 = c + short * obj["black_width_px"] / 2.0

        cv2.drawContours(overlay, [obj["contour"]], 0, (0, 180, 255), 2)
        cv2.ellipse(overlay, obj["ellipse"], (0, 220, 255), 1, cv2.LINE_AA)
        draw_line(overlay, black_p0, black_p1, (0, 0, 255), 3)
        if outer_p0 is not None:
            if outer_ellipse is not None:
                cv2.ellipse(overlay, outer_ellipse, (255, 255, 0), 1, cv2.LINE_AA)
            draw_line(overlay, outer_p0, outer_p1, (255, 255, 0), 2)
            draw_line(overlay, outer_p0, black_p0, (0, 255, 0), 2)
            draw_line(overlay, black_p1, outer_p1, (0, 255, 0), 2)
        cv2.putText(
            overlay,
            str(idx),
            tuple(np.rint(c + np.array([8, -8])).astype(int)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )

        black_nm = obj["black_width_px"] * nm_per_pixel if nm_per_pixel else None
        membrane_nm = membrane_width_px * nm_per_pixel if (nm_per_pixel and membrane_width_px) else None
        outer_minus_inner_px = None
        if membrane_width_px is not None:
            outer_minus_inner_px = membrane_width_px - obj["black_width_px"]
        outer_minus_inner_each_side_px = outer_minus_inner_px / 2.0 if outer_minus_inner_px is not None else None
        outer_minus_inner_nm = outer_minus_inner_px * nm_per_pixel if (nm_per_pixel and outer_minus_inner_px is not None) else None
        outer_minus_inner_each_side_nm = (
            outer_minus_inner_each_side_px * nm_per_pixel
            if (nm_per_pixel and outer_minus_inner_each_side_px is not None)
            else None
        )
        if outer_minus_inner_px is not None:
            density_values_px.append(float(outer_minus_inner_px))
        if outer_minus_inner_nm is not None:
            density_values_nm.append(float(outer_minus_inner_nm))
        edge_left_nm = edge_left_px * nm_per_pixel if (nm_per_pixel and edge_left_px is not None) else None
        edge_right_nm = edge_right_px * nm_per_pixel if (nm_per_pixel and edge_right_px is not None) else None
        edge_mean_px = None
        if edge_left_px is not None and edge_right_px is not None:
            edge_mean_px = (edge_left_px + edge_right_px) / 2.0
        edge_mean_nm = edge_mean_px * nm_per_pixel if (nm_per_pixel and edge_mean_px is not None) else None

        if black_nm is not None and membrane_nm is not None and outer_minus_inner_nm is not None:
            draw_text_box(
                overlay,
                [
                    f"#{idx} in {black_nm:.1f} nm",
                    f"out {membrane_nm:.1f} nm",
                    f"diff {outer_minus_inner_nm:.1f} nm",
                ],
                c + np.array([14, 58], dtype=np.float32),
            )
        elif membrane_width_px is not None:
            draw_text_box(
                overlay,
                [
                    f"#{idx} in {obj['black_width_px']:.1f}px",
                    f"out {membrane_width_px:.1f}px",
                    f"diff {outer_minus_inner_px:.1f}px",
                ],
                c + np.array([14, 58], dtype=np.float32),
            )
        rows.append(
            {
                "id": idx,
                "center_x_px": round(float(c[0]), 2),
                "center_y_px": round(float(c[1]), 2),
                "black_width_px": round(obj["black_width_px"], 2),
                "outer_membrane_width_px": round(membrane_width_px, 2) if membrane_width_px else "",
                "outer_minus_inner_width_px": round(outer_minus_inner_px, 2) if outer_minus_inner_px is not None else "",
                "outer_minus_inner_each_side_px": (
                    round(outer_minus_inner_each_side_px, 2) if outer_minus_inner_each_side_px is not None else ""
                ),
                "outer_edge_left_px": round(edge_left_px, 2) if edge_left_px is not None else "",
                "outer_edge_right_px": round(edge_right_px, 2) if edge_right_px is not None else "",
                "outer_edge_mean_px": round(edge_mean_px, 2) if edge_mean_px is not None else "",
                "black_width_nm": round(black_nm, 2) if black_nm else "",
                "outer_membrane_width_nm": round(membrane_nm, 2) if membrane_nm else "",
                "outer_minus_inner_width_nm": round(outer_minus_inner_nm, 2) if outer_minus_inner_nm is not None else "",
                "outer_minus_inner_each_side_nm": (
                    round(outer_minus_inner_each_side_nm, 2) if outer_minus_inner_each_side_nm is not None else ""
                ),
                "outer_edge_left_nm": round(edge_left_nm, 2) if edge_left_nm is not None else "",
                "outer_edge_right_nm": round(edge_right_nm, 2) if edge_right_nm is not None else "",
                "outer_edge_mean_nm": round(edge_mean_nm, 2) if edge_mean_nm is not None else "",
                "black_length_px": round(obj["black_length_px"], 2),
                "black_area_px2": round(obj["area_px2"], 2),
                "ellipse_fill_ratio": round(obj["ellipse_fill_ratio"], 3),
            }
        )

    with open(args.out_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["id"])
        writer.writeheader()
        writer.writerows(rows)

    cv2.imwrite(args.out_image, overlay)
    if density_values_nm:
        write_density_outputs(density_values_nm, args.out_density_image, args.out_density_csv, "nm")
    elif density_values_px:
        write_density_outputs(density_values_px, args.out_density_image, args.out_density_csv, "px")

    print(f"image: {image_path}")
    print(f"dark threshold: {threshold:.2f}")
    if nm_per_pixel:
        print(f"calibration: {nm_per_pixel:.6f} nm/pixel" + (f" (scale bar {scale_bar_px}px)" if scale_bar_px else ""))
    else:
        print("calibration: not available, output is in pixels only")
    print(f"objects measured: {len(rows)}")
    print(f"csv: {args.out_csv}")
    print(f"overlay: {args.out_image}")
    if density_values_nm or density_values_px:
        print(f"density plot: {args.out_density_image}")
        print(f"density csv: {args.out_density_csv}")


if __name__ == "__main__":
    main()
