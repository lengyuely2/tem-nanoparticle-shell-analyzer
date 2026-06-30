import csv
import shutil
import sys
import types
from pathlib import Path

import cv2
import numpy as np

import batch_measure_extracted_tifs as base
from measure_black_object_membrane import draw_line, draw_text_box, write_density_outputs


PACKAGE_DIR = Path(__file__).resolve().parents[1]
INPUT_DIR = PACKAGE_DIR / "extracted_tif"
OUTPUT_DIR = PACKAGE_DIR / "batch_results_bpartis_hybrid"
IDE_ROOT = PACKAGE_DIR / "external_tools" / "imagedataextractor" / "imagedataextractor"
HARD_MIN_BLACK_WIDTH_NM = 16.0
PREFERRED_MIN_BLACK_WIDTH_NM = 19.0
RELAXED_MIN_LENGTH_NM = 42.0
RELAXED_MIN_AREA_NM2 = 300.0
RELAXED_MIN_ASPECT = 1.75
MIN_ROD_LENGTH_NM = 34.0
MIN_ROD_ASPECT = 1.45


def black_core_size_is_acceptable(obj, black_nm, nm_per_pixel):
    length_nm = obj["black_length_px"] * nm_per_pixel
    aspect = obj["black_length_px"] / max(obj["black_width_px"], 1e-6)
    if length_nm < MIN_ROD_LENGTH_NM or aspect < MIN_ROD_ASPECT:
        return False

    if black_nm >= PREFERRED_MIN_BLACK_WIDTH_NM:
        return True
    if black_nm < HARD_MIN_BLACK_WIDTH_NM:
        return False

    area_nm2 = obj["area_px2"] * nm_per_pixel * nm_per_pixel
    return (
        length_nm >= RELAXED_MIN_LENGTH_NM
        and area_nm2 >= RELAXED_MIN_AREA_NM2
        and aspect >= RELAXED_MIN_ASPECT
    )


def load_particle_segmenter():
    # Avoid imagedataextractor.__init__, which imports document/OCR dependencies.
    pkg = types.ModuleType("imagedataextractor")
    pkg.__path__ = [str(IDE_ROOT)]
    sys.modules["imagedataextractor"] = pkg
    from imagedataextractor.segment.model import ParticleSegmenter

    return ParticleSegmenter(bayesian=False, device="cpu")


def bpartis_segmentation(gray, segmenter):
    image = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    segmentation, _, _ = segmenter.segment(image)
    return segmentation


def dark_core_candidates_from_mask(gray, instance_mask, nm_per_pixel, scale_nm):
    h, w = gray.shape
    if cv2.countNonZero(instance_mask) < 40:
        return []

    x, y, bw, bh = cv2.boundingRect(instance_mask)
    if y > h * 0.86 and x > w * 0.45:
        return []

    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    pixels = blur[instance_mask > 0]
    if len(pixels) < 20:
        return []

    thresholds = {
        float(np.percentile(pixels, 20)),
        float(np.percentile(pixels, 30)),
        float(np.percentile(pixels, 40)),
        80.0,
        95.0,
        110.0,
        125.0,
    }

    candidates = []
    for threshold in sorted(thresholds):
        threshold = min(135.0, max(45.0, threshold))
        dark = ((blur <= threshold) & (instance_mask > 0)).astype(np.uint8) * 255
        dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            if cv2.contourArea(contour) < 35 or len(contour) < 5:
                continue
            obj = base.candidate_from_contour(contour, gray)
            if obj is None:
                continue
            if base.object_is_plausible(obj, gray, nm_per_pixel, scale_nm):
                candidates.append(obj)

    return candidates


def detect_bpartis_black_objects(gray, nm_per_pixel, scale_nm, segmenter):
    segmentation = bpartis_segmentation(gray, segmenter)
    candidates = []
    for label in np.unique(segmentation):
        if label == 0:
            continue
        instance_mask = (segmentation == label).astype(np.uint8) * 255
        candidates.extend(dark_core_candidates_from_mask(gray, instance_mask, nm_per_pixel, scale_nm))
    return base.merge_candidates(candidates), segmentation


def annotate_image(image_path: Path, out_image: Path, segmenter, max_objects: int):
    gray_raw = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if gray_raw is None:
        return [], "cannot read image", None

    gray = base.to_uint8(gray_raw)
    nm_per_pixel, scale_bar_px, scale_nm = base.detect_scale(gray, image_path)
    objects, _ = detect_bpartis_black_objects(gray, nm_per_pixel, scale_nm, segmenter)

    overlay = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    values_nm = []
    measurements = []
    measurement_rows = []

    for obj in objects:
        if not nm_per_pixel:
            continue
        center = obj["center"]
        short = obj["short_axis"]
        black_width_px = obj["black_width_px"]
        black_p0 = center - short * black_width_px / 2.0
        black_p1 = center + short * black_width_px / 2.0

        black_nm = black_width_px * nm_per_pixel

        if not black_core_size_is_acceptable(obj, black_nm, nm_per_pixel):
            continue

        outer = base.find_outer_width_profile(gray, obj, nm_per_pixel, scale_nm)
        category = "no_shell"
        outer_nm = black_nm
        thickness_nm = 0.0
        score = 1000.0 - obj["area_px2"]
        outer_p0 = black_p0
        outer_p1 = black_p1

        if outer is not None:
            membrane_width_px, outer_p0_candidate, outer_p1_candidate, edge_left_px, edge_right_px, outer_ellipse = outer
            diff_px = membrane_width_px - black_width_px
            candidate_outer_nm = membrane_width_px * nm_per_pixel
            candidate_diff_nm = diff_px * nm_per_pixel
            candidate_thickness_nm = candidate_diff_nm / 2.0
            edge_left_nm = edge_left_px * nm_per_pixel if edge_left_px is not None else None
            edge_right_nm = edge_right_px * nm_per_pixel if edge_right_px is not None else None

            if base.measurement_is_plausible(
                black_nm,
                candidate_outer_nm,
                candidate_diff_nm,
                edge_left_nm=edge_left_nm,
                edge_right_nm=edge_right_nm,
                outer_ellipse=outer_ellipse,
                scale_nm=scale_nm,
            ):
                category = "with_shell"
                outer_nm = candidate_outer_nm
                thickness_nm = candidate_thickness_nm
                outer_p0 = outer_p0_candidate
                outer_p1 = outer_p1_candidate
                score = base.measurement_quality_score(
                    black_nm,
                    outer_nm,
                    candidate_diff_nm,
                    edge_left_nm=edge_left_nm,
                    edge_right_nm=edge_right_nm,
                    scale_nm=scale_nm,
                )

        measurements.append(
            {
                "score": score,
                "obj": obj,
                "category": category,
                "outer_p0": outer_p0,
                "outer_p1": outer_p1,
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
        outer_p0 = item["outer_p0"]
        outer_p1 = item["outer_p1"]
        cv2.drawContours(overlay, [obj["contour"]], 0, (0, 180, 255), 2)
        cv2.ellipse(overlay, obj["ellipse"], (0, 220, 255), 1, cv2.LINE_AA)
        draw_line(overlay, item["black_p0"], item["black_p1"], (0, 0, 255), 3)
        if item["category"] != "no_shell":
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
        if item["category"] != "no_shell":
            values_nm.append(float(item["thickness_nm"]))
        measurement_rows.append(
            {
                "label_id": label_id,
                "black_width_nm": round(float(item["black_nm"]), 4),
                "outer_width_nm": round(float(item["outer_nm"]), 4),
                "membrane_thickness_nm": round(float(item["thickness_nm"]), 4),
                "category": item["category"],
                "object_shape": "ellipse",
                "center_x_px": round(float(item["center"][0]), 2),
                "center_y_px": round(float(item["center"][1]), 2),
            }
        )
        draw_text_box(
            overlay,
            [
                f"#{label_id} in {item['black_nm']:.1f} nm",
                "no shell" if item["category"] == "no_shell" else f"out {item['outer_nm']:.1f} nm",
                "thick 0.0 nm" if item["category"] == "no_shell" else f"thick {item['thickness_nm']:.1f} nm",
            ],
            item["center"] + np.array([14, 58], dtype=np.float32),
        )

    cv2.imwrite(str(out_image), overlay)
    note = "" if nm_per_pixel else "scale bar not detected; excluded from density"
    return values_nm, measurement_rows, note, {"scale_bar_px": scale_bar_px, "scale_nm": scale_nm, "objects": len(selected), "threshold": 0.0}


def main():
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    segmenter = load_particle_segmenter()

    processed_rows = []
    skipped_rows = []
    fieldnames = ["group", "image", "result_image", "measured_objects", "density_values_count", "scale_bar_px", "scale_nm", "dark_threshold", "note"]

    for group_dir in [path for path in sorted(INPUT_DIR.iterdir()) if path.is_dir()]:
        number = base.group_number(group_dir)
        if number in base.SKIP_GROUP_NUMBERS:
            skipped_rows.append({"group": group_dir.name, "reason": "skipped group 1/2"})
            print(f"[skip] {group_dir.name}")
            continue

        image_paths = sorted(group_dir.glob("*.tif")) + sorted(group_dir.glob("*.tiff"))
        group_output_dir = OUTPUT_DIR / base.safe_stem(group_dir)
        result_image_dir = group_output_dir / "result_images"
        result_image_dir.mkdir(parents=True, exist_ok=True)
        summary_csv = group_output_dir / "batch_run_summary.csv"
        measurements_csv = group_output_dir / "measurements.csv"
        density_png = group_output_dir / "density.png"
        density_csv = group_output_dir / "density.csv"

        group_density_values = []
        group_measurement_rows = []
        summary_rows = []
        max_objects = base.GROUP_OBJECT_CAPS.get(number, base.MAX_OBJECTS_PER_IMAGE)
        for i, image_path in enumerate(image_paths, start=1):
            out_image = result_image_dir / f"{i:03d}_{base.safe_stem(image_path)}_result.png"
            values_nm, measurement_rows, note, meta = annotate_image(image_path, out_image, segmenter, max_objects=max_objects)
            group_density_values.extend(values_nm)
            for row in measurement_rows:
                row.update(
                    {
                        "image_name": image_path.name,
                    }
                )
                group_measurement_rows.append(row)
            summary_rows.append(
                {
                    "group": group_dir.name,
                    "image": str(image_path),
                    "result_image": str(out_image),
                    "measured_objects": meta["objects"] if meta else 0,
                    "density_values_count": len(values_nm),
                    "scale_bar_px": meta["scale_bar_px"] if meta else "",
                    "scale_nm": meta["scale_nm"] if meta else "",
                    "dark_threshold": "",
                    "note": note,
                }
            )
            print(f"[{group_dir.name} {i}/{len(image_paths)}] {image_path.name}: objects={summary_rows[-1]['measured_objects']} values={len(values_nm)}")

        with open(summary_csv, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(summary_rows)

        measurement_fieldnames = [
            "image_name",
            "label_id",
            "black_width_nm",
            "outer_width_nm",
            "membrane_thickness_nm",
            "category",
            "object_shape",
            "center_x_px",
            "center_y_px",
        ]
        with open(measurements_csv, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=measurement_fieldnames)
            writer.writeheader()
            writer.writerows(group_measurement_rows)

        if group_density_values:
            write_density_outputs(group_density_values, str(density_png), str(density_csv), "nm")

        processed_rows.append(
            {
                "group": group_dir.name,
                "images_processed": len(image_paths),
                "density_values_count": len(group_density_values),
                "result_images": str(result_image_dir),
                "measurements_csv": str(measurements_csv),
                "density_plot": str(density_png) if group_density_values else "",
                "density_csv": str(density_csv) if group_density_values else "",
            }
        )

    with open(OUTPUT_DIR / "processed_groups_summary.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["group", "images_processed", "density_values_count", "result_images", "measurements_csv", "density_plot", "density_csv"])
        writer.writeheader()
        writer.writerows(processed_rows)

    with open(OUTPUT_DIR / "skipped_groups.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["group", "reason"])
        writer.writeheader()
        writer.writerows(skipped_rows)

    print(f"groups_processed={len(processed_rows)}")
    print(f"total_density_values={sum(row['density_values_count'] for row in processed_rows)}")
    print(f"batch_results={OUTPUT_DIR}")


if __name__ == "__main__":
    main()
