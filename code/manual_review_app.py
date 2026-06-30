import csv
import cgi
import io
import json
import mimetypes
import shutil
import sys
import threading
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlparse

import cv2
import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter

import batch_measure_bpartis_hybrid as hybrid
from measure_black_object_membrane import draw_line, draw_text_box, write_density_outputs


PACKAGE_DIR = Path(__file__).resolve().parents[1]
MANUAL_DIR = PACKAGE_DIR / "manual_review"
INDEX_HTML = MANUAL_DIR / "index.html"
RUNS_DIR = MANUAL_DIR / "runs"
IMAGE_SUFFIXES = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}
HOST = "127.0.0.1"
PORT = 8000

SEGMENTER = None
SEGMENTER_LOCK = threading.Lock()
ACTIVE_RUN = None
STATE_LOCK = threading.Lock()


def json_response(handler, payload, status=200):
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(data)))
    handler.end_headers()
    handler.wfile.write(data)


def error_response(handler, message, status=400):
    json_response(handler, {"ok": False, "error": message}, status=status)


def read_json_body(handler):
    length = int(handler.headers.get("Content-Length", "0"))
    if length <= 0:
        return {}
    return json.loads(handler.rfile.read(length).decode("utf-8"))


def read_upload_request(handler):
    content_type = handler.headers.get("Content-Type", "")
    if "multipart/form-data" not in content_type:
        raise ValueError("expected multipart upload")
    length = int(handler.headers.get("Content-Length", "0"))
    body = handler.rfile.read(length)
    form = cgi.FieldStorage(
        fp=io.BytesIO(body),
        headers=handler.headers,
        environ={
            "REQUEST_METHOD": "POST",
            "CONTENT_TYPE": content_type,
            "CONTENT_LENGTH": str(length),
        },
    )
    fields = form["files"] if "files" in form else []
    if not isinstance(fields, list):
        fields = [fields]
    form_fields = {}
    for key in form.keys():
        if key == "files":
            continue
        item = form[key]
        if isinstance(item, list):
            item = item[0]
        if not getattr(item, "filename", None):
            form_fields[key] = item.value
    uploads = []
    for field in fields:
        if not field.filename:
            continue
        uploads.append((field.filename, field.file.read()))
    return uploads, form_fields


def read_upload_body(handler):
    uploads, _ = read_upload_request(handler)
    return uploads


def sanitize_run_name(name):
    clean = "".join(ch if ch.isalnum() or ch in "._-@ " else "_" for ch in str(name or "")).strip(" ._")
    return clean[:80] if clean else ""


def make_run_dir(run_name=None):
    base = sanitize_run_name(run_name) or datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = RUNS_DIR / base
    if not run_dir.exists():
        run_dir.mkdir(parents=True, exist_ok=False)
        return run_dir
    for index in range(2, 1000):
        candidate = RUNS_DIR / f"{base}_{index}"
        if not candidate.exists():
            candidate.mkdir(parents=True, exist_ok=False)
            return candidate
    raise FileExistsError(f"too many runs named {base}")


def load_run_from_uploaded_folder(upload_items, run_name=None):
    annotation_item = None
    for filename, data in upload_items:
        if Path(filename.replace("\\", "/")).name == "annotations.json":
            annotation_item = (filename, data)
            break
    if annotation_item is None:
        raise ValueError("selected folder does not contain annotations.json")

    uploaded_state = json.loads(annotation_item[1].decode("utf-8-sig"))
    folder_name = Path(annotation_item[0].replace("\\", "/")).parent.name
    run_dir = Path(uploaded_state.get("run_dir", ""))
    if not run_name and run_dir and run_dir.name == folder_name and state_path(run_dir).exists():
        return load_state(run_dir)

    candidate = RUNS_DIR / folder_name
    if not run_name and state_path(candidate).exists():
        return load_state(candidate)

    run_dir = make_run_dir(run_name or folder_name)
    uploaded_state["run_dir"] = str(run_dir)
    for subdir in ["input_images", "display_images", "auto_results", "corrected_result_images"]:
        (run_dir / subdir).mkdir(parents=True, exist_ok=True)

    wanted_names = {image.get("image_name") for image in uploaded_state.get("images", [])}
    wanted_stems = {Path(name).stem for name in wanted_names if name}
    for index, (filename, data) in enumerate(upload_items, start=1):
        rel = Path(filename.replace("\\", "/"))
        name = rel.name
        parent = rel.parent.name
        suffix = rel.suffix.lower()
        if name == "annotations.json":
            continue
        target_subdir = None
        if parent in {"input_images", "display_images", "auto_results", "corrected_result_images"}:
            target_subdir = parent
        elif suffix in IMAGE_SUFFIXES and name in wanted_names:
            target_subdir = "input_images"
        elif suffix in {".png", ".jpg", ".jpeg", ".bmp"} and Path(name).stem.replace("_original", "").replace("_auto", "").replace("_corrected", "") in wanted_stems:
            if "_auto" in Path(name).stem:
                target_subdir = "auto_results"
            elif "_corrected" in Path(name).stem:
                target_subdir = "corrected_result_images"
            else:
                target_subdir = "display_images"
        if not target_subdir:
            continue
        out = unique_child_path(run_dir / target_subdir, name, index)
        out.write_bytes(data)

    state = repair_state_paths(uploaded_state, run_dir)
    save_state(run_dir, state)
    return state


def safe_stem(path):
    return "".join(ch if ch.isalnum() or ch in "._-@" else "_" for ch in path.stem).strip("_")


def image_to_uint8(image):
    return hybrid.base.to_uint8(image)


def get_segmenter():
    global SEGMENTER
    with SEGMENTER_LOCK:
        if SEGMENTER is None:
            SEGMENTER = hybrid.load_particle_segmenter()
        return SEGMENTER


def copy_input_images(input_path, run_dir):
    input_path = Path(input_path)
    if not input_path.exists():
        raise FileNotFoundError(f"input not found: {input_path}")

    input_dir = run_dir / "input_images"
    input_dir.mkdir(parents=True, exist_ok=True)

    if input_path.is_file():
        if input_path.suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError("input file is not a supported image")
        targets = [input_path]
    else:
        targets = sorted(path for path in input_path.rglob("*") if path.suffix.lower() in IMAGE_SUFFIXES)

    copied = []
    for index, source in enumerate(targets, start=1):
        name = source.name
        out = input_dir / name
        if out.exists():
            out = input_dir / f"{index:03d}_{safe_stem(source)}{source.suffix}"
        shutil.copy2(source, out)
        copied.append({"source": source, "copied": out})

    if not copied:
        raise ValueError("no supported images found")
    return copied


def unique_child_path(directory, name, index):
    clean = Path(name.replace("\\", "/")).name
    if not clean:
        clean = f"upload_{index}.tif"
    out = directory / clean
    if out.exists():
        out = directory / f"{index:03d}_{safe_stem(Path(clean))}{Path(clean).suffix}"
    return out


def save_uploaded_images(upload_items, run_dir):
    input_dir = run_dir / "input_images"
    input_dir.mkdir(parents=True, exist_ok=True)
    copied = []
    for index, item in enumerate(upload_items, start=1):
        filename, data = item
        suffix = Path(filename).suffix.lower()
        if suffix not in IMAGE_SUFFIXES:
            continue
        out = unique_child_path(input_dir, filename, index)
        out.write_bytes(data)
        copied.append({"source": out, "copied": out})
    if not copied:
        raise ValueError("no supported images uploaded")
    return copied


def original_png_for_display(image_path, out_dir):
    gray_raw = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if gray_raw is None:
        raise RuntimeError(f"cannot read image: {image_path}")
    gray = image_to_uint8(gray_raw)
    out_path = out_dir / f"{safe_stem(image_path)}_original.png"
    cv2.imwrite(str(out_path), gray)
    return out_path


def draw_annotations(base_image_path, records, out_path):
    gray_raw = cv2.imread(str(base_image_path), cv2.IMREAD_UNCHANGED)
    if gray_raw is None:
        raise RuntimeError(f"cannot read image: {base_image_path}")
    gray = image_to_uint8(gray_raw)
    overlay = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    kept = [record for record in records if record.get("status") != "deleted"]
    for record in kept:
        label = str(record["label_id"])
        black_line = record.get("black_line_px")
        outer_line = record.get("outer_line_px")
        if black_line:
            draw_line(overlay, np.array(black_line[0], dtype=np.float32), np.array(black_line[1], dtype=np.float32), (0, 0, 255), 3)
        if outer_line and record.get("category") != "no_shell":
            outer_p0 = np.array(outer_line[0], dtype=np.float32)
            outer_p1 = np.array(outer_line[1], dtype=np.float32)
            draw_line(overlay, outer_p0, outer_p1, (255, 255, 0), 2)
            if black_line:
                black_p0 = np.array(black_line[0], dtype=np.float32)
                black_p1 = np.array(black_line[1], dtype=np.float32)
                draw_line(overlay, outer_p0, black_p0, (0, 255, 0), 2)
                draw_line(overlay, black_p1, outer_p1, (0, 255, 0), 2)

        center = np.array([record["center_x_px"], record["center_y_px"]], dtype=np.float32)
        cv2.putText(
            overlay,
            label,
            tuple(np.rint(center + np.array([8, -8])).astype(int)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        draw_text_box(
            overlay,
            [
                f"#{label} in {float(record['black_width_nm']):.1f} nm",
                "no shell" if record.get("category") == "no_shell" else f"out {float(record['outer_width_nm']):.1f} nm",
                "thick 0.0 nm" if record.get("category") == "no_shell" else f"thick {float(record['membrane_thickness_nm']):.1f} nm",
            ],
            center + np.array([14, 58], dtype=np.float32),
        )

    cv2.imwrite(str(out_path), overlay)


def auto_measure_image(image_path, run_dir, segmenter, mode="mixed"):
    auto_dir = run_dir / "auto_results"
    display_dir = run_dir / "display_images"
    auto_dir.mkdir(parents=True, exist_ok=True)
    display_dir.mkdir(parents=True, exist_ok=True)

    original_display = original_png_for_display(image_path, display_dir)
    gray_raw = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    gray = image_to_uint8(gray_raw)
    nm_per_pixel, _, _ = hybrid.base.detect_scale(gray, image_path)
    result_image = auto_dir / f"{safe_stem(image_path)}_auto.png"
    values, rows, note, meta = annotate_image_for_review(image_path, result_image, segmenter, max_objects=999, mode=mode)

    records = []
    for row in rows:
        center = np.array([float(row["center_x_px"]), float(row["center_y_px"])], dtype=np.float32)
        records.append(
            {
                "image_name": image_path.name,
                "label_id": str(row["label_id"]),
                "black_width_nm": float(row["black_width_nm"]),
                "outer_width_nm": float(row["outer_width_nm"]),
                "membrane_thickness_nm": float(row["membrane_thickness_nm"]),
                "center_x_px": float(row["center_x_px"]),
                "center_y_px": float(row["center_y_px"]),
                "status": "auto",
                "source": "auto",
                "category": row.get("category", "with_shell"),
                "object_shape": row.get("object_shape", "unknown"),
                "black_line_px": row.get("black_line_px"),
                "outer_line_px": row.get("outer_line_px"),
            }
        )

    return {
        "image_name": image_path.name,
        "image_path": str(image_path),
        "original_display": str(original_display),
        "auto_result_image": str(result_image),
        "nm_per_pixel": float(nm_per_pixel) if nm_per_pixel else None,
        "scale_nm": meta.get("scale_nm") if meta else None,
        "scale_bar_px": meta.get("scale_bar_px") if meta else None,
        "mode": mode,
        "records": records,
        "note": note,
    }


def contour_oriented_axes(obj):
    rect = cv2.minAreaRect(obj["contour"])
    (cx, cy), (w, h), angle = rect
    if w <= 1 or h <= 1:
        center = obj["center"]
        return center, obj["short_axis"], obj["long_axis"], obj["black_width_px"], obj["black_length_px"]

    theta = np.deg2rad(angle)
    axis_w = np.array([np.cos(theta), np.sin(theta)], dtype=np.float32)
    axis_h = np.array([-np.sin(theta), np.cos(theta)], dtype=np.float32)
    center = np.array([float(cx), float(cy)], dtype=np.float32)

    if w <= h:
        short_axis, long_axis = axis_w, axis_h
        width, length = float(w), float(h)
    else:
        short_axis, long_axis = axis_h, axis_w
        width, length = float(h), float(w)
    return center, short_axis, long_axis, width, length


def apply_square_measurement_axes(obj):
    center, short_axis, long_axis, width, length = contour_oriented_axes(obj)
    obj["center"] = center
    obj["short_axis"] = short_axis
    obj["long_axis"] = long_axis
    obj["black_width_px"] = width
    obj["black_length_px"] = length
    obj["axis_aligned_black_line_px"] = [
        center - short_axis * width / 2.0,
        center + short_axis * width / 2.0,
    ]
    obj["object_shape"] = "square"
    return obj


def measurement_is_plausible_for_shape(shape, black_nm, outer_nm, diff_nm, edge_left_nm=None, edge_right_nm=None, scale_nm=None):
    if shape != "square":
        return hybrid.base.measurement_is_plausible(
            black_nm,
            outer_nm,
            diff_nm,
            edge_left_nm=edge_left_nm,
            edge_right_nm=edge_right_nm,
            scale_nm=scale_nm,
        )
    if black_nm is None or outer_nm is None or diff_nm is None:
        return True
    if edge_left_nm is not None and edge_right_nm is not None:
        smaller = max(min(edge_left_nm, edge_right_nm), 1e-6)
        larger = max(edge_left_nm, edge_right_nm)
        if larger / smaller > 3.2:
            return False
    if not 4.0 <= black_nm <= 110.0:
        return False
    if not 14.0 <= diff_nm <= 90.0:
        return False
    if not black_nm < outer_nm <= 190.0:
        return False
    if outer_nm / max(black_nm, 1e-6) > 4.8:
        return False
    return True


def confidence_for_measurement(item):
    shape = item.get("object_shape", "")
    category = item.get("category", "with_shell")
    black = float(item.get("black_nm", 0.0))
    thick = float(item.get("thickness_nm", 0.0))
    obj = item.get("obj", {})
    score = 0.0

    if shape == "square":
        score += max(0.0, 1.0 - abs(black - 48.0) / 38.0)
        if category != "no_shell":
            score += max(0.0, 1.0 - abs(thick - 10.0) / 9.0)
        else:
            score += 0.30
    else:
        score += max(0.0, 1.0 - abs(black - 22.0) / 20.0)
        if category != "no_shell":
            score += max(0.0, 1.0 - abs(thick - 9.0) / 9.0)
        else:
            score += 0.25

    score += min(0.35, max(0.0, obj.get("solidity", 0.0) - 0.70))
    if obj.get("mean_intensity") is not None:
        score += max(0.0, min(0.30, (145.0 - float(obj["mean_intensity"])) / 160.0))
    return score


def filter_measurements_by_confidence(measurements):
    filtered = []
    for item in measurements:
        shape = item.get("object_shape", "")
        black = float(item["black_nm"])
        thick = float(item["thickness_nm"])
        category = item.get("category", "with_shell")

        if shape == "square":
            if black < 18.0 and category != "no_shell":
                continue
            if category != "no_shell" and thick < 7.0:
                continue
        else:
            if black < 8.0:
                continue
            if category != "no_shell" and thick < 4.0:
                continue

        item["confidence"] = confidence_for_measurement(item)
        filtered.append(item)

    kept = []
    for item in sorted(filtered, key=lambda it: (-it["confidence"], it["score"])):
        duplicate = False
        for existing in kept:
            distance = float(np.linalg.norm(item["center"] - existing["center"]))
            radius = max(
                10.0,
                min(
                    float(item.get("obj", {}).get("black_width_px", 0.0)),
                    float(existing.get("obj", {}).get("black_width_px", 0.0)),
                )
                * 0.60,
            )
            if distance <= radius:
                duplicate = True
                break
        if not duplicate:
            kept.append(item)
    return kept


def annotate_image_for_review(image_path, out_image, segmenter, max_objects, mode="mixed"):
    gray_raw = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if gray_raw is None:
        return [], [], "cannot read image", None

    gray = hybrid.base.to_uint8(gray_raw)
    nm_per_pixel, scale_bar_px, scale_nm = hybrid.base.detect_scale(gray, image_path)
    allow_no_shell = mode.endswith("_allow_no_shell")
    base_mode = mode.replace("_allow_no_shell", "").replace("_shell", "")
    if base_mode == "mixed":
        objects, _ = detect_mixed_black_objects(gray, nm_per_pixel, scale_nm, segmenter)
    elif base_mode in {"square", "square_fast"}:
        objects, _ = detect_square_black_objects(gray, nm_per_pixel, scale_nm, segmenter)
    else:
        objects, _ = hybrid.detect_bpartis_black_objects(gray, nm_per_pixel, scale_nm, segmenter)
        for obj in objects:
            obj["object_shape"] = "ellipse"
    overlay = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    measurements = []
    values_nm = []
    rows = []

    for obj in objects:
        if not nm_per_pixel:
            continue
        center = obj["center"]
        short = obj["short_axis"]
        black_width_px = obj["black_width_px"]
        black_nm = black_width_px * nm_per_pixel

        object_shape = obj.get("object_shape", "square" if base_mode in {"square", "square_fast"} else "ellipse")
        if object_shape == "square":
            obj = apply_square_measurement_axes(obj)
            center = obj["center"]
            short = obj["short_axis"]
            black_width_px = obj["black_width_px"]
            black_nm = black_width_px * nm_per_pixel
            black_p0, black_p1 = obj["axis_aligned_black_line_px"]
        else:
            black_p0 = center - short * black_width_px / 2.0
            black_p1 = center + short * black_width_px / 2.0
        if object_shape == "ellipse" and not hybrid.black_core_size_is_acceptable(obj, black_nm, nm_per_pixel):
            continue
        if object_shape == "square" and not square_core_size_is_acceptable(obj, black_nm, nm_per_pixel):
            continue

        outer = hybrid.base.find_outer_width_profile(gray, obj, nm_per_pixel, scale_nm)
        category = "no_shell"
        outer_nm = black_nm
        thickness_nm = 0.0
        outer_p0 = black_p0
        outer_p1 = black_p1
        score = 1000.0 - obj["area_px2"]
        if outer is not None:
            membrane_width_px, outer_p0_candidate, outer_p1_candidate, edge_left_px, edge_right_px, outer_ellipse = outer
            diff_px = membrane_width_px - black_width_px
            candidate_outer_nm = membrane_width_px * nm_per_pixel
            candidate_diff_nm = diff_px * nm_per_pixel
            candidate_thickness_nm = candidate_diff_nm / 2.0
            edge_left_nm = edge_left_px * nm_per_pixel if edge_left_px is not None else None
            edge_right_nm = edge_right_px * nm_per_pixel if edge_right_px is not None else None
            if measurement_is_plausible_for_shape(
                object_shape,
                black_nm,
                candidate_outer_nm,
                candidate_diff_nm,
                edge_left_nm=edge_left_nm,
                edge_right_nm=edge_right_nm,
                scale_nm=scale_nm,
            ):
                category = "with_shell"
                outer_nm = candidate_outer_nm
                thickness_nm = candidate_thickness_nm
                outer_p0 = outer_p0_candidate
                outer_p1 = outer_p1_candidate
                score = hybrid.base.measurement_quality_score(
                    black_nm,
                    outer_nm,
                    candidate_diff_nm,
                    edge_left_nm=edge_left_nm,
                    edge_right_nm=edge_right_nm,
                    scale_nm=scale_nm,
                )
        if category == "no_shell" and not allow_no_shell:
            continue
        measurements.append(
            {
                "score": score,
                "black_nm": black_nm,
                "outer_nm": outer_nm,
                "thickness_nm": thickness_nm,
                "category": category,
                "object_shape": object_shape,
                "center": center,
                "black_p0": black_p0,
                "black_p1": black_p1,
                "outer_p0": outer_p0,
                "outer_p1": outer_p1,
                "obj": obj,
            }
        )

    measurements = filter_measurements_by_confidence(measurements)
    measurements.sort(key=lambda item: (-item.get("confidence", 0.0), item["score"]))
    selected = measurements[:max_objects]
    for label_id, item in enumerate(selected, start=1):
        obj = item["obj"]
        cv2.drawContours(overlay, [obj["contour"]], 0, (0, 180, 255), 2)
        cv2.ellipse(overlay, obj["ellipse"], (0, 220, 255), 1, cv2.LINE_AA)
        draw_line(overlay, item["black_p0"], item["black_p1"], (0, 0, 255), 3)
        if item["category"] != "no_shell":
            draw_line(overlay, item["outer_p0"], item["outer_p1"], (255, 255, 0), 2)
            draw_line(overlay, item["outer_p0"], item["black_p0"], (0, 255, 0), 2)
            draw_line(overlay, item["black_p1"], item["outer_p1"], (0, 255, 0), 2)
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
        draw_text_box(
            overlay,
            [
                f"#{label_id} in {item['black_nm']:.1f} nm",
                "no shell" if item["category"] == "no_shell" else f"out {item['outer_nm']:.1f} nm",
                "thick 0.0 nm" if item["category"] == "no_shell" else f"thick {item['thickness_nm']:.1f} nm",
            ],
            item["center"] + np.array([14, 58], dtype=np.float32),
        )
        if item["category"] != "no_shell":
            values_nm.append(float(item["thickness_nm"]))
        rows.append(
            {
                "label_id": label_id,
                "black_width_nm": round(float(item["black_nm"]), 4),
                "outer_width_nm": round(float(item["outer_nm"]), 4),
                "membrane_thickness_nm": round(float(item["thickness_nm"]), 4),
                "category": item["category"],
                "object_shape": item["object_shape"],
                "center_x_px": round(float(item["center"][0]), 2),
                "center_y_px": round(float(item["center"][1]), 2),
                "confidence": round(float(item.get("confidence", 0.0)), 4),
                "black_line_px": [
                    [round(float(item["black_p0"][0]), 2), round(float(item["black_p0"][1]), 2)],
                    [round(float(item["black_p1"][0]), 2), round(float(item["black_p1"][1]), 2)],
                ],
                "outer_line_px": [
                    [round(float(item["outer_p0"][0]), 2), round(float(item["outer_p0"][1]), 2)],
                    [round(float(item["outer_p1"][0]), 2), round(float(item["outer_p1"][1]), 2)],
                ],
            }
        )

    cv2.imwrite(str(out_image), overlay)
    note = "" if nm_per_pixel else "scale bar not detected; excluded from density"
    return values_nm, rows, note, {"scale_bar_px": scale_bar_px, "scale_nm": scale_nm, "objects": len(selected)}


def tag_objects(objects, object_shape):
    tagged = []
    for obj in objects:
        item = dict(obj)
        item["object_shape"] = object_shape
        tagged.append(item)
    return tagged


def shape_score(obj):
    aspect = obj["black_length_px"] / max(obj["black_width_px"], 1e-6)
    shape = obj.get("object_shape", "unknown")
    if shape == "square":
        return abs(aspect - 1.0) + max(0.0, obj.get("centroid_delta_px", 0.0) / max(obj["black_width_px"], 1e-6) - 0.18)
    return abs(aspect - 2.0) * 0.35 + max(0.0, 1.45 - aspect) * 2.0


def merge_shape_candidates(candidates):
    kept = []
    for obj in sorted(candidates, key=lambda item: (shape_score(item), -item["area_px2"])):
        center = obj["center"]
        duplicate_index = None
        for index, existing in enumerate(kept):
            center_dist = float(np.linalg.norm(center - existing["center"]))
            max_dist = max(obj["black_width_px"], existing["black_width_px"], 12.0)
            if center_dist < max_dist:
                duplicate_index = index
                break
        if duplicate_index is None:
            kept.append(obj)
        elif shape_score(obj) + 0.15 < shape_score(kept[duplicate_index]):
            kept[duplicate_index] = obj
    kept.sort(key=lambda o: (o["center"][1], o["center"][0]))
    return kept


def detect_mixed_black_objects(gray, nm_per_pixel, scale_nm, segmenter):
    segmentation = None
    if segmenter is not None:
        try:
            segmentation = hybrid.bpartis_segmentation(gray, segmenter)
        except Exception:
            segmentation = None
    if segmentation is not None:
        rod_objects = detect_ellipse_black_objects_from_segmentation(gray, nm_per_pixel, scale_nm, segmentation)
    else:
        rod_objects, _ = hybrid.detect_bpartis_black_objects(gray, nm_per_pixel, scale_nm, segmenter)
    square_objects, _ = detect_square_black_objects(gray, nm_per_pixel, scale_nm, None, segmentation=segmentation)
    candidates = tag_objects(rod_objects, "ellipse") + tag_objects(square_objects, "square")
    return merge_shape_candidates(candidates), None


def detect_ellipse_black_objects_from_segmentation(gray, nm_per_pixel, scale_nm, segmentation):
    candidates = []
    for label in np.unique(segmentation):
        if label == 0:
            continue
        instance_mask = (segmentation == label).astype(np.uint8) * 255
        candidates.extend(hybrid.dark_core_candidates_from_mask(gray, instance_mask, nm_per_pixel, scale_nm))
    return hybrid.base.merge_candidates(candidates)


def square_core_size_is_acceptable(obj, black_nm, nm_per_pixel):
    length_nm = obj["black_length_px"] * nm_per_pixel
    area_nm2 = obj["area_px2"] * nm_per_pixel * nm_per_pixel
    aspect = obj["black_length_px"] / max(obj["black_width_px"], 1e-6)
    if not 0.75 <= aspect <= 3.5:
        return False
    return 6.0 <= black_nm <= 90.0 and 6.0 <= length_nm <= 130.0 and area_nm2 >= 60.0


def detect_square_black_objects(gray, nm_per_pixel, scale_nm, segmenter, segmentation=None):
    candidates = []
    if segmentation is None and segmenter is not None:
        try:
            segmentation = hybrid.bpartis_segmentation(gray, segmenter)
        except Exception:
            segmentation = None
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    thresholds = {
        float(np.percentile(blur, 0.8)),
        float(np.percentile(blur, 1.2)),
        float(np.percentile(blur, 2.0)),
        45.0,
        55.0,
        65.0,
        75.0,
        85.0,
    }
    for threshold in sorted(thresholds):
        threshold = min(95.0, max(25.0, threshold))
        dark = (blur <= threshold).astype(np.uint8) * 255
        dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            if cv2.contourArea(contour) < 20 or len(contour) < 5:
                continue
            for piece in hybrid.base.split_touching_contour(contour, gray):
                obj = hybrid.base.candidate_from_contour(piece, gray)
                if obj is None or not square_object_is_plausible(obj, gray, nm_per_pixel):
                    continue
                if segmentation is not None and not square_candidate_overlaps_particle_mask(obj, segmentation):
                    continue
                obj = apply_square_measurement_axes(obj)
                candidates.append(obj)
    return hybrid.base.merge_candidates(candidates), None


def square_candidate_overlaps_particle_mask(obj, segmentation):
    x, y, bw, bh = obj["bbox"]
    if bw <= 0 or bh <= 0:
        return False
    roi = segmentation[y : y + bh, x : x + bw]
    if roi.size == 0:
        return False
    shifted = obj["contour"].copy()
    shifted[:, 0, 0] -= x
    shifted[:, 0, 1] -= y
    contour_mask = np.zeros(roi.shape, dtype=np.uint8)
    cv2.drawContours(contour_mask, [shifted], 0, 255, -1)
    area = max(float(cv2.countNonZero(contour_mask)), 1.0)
    overlap = float(np.count_nonzero((roi > 0) & (contour_mask > 0))) / area
    center = obj["center"]
    cx = int(np.clip(round(float(center[0])), 0, segmentation.shape[1] - 1))
    cy = int(np.clip(round(float(center[1])), 0, segmentation.shape[0] - 1))
    return overlap >= 0.08 or segmentation[cy, cx] > 0


def square_object_is_plausible(obj, gray, nm_per_pixel):
    h, w = gray.shape
    x, y, bw, bh = obj["bbox"]
    margin = max(3, int(min(h, w) * 0.003))
    if x <= margin or y <= margin or x + bw >= w - margin or y + bh >= h - margin:
        return False
    if y > h * 0.86 and x > w * 0.45:
        return False
    if hybrid.base.overlaps_scale_bar_region(gray, obj["bbox"]):
        return False

    aspect = obj["black_length_px"] / max(obj["black_width_px"], 1e-6)
    if not 0.75 <= aspect <= 3.5:
        return False
    if not 0.25 <= obj.get("ellipse_fill_ratio", 0.0) <= 1.65:
        return False
    if obj.get("solidity", 0.0) < 0.65:
        return False
    if obj.get("mean_intensity") is None:
        obj["mean_intensity"] = hybrid.base.contour_mean_intensity(gray, obj["contour"])
    if obj["mean_intensity"] > 155:
        return False

    if nm_per_pixel:
        width_nm = obj["black_width_px"] * nm_per_pixel
        length_nm = obj["black_length_px"] * nm_per_pixel
        area_nm2 = obj["area_px2"] * nm_per_pixel * nm_per_pixel
        return 2.0 <= width_nm <= 60.0 and 2.0 <= length_nm <= 95.0 and area_nm2 >= 5.0
    return obj["area_px2"] >= 10.0


def pending_image_entry(image_path, run_dir):
    display_dir = run_dir / "display_images"
    display_dir.mkdir(parents=True, exist_ok=True)
    original_display = original_png_for_display(image_path, display_dir)
    return {
        "image_name": image_path.name,
        "image_path": str(image_path),
        "original_display": str(original_display),
        "auto_result_image": str(original_display),
        "nm_per_pixel": None,
        "scale_nm": None,
        "scale_bar_px": None,
        "mode": "pending",
        "records": [],
        "note": "pending",
        "status": "pending",
    }


def process_run_images_background(run_dir, image_paths, mode):
    try:
        base_mode = mode.replace("_allow_no_shell", "").replace("_shell", "")
        segmenter = None if base_mode == "square_fast" else get_segmenter()
        actual_mode = mode
        for image_path in image_paths:
            print(f"[auto] {image_path.name} mode={actual_mode}")
            try:
                entry = auto_measure_image(image_path, run_dir, segmenter, mode=actual_mode)
                entry["status"] = "done"
            except Exception as exc:
                entry = pending_image_entry(image_path, run_dir)
                entry["status"] = "error"
                entry["note"] = str(exc)
            state = load_state(run_dir)
            for index, image in enumerate(state["images"]):
                if image["image_name"] == image_path.name:
                    state["images"][index] = entry
                    break
            done = sum(1 for image in state["images"] if image.get("status") in {"done", "error"})
            state["processing"] = done < len(state["images"])
            state["processed_count"] = done
            state["total_count"] = len(state["images"])
            save_state(run_dir, state)
    finally:
        state = load_state(run_dir)
        state["processing"] = False
        state["processed_count"] = sum(1 for image in state["images"] if image.get("status") in {"done", "error"})
        state["total_count"] = len(state["images"])
        save_state(run_dir, state)


def start_background_processing(run_dir, images, mode):
    image_paths = [Path(item["copied"]) for item in images]
    worker = threading.Thread(target=process_run_images_background, args=(run_dir, image_paths, mode), daemon=True)
    worker.start()


def create_run(input_path, run_name=None, mode="rod_shell"):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = make_run_dir(run_name or timestamp)
    images = copy_input_images(input_path, run_dir)
    image_entries = [pending_image_entry(item["copied"], run_dir) for item in images]

    state = {
        "run_dir": str(run_dir),
        "created_at": timestamp,
        "processing": True,
        "processed_count": 0,
        "total_count": len(image_entries),
        "detect_mode": mode,
        "images": image_entries,
    }
    save_state(run_dir, state)
    start_background_processing(run_dir, images, mode)
    return state


def create_run_from_uploaded_images(upload_items, run_name=None, mode="rod_shell"):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = make_run_dir(run_name or timestamp)
    images = save_uploaded_images(upload_items, run_dir)
    image_entries = [pending_image_entry(item["copied"], run_dir) for item in images]

    state = {
        "run_dir": str(run_dir),
        "created_at": timestamp,
        "processing": True,
        "processed_count": 0,
        "total_count": len(image_entries),
        "detect_mode": mode,
        "images": image_entries,
    }
    save_state(run_dir, state)
    start_background_processing(run_dir, images, mode)
    return state


def state_path(run_dir):
    return Path(run_dir) / "annotations.json"


def save_state(run_dir, state):
    with STATE_LOCK:
        with open(state_path(run_dir), "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False, indent=2)


def load_state(run_dir):
    run_dir = Path(run_dir)
    with STATE_LOCK:
        with open(state_path(run_dir), "r", encoding="utf-8") as f:
            state = json.load(f)
    return repair_state_paths(state, run_dir)


def repair_state_paths(state, run_dir):
    run_dir = Path(run_dir)
    state["run_dir"] = str(run_dir)
    input_dir = run_dir / "input_images"
    display_dir = run_dir / "display_images"
    auto_dir = run_dir / "auto_results"
    corrected_dir = run_dir / "corrected_result_images"
    for image in state.get("images", []):
        image_name = image.get("image_name", "")
        if not image_name:
            continue
        stem = safe_stem(Path(image_name))

        image_path = input_dir / image_name
        if image_path.exists():
            image["image_path"] = str(image_path)

        original_display = display_dir / f"{stem}_original.png"
        if original_display.exists():
            image["original_display"] = str(original_display)

        auto_result = auto_dir / f"{stem}_auto.png"
        if auto_result.exists():
            image["auto_result_image"] = str(auto_result)

        corrected_result = corrected_dir / f"{stem}_corrected.png"
        if corrected_result.exists():
            image["corrected_result_image"] = str(corrected_result)
    return state


def active_state():
    if ACTIVE_RUN is None:
        return None
    return load_state(ACTIVE_RUN)


def list_runs():
    if not RUNS_DIR.exists():
        return []
    runs = []
    for path in sorted([p for p in RUNS_DIR.iterdir() if p.is_dir()], reverse=True):
        annotations = state_path(path)
        if not annotations.exists():
            continue
        try:
            state = load_state(path)
            image_count = len(state.get("images", []))
            record_count = sum(len(image.get("records", [])) for image in state.get("images", []))
            first_image = state.get("images", [{}])[0].get("image_name", "") if image_count else ""
            runs.append(
                {
                    "run_dir": str(path),
                    "name": path.name,
                    "image_count": image_count,
                    "record_count": record_count,
                    "first_image": first_image,
                }
            )
        except Exception:
            continue
    return runs


def rel_url(path):
    return "/file?path=" + quote(str(Path(path)).replace("\\", "/"))


def public_state(state):
    payload = dict(state)
    images = []
    for image in state["images"]:
        item = dict(image)
        item["original_display_url"] = rel_url(item["original_display"])
        item["auto_result_image_url"] = rel_url(item["auto_result_image"])
        if item.get("corrected_result_image"):
            item["corrected_result_image_url"] = rel_url(item["corrected_result_image"])
        images.append(item)
    payload["images"] = images
    return payload


def replace_image_records(image_name, records, scale_nm=None, nm_per_pixel=None, scale_bar_px=None):
    state = active_state()
    if state is None:
        raise RuntimeError("no active run")
    for image in state["images"]:
        if image["image_name"] == image_name:
            image["records"] = records
            if scale_nm is not None:
                image["scale_nm"] = float(scale_nm)
            if nm_per_pixel is not None:
                image["nm_per_pixel"] = float(nm_per_pixel)
            if scale_bar_px is not None:
                image["scale_bar_px"] = float(scale_bar_px)
            run_dir = Path(state["run_dir"])
            corrected_dir = run_dir / "corrected_result_images"
            corrected_dir.mkdir(parents=True, exist_ok=True)
            corrected_image = corrected_dir / f"{safe_stem(Path(image_name))}_corrected.png"
            draw_annotations(image["image_path"], records, corrected_image)
            image["corrected_result_image"] = str(corrected_image)
            image["corrected_result_image_url"] = rel_url(corrected_image)
            save_state(run_dir, state)
            return state
    raise KeyError(f"image not found: {image_name}")


def export_results():
    state = active_state()
    if state is None:
        raise RuntimeError("no active run")
    run_dir = Path(state["run_dir"])
    out_all = run_dir / "corrected_measurements_all.csv"
    out_final = run_dir / "corrected_measurements_final.csv"
    out_xlsx = run_dir / "corrected_measurements.xlsx"
    density_csv = run_dir / "corrected_density.csv"
    density_png = run_dir / "corrected_density.png"

    rows_all = []
    rows_final = []
    values = []
    for image in state["images"]:
        for record in image["records"]:
            row = {
                "image_name": image["image_name"],
                "label_id": record["label_id"],
                "black_width_nm": round(float(record["black_width_nm"]), 4),
                "outer_width_nm": round(float(record["outer_width_nm"]), 4),
                "membrane_thickness_nm": round(float(record["membrane_thickness_nm"]), 4),
                "category": record.get("category", "with_shell"),
                "object_shape": record.get("object_shape", ""),
                "status": record.get("status", "auto"),
            }
            rows_all.append(row)
            if row["status"] != "deleted":
                rows_final.append(row)
                if row["category"] != "no_shell":
                    values.append(float(row["membrane_thickness_nm"]))

    fieldnames = ["image_name", "label_id", "black_width_nm", "outer_width_nm", "membrane_thickness_nm", "category", "object_shape", "status"]
    for path, rows in [(out_all, rows_all), (out_final, rows_final)]:
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    write_excel_workbook(out_xlsx, fieldnames, rows_final, rows_all)

    if values:
        write_density_outputs(values, str(density_png), str(density_csv), "nm")
    else:
        with open(density_csv, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["membrane_thickness_nm", "density"])

    return {
        "all_csv": str(out_all),
        "final_csv": str(out_final),
        "xlsx": str(out_xlsx),
        "density_csv": str(density_csv),
        "density_png": str(density_png),
        "count": len(rows_final),
    }


def pick_input_path(kind="file"):
    if kind == "folder":
        script = r'''
Add-Type -AssemblyName System.Windows.Forms
$dialog = New-Object System.Windows.Forms.FolderBrowserDialog
$dialog.Description = "选择图片文件夹"
$dialog.ShowNewFolderButton = $false
if ($dialog.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {
  [Console]::OutputEncoding = [System.Text.Encoding]::UTF8
  Write-Output $dialog.SelectedPath
}
'''
    else:
        script = r'''
Add-Type -AssemblyName System.Windows.Forms
$dialog = New-Object System.Windows.Forms.OpenFileDialog
$dialog.Title = "选择图片文件"
$dialog.Filter = "Image files (*.tif;*.tiff;*.png;*.jpg;*.jpeg;*.bmp)|*.tif;*.tiff;*.png;*.jpg;*.jpeg;*.bmp|All files (*.*)|*.*"
$dialog.Multiselect = $false
if ($dialog.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {
  [Console]::OutputEncoding = [System.Text.Encoding]::UTF8
  Write-Output $dialog.FileName
}
'''
    return run_windows_dialog(script)


def export_results_as():
    result = export_results()
    target_xlsx = run_windows_dialog(r'''
Add-Type -AssemblyName System.Windows.Forms
$dialog = New-Object System.Windows.Forms.SaveFileDialog
$dialog.Title = "结果另存为"
$dialog.FileName = "corrected_measurements.xlsx"
$dialog.DefaultExt = "xlsx"
$dialog.Filter = "Excel workbook (*.xlsx)|*.xlsx|All files (*.*)|*.*"
if ($dialog.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {
  [Console]::OutputEncoding = [System.Text.Encoding]::UTF8
  Write-Output $dialog.FileName
}
''')

    if not target_xlsx:
        result["cancelled"] = True
        return result

    target_xlsx = Path(target_xlsx)
    target_xlsx.parent.mkdir(parents=True, exist_ok=True)
    saved_files = {}

    def copy_result(key, target):
        source = result.get(key)
        if source and Path(source).exists():
            shutil.copy2(source, target)
            saved_files[key] = str(target)

    stem = target_xlsx.with_suffix("")
    copy_result("xlsx", target_xlsx)
    copy_result("final_csv", stem.with_name(stem.name + "_final.csv"))
    copy_result("all_csv", stem.with_name(stem.name + "_all.csv"))
    copy_result("density_csv", stem.with_name(stem.name + "_density.csv"))
    copy_result("density_png", stem.with_name(stem.name + "_density.png"))

    result["saved_as"] = str(target_xlsx)
    result["saved_files"] = saved_files
    result["cancelled"] = False
    return result


def run_windows_dialog(script):
    import subprocess

    completed = subprocess.run(
        [
            "powershell.exe",
            "-NoProfile",
            "-STA",
            "-ExecutionPolicy",
            "Bypass",
            "-Command",
            script,
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if completed.returncode != 0:
        message = completed.stderr.strip() or completed.stdout.strip() or "Windows file dialog failed"
        raise RuntimeError(message)
    return completed.stdout.strip()


def write_excel_workbook(path, fieldnames, rows_final, rows_all):
    workbook = Workbook()
    final_sheet = workbook.active
    final_sheet.title = "final"
    write_rows_to_sheet(final_sheet, fieldnames, rows_final)

    all_sheet = workbook.create_sheet("all")
    write_rows_to_sheet(all_sheet, fieldnames, rows_all)

    summary_sheet = workbook.create_sheet("summary")
    final_values = [float(row["membrane_thickness_nm"]) for row in rows_final if row.get("category") != "no_shell"]
    summary_rows = [
        ("final_count", len(rows_final)),
        ("all_count", len(rows_all)),
        ("deleted_count", sum(1 for row in rows_all if row.get("status") == "deleted")),
        ("manual_added_count", sum(1 for row in rows_all if row.get("status") == "manual_added")),
        ("no_shell_count", sum(1 for row in rows_final if row.get("category") == "no_shell")),
        ("with_shell_count", sum(1 for row in rows_final if row.get("category") != "no_shell")),
    ]
    if final_values:
        summary_rows.extend(
            [
                ("mean_membrane_thickness_nm", round(float(np.mean(final_values)), 4)),
                ("median_membrane_thickness_nm", round(float(np.median(final_values)), 4)),
                ("min_membrane_thickness_nm", round(float(np.min(final_values)), 4)),
                ("max_membrane_thickness_nm", round(float(np.max(final_values)), 4)),
            ]
        )
    write_rows_to_sheet(summary_sheet, ["metric", "value"], [{"metric": k, "value": v} for k, v in summary_rows])

    workbook.save(path)


def write_rows_to_sheet(sheet, fieldnames, rows):
    sheet.append(fieldnames)
    for cell in sheet[1]:
        cell.font = Font(bold=True)
    for row in rows:
        sheet.append([row.get(field, "") for field in fieldnames])
    sheet.freeze_panes = "A2"
    for index, field in enumerate(fieldnames, start=1):
        width = max(len(str(field)) + 2, 12)
        for row in rows[:200]:
            width = max(width, min(len(str(row.get(field, ""))) + 2, 36))
        sheet.column_dimensions[get_column_letter(index)].width = width


class ManualReviewHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self.serve_file(INDEX_HTML)
            return
        if parsed.path == "/api/state":
            state = active_state()
            json_response(self, {"ok": True, "state": public_state(state) if state else None})
            return
        if parsed.path == "/api/runs":
            json_response(self, {"ok": True, "runs": list_runs(), "active_run": str(ACTIVE_RUN) if ACTIVE_RUN else None})
            return
        if parsed.path == "/file":
            query = parse_qs(parsed.query)
            path = unquote(query.get("path", [""])[0])
            self.serve_file(Path(path))
            return
        self.send_error(404)

    def do_POST(self):
        global ACTIVE_RUN
        parsed = urlparse(self.path)
        try:
            if parsed.path == "/api/upload-run":
                uploads, fields = read_upload_request(self)
                state = create_run_from_uploaded_images(uploads, run_name=fields.get("run_name"), mode=fields.get("detect_mode", "rod_shell"))
                ACTIVE_RUN = state["run_dir"]
                json_response(self, {"ok": True, "state": public_state(state)})
                return
            if parsed.path == "/api/load-uploaded-run":
                uploads, fields = read_upload_request(self)
                state = load_run_from_uploaded_folder(uploads, run_name=fields.get("run_name"))
                ACTIVE_RUN = state["run_dir"]
                json_response(self, {"ok": True, "state": public_state(state)})
                return
            if parsed.path == "/api/run":
                body = read_json_body(self)
                input_path = body.get("input_path", "")
                state = create_run(input_path, run_name=body.get("run_name"), mode=body.get("detect_mode", "rod_shell"))
                ACTIVE_RUN = state["run_dir"]
                json_response(self, {"ok": True, "state": public_state(state)})
                return
            if parsed.path == "/api/pick-input":
                body = read_json_body(self)
                path = pick_input_path(body.get("kind", "file"))
                json_response(self, {"ok": True, "path": path})
                return
            if parsed.path == "/api/load-run":
                body = read_json_body(self)
                run_dir = Path(body.get("run_dir", ""))
                if not state_path(run_dir).exists():
                    raise FileNotFoundError(f"run not found: {run_dir}")
                ACTIVE_RUN = str(run_dir)
                state = load_state(run_dir)
                json_response(self, {"ok": True, "state": public_state(state)})
                return
            if parsed.path == "/api/save-image":
                body = read_json_body(self)
                state = replace_image_records(
                    body["image_name"],
                    body["records"],
                    scale_nm=body.get("scale_nm"),
                    nm_per_pixel=body.get("nm_per_pixel"),
                    scale_bar_px=body.get("scale_bar_px"),
                )
                json_response(self, {"ok": True, "state": public_state(state)})
                return
            if parsed.path == "/api/export":
                result = export_results()
                json_response(self, {"ok": True, "result": result})
                return
            if parsed.path == "/api/export-as":
                result = export_results_as()
                json_response(self, {"ok": True, "result": result})
                return
        except Exception as exc:
            error_response(self, str(exc), status=500)
            return
        self.send_error(404)

    def serve_file(self, path):
        if not path.exists() or not path.is_file():
            self.send_error(404)
            return
        content_type = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def main():
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    if not INDEX_HTML.exists():
        raise RuntimeError(f"missing frontend: {INDEX_HTML}")
    server = ThreadingHTTPServer((HOST, PORT), ManualReviewHandler)
    print(f"Manual review app: http://{HOST}:{PORT}")
    server.serve_forever()


if __name__ == "__main__":
    main()
