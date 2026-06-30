import csv
import shutil
import subprocess
import tarfile
import tempfile
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PACKAGE_DIR = ROOT / "LAK_C014_S3_PF_18_package"

ARCHIVE_EXTS = {".zip", ".rar", ".7z", ".tar", ".gz", ".tgz", ".bz2", ".xz"}
IMAGE_EXTS = {".tif", ".tiff"}
SKIP_DIR_NAMES = {
    ".git",
    "__pycache__",
    PACKAGE_DIR.name,
    "WSL2",
}


def unique_path(dst_dir: Path, name: str) -> Path:
    candidate = dst_dir / name
    if not candidate.exists():
        return candidate
    stem = candidate.stem
    suffix = candidate.suffix
    for i in range(1, 10000):
        candidate = dst_dir / f"{stem}_{i}{suffix}"
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"Cannot create unique path for {name}")


def is_archive(path: Path) -> bool:
    name = path.name.lower()
    return path.suffix.lower() in ARCHIVE_EXTS or name.endswith((".tar.gz", ".tar.bz2", ".tar.xz"))


def iter_files(root: Path):
    for path in root.rglob("*"):
        if any(part in SKIP_DIR_NAMES for part in path.relative_to(root).parts):
            continue
        if path.is_file():
            yield path


def copy_file(src: Path, dst_dir: Path) -> Path:
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = unique_path(dst_dir, src.name)
    shutil.copy2(src, dst)
    return dst


def extract_zip_tifs(archive: Path, dst_dir: Path):
    extracted = []
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            inner = Path(info.filename)
            if info.is_dir() or inner.suffix.lower() not in IMAGE_EXTS:
                continue
            dst = unique_path(dst_dir, f"{archive.stem}__{inner.name}")
            with zf.open(info) as src, open(dst, "wb") as out:
                shutil.copyfileobj(src, out)
            extracted.append(dst)
    return extracted


def extract_tar_tifs(archive: Path, dst_dir: Path):
    extracted = []
    with tarfile.open(archive) as tf:
        for member in tf.getmembers():
            inner = Path(member.name)
            if not member.isfile() or inner.suffix.lower() not in IMAGE_EXTS:
                continue
            src = tf.extractfile(member)
            if src is None:
                continue
            dst = unique_path(dst_dir, f"{archive.stem}__{inner.name}")
            with src, open(dst, "wb") as out:
                shutil.copyfileobj(src, out)
            extracted.append(dst)
    return extracted


def extract_with_7zip_tifs(archive: Path, dst_dir: Path):
    exe = shutil.which("7z") or shutil.which("7za")
    if not exe:
        return []

    extracted = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        result = subprocess.run(
            [exe, "x", str(archive), f"-o{tmp_dir}", "-y"],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            return []

        for tif in tmp_dir.rglob("*"):
            if tif.is_file() and tif.suffix.lower() in IMAGE_EXTS:
                dst = unique_path(dst_dir, f"{archive.stem}__{tif.name}")
                shutil.copy2(tif, dst)
                extracted.append(dst)
    return extracted


def extract_archive_tifs(archive: Path, dst_dir: Path):
    try:
        if archive.suffix.lower() == ".zip":
            return extract_zip_tifs(archive, dst_dir), ""
        if tarfile.is_tarfile(archive):
            return extract_tar_tifs(archive, dst_dir), ""
        extracted = extract_with_7zip_tifs(archive, dst_dir)
        if extracted:
            return extracted, ""
        return [], "unsupported archive type or 7z not available"
    except Exception as exc:
        return [], str(exc)


def main():
    if PACKAGE_DIR.exists():
        shutil.rmtree(PACKAGE_DIR)

    subdirs = {
        "archives": PACKAGE_DIR / "archives",
        "extracted_tif": PACKAGE_DIR / "extracted_tif",
        "source_tif": PACKAGE_DIR / "source_tif",
        "code": PACKAGE_DIR / "code",
        "outputs": PACKAGE_DIR / "outputs",
    }
    for path in subdirs.values():
        path.mkdir(parents=True, exist_ok=True)

    manifest_rows = []
    all_files = list(iter_files(ROOT))
    archives = [p for p in all_files if is_archive(p)]
    source_tifs = [p for p in all_files if p.suffix.lower() in IMAGE_EXTS]

    for archive in archives:
        copied = copy_file(archive, subdirs["archives"])
        extracted, error = extract_archive_tifs(archive, subdirs["extracted_tif"])
        manifest_rows.append(
            {
                "type": "archive",
                "source": str(archive),
                "copied_to": str(copied),
                "extracted_tif_count": len(extracted),
                "note": error,
            }
        )
        for img in extracted:
            manifest_rows.append(
                {
                    "type": "extracted_tif",
                    "source": str(archive),
                    "copied_to": str(img),
                    "extracted_tif_count": "",
                    "note": "",
                }
            )

    for tif in source_tifs:
        copied = copy_file(tif, subdirs["source_tif"])
        manifest_rows.append(
            {
                "type": "source_tif",
                "source": str(tif),
                "copied_to": str(copied),
                "extracted_tif_count": "",
                "note": "",
            }
        )

    code_files = [ROOT / "measure_black_object_membrane.py", ROOT / "organize_lak_outputs.py"]
    for code in code_files:
        if code.exists():
            copied = copy_file(code, subdirs["code"])
            manifest_rows.append(
                {
                    "type": "code",
                    "source": str(code),
                    "copied_to": str(copied),
                    "extracted_tif_count": "",
                    "note": "",
                }
            )

    output_names = [
        "LAK.C.014_S3_PF_18_measurements.png",
        "LAK.C.014_S3_PF_18_measurements.csv",
        "LAK.C.014_S3_PF_18_density.png",
        "LAK.C.014_S3_PF_18_density.csv",
    ]
    for name in output_names:
        src = ROOT / name
        if src.exists():
            copied = copy_file(src, subdirs["outputs"])
            manifest_rows.append(
                {
                    "type": "output",
                    "source": str(src),
                    "copied_to": str(copied),
                    "extracted_tif_count": "",
                    "note": "",
                }
            )

    manifest = PACKAGE_DIR / "manifest.csv"
    with open(manifest, "w", newline="", encoding="utf-8-sig") as f:
        fieldnames = ["type", "source", "copied_to", "extracted_tif_count", "note"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest_rows)

    print(f"package_dir={PACKAGE_DIR}")
    print(f"archives={len(archives)}")
    print(f"source_tifs={len(source_tifs)}")
    print(f"extracted_tifs={sum(1 for r in manifest_rows if r['type'] == 'extracted_tif')}")
    print(f"manifest={manifest}")


if __name__ == "__main__":
    main()
