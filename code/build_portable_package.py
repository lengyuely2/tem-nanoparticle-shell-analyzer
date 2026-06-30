import shutil
import subprocess
from pathlib import Path


PACKAGE_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = PACKAGE_DIR.parents[0]
DIST_DIR = PROJECT_ROOT / "AuNRs_SiO2_manual_review_portable"
APP_DIR = DIST_DIR / "app"
ENV_ZIP = DIST_DIR / "python_env.zip"
ENV_DIR = DIST_DIR / "python_env"
CONDA_PACK = Path(r"D:\Anaconda\envs\image_process\Scripts\conda-pack.exe")


def copy_file(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def copy_tree(src: Path, dst: Path):
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".git"))


def main():
    if DIST_DIR.exists():
        shutil.rmtree(DIST_DIR)
    APP_DIR.mkdir(parents=True)

    code_dir = PACKAGE_DIR / "code"
    for name in [
        "manual_review_app.py",
        "batch_measure_bpartis_hybrid.py",
        "batch_measure_extracted_tifs.py",
        "measure_black_object_membrane.py",
    ]:
        copy_file(code_dir / name, APP_DIR / "code" / name)

    copy_tree(PACKAGE_DIR / "manual_review", APP_DIR / "manual_review")
    shutil.rmtree(APP_DIR / "manual_review" / "runs", ignore_errors=True)
    (APP_DIR / "manual_review" / "runs").mkdir(parents=True, exist_ok=True)

    ide_src = PACKAGE_DIR / "external_tools" / "imagedataextractor" / "imagedataextractor"
    copy_tree(ide_src / "segment", APP_DIR / "external_tools" / "imagedataextractor" / "imagedataextractor" / "segment")
    copy_tree(ide_src / "models", APP_DIR / "external_tools" / "imagedataextractor" / "imagedataextractor" / "models")

    start_bat = DIST_DIR / "启动人工校正工具.bat"
    start_bat.write_text(
        "\n".join(
            [
                "@echo off",
                "setlocal",
                "cd /d %~dp0",
                "if exist python_env\\Scripts\\conda-unpack.exe (",
                "  if not exist python_env\\.unpacked (",
                "    echo First launch setup, please wait...",
                "    call python_env\\Scripts\\conda-unpack.exe",
                "    type nul > python_env\\.unpacked",
                "  )",
                ")",
                "start http://127.0.0.1:8000",
                "python_env\\python.exe app\\code\\manual_review_app.py",
                "pause",
                "",
            ]
        ),
        encoding="utf-8",
    )

    readme = DIST_DIR / "使用说明.txt"
    readme.write_text(
        "\n".join(
            [
                "AuNR@SiO2 自动识别 + 人工校正 便携包",
                "",
                "使用方法：",
                "1. 双击 “启动人工校正工具.bat”。",
                "2. 第一次启动会进行环境修复，可能需要几分钟。",
                "3. 浏览器会自动打开 http://127.0.0.1:8000。",
                "4. 在网页顶部输入单张图片路径或图片文件夹路径，然后点击“自动识别”。",
                "5. 人工删除、添加或拖动线段后，点击“保存当前图”。",
                "6. 点击“导出结果”，会生成 CSV、XLSX 和密度图。",
                "",
                "输出位置：",
                "app\\manual_review\\runs\\时间戳\\",
                "",
                "注意：",
                "- 本包不包含实验图片和历史结果。",
                "- 只支持 Windows。",
                "- 路径中建议不要包含特殊符号。",
                "",
            ]
        ),
        encoding="utf-8",
    )

    print("Packing conda environment. This may take a long time...")
    subprocess.check_call(
        [
            str(CONDA_PACK),
            "-n",
            "segment",
            "-o",
            str(ENV_ZIP),
            "--force",
        ]
    )
    print("Extracting environment...")
    shutil.unpack_archive(str(ENV_ZIP), str(ENV_DIR), "zip")
    ENV_ZIP.unlink()
    print(f"Portable package created: {DIST_DIR}")


if __name__ == "__main__":
    main()
