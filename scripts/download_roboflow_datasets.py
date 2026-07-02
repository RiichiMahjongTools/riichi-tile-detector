from __future__ import annotations

import argparse
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

from roboflow import Roboflow


@dataclass(frozen=True)
class DatasetSpec:
    slug: str
    workspace: str
    project: str
    version: int


DATASETS = [
    DatasetSpec("riichi-mahjong", "mahjong-1ibsu", "riichi-mahjong-nmfg3", 3),
    DatasetSpec("mahjong-ocr", "ainakows-workspace", "mahjong-ocr", 3),
    DatasetSpec(
        "mahjong-combined",
        "blairs-workspace-blcdj",
        "mahjong_combined_dataset",
        1,
    ),
    DatasetSpec(
        "mahjong-image-detection",
        "mahjong-i2y79",
        "mahjong-image-detection",
        2,
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download the four Roboflow mahjong datasets in YOLOv8 format."
    )
    parser.add_argument("--output-root", default="datasets/raw", type=Path)
    parser.add_argument("--format", default="yolov8")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    api_key = os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        raise SystemExit("Set ROBOFLOW_API_KEY in the current shell before downloading.")

    args.output_root.mkdir(parents=True, exist_ok=True)
    rf = Roboflow(api_key=api_key)

    for spec in DATASETS:
        target = args.output_root / spec.slug
        data_yaml = target / "data.yaml"
        if data_yaml.exists() and not args.overwrite:
            print(f"[skip] {spec.slug}: {data_yaml} already exists")
            continue
        if target.exists() and args.overwrite:
            shutil.rmtree(target)
        target.mkdir(parents=True, exist_ok=True)

        print(
            f"[download] {spec.slug}: "
            f"{spec.workspace}/{spec.project}/{spec.version} -> {target}"
        )
        project = rf.workspace(spec.workspace).project(spec.project)
        version = project.version(spec.version)
        version.download(args.format, location=str(target), overwrite=True)

        if not data_yaml.exists():
            matches = list(target.rglob("data.yaml"))
            if not matches:
                raise RuntimeError(f"{spec.slug}: download finished but data.yaml is missing")
            print(f"[note] {spec.slug}: data.yaml is nested at {matches[0]}")

    print("[done] Roboflow datasets are ready.")


if __name__ == "__main__":
    main()
