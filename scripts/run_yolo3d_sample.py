#!/usr/bin/env python3
"""Run OpenEMMA's visual-specialist branch on the same sample frame."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
from nuscenes import NuScenes


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", default="scene-0103")
    parser.add_argument("--frame-index", type=int, default=9)
    parser.add_argument("--dataroot", type=Path, default=root / "data" / "nuscenes")
    parser.add_argument("--upstream-root", type=Path, default=root / "_deps" / "OpenEMMA-main")
    parser.add_argument("--output-dir", type=Path, default=root / "outputs" / "sample")
    args = parser.parse_args()

    os.environ.setdefault("TORCH_HOME", str(root / "artifacts" / "torch"))
    sys.path.insert(0, str(args.upstream_root.resolve()))
    from openemma.YOLO3D.inference import detect2DFromCVImg, yolo3d_nuScenes

    nusc = NuScenes(version="v1.0-mini", dataroot=str(args.dataroot), verbose=False)
    scene = next((item for item in nusc.scene if item["name"] == args.scene), None)
    if scene is None:
        raise ValueError(f"Unknown scene: {args.scene}")
    samples = []
    token = scene["first_sample_token"]
    while token:
        sample = nusc.get("sample", token)
        samples.append(sample)
        token = sample["next"]
    sample = samples[args.frame_index]
    cam = nusc.get("sample_data", sample["data"]["CAM_FRONT"])
    calibration = nusc.get("calibrated_sensor", cam["calibrated_sensor_token"])
    image_path = Path(nusc.dataroot) / cam["filename"]
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(image_path)

    weight_path = args.upstream_root / "openemma" / "YOLO3D" / "yolo11n_nuimages.pt"
    detections = detect2DFromCVImg(str(weight_path), image.copy())
    rendered = yolo3d_nuScenes(image.copy(), calib=calibration)[0]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / "yolo3d.png"
    if not cv2.imwrite(str(output_path), rendered):
        raise RuntimeError(f"Could not write {output_path}")

    report = {
        "scene": args.scene,
        "frame_index": args.frame_index,
        "sample_token": sample["token"],
        "image": cam["filename"].replace("\\", "/"),
        "fine_tuned_yolo_weight_bytes": weight_path.stat().st_size,
        "detections_2d": [
            {
                "class": detection.detected_class,
                "top_left": list(detection.box_2d[0]),
                "bottom_right": list(detection.box_2d[1]),
            }
            for detection in detections
        ],
    }
    (args.output_dir / "yolo3d.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({"detections": len(detections), "classes": [d.detected_class for d in detections]}))
    print(f"PASS: YOLO3D visualization written to {output_path.resolve()}")


if __name__ == "__main__":
    main()
