#!/usr/bin/env python3
"""Audit links, evidence files, metrics, and accidental large assets."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
SKIP_DIRS = {".git", "_deps", "artifacts", "data", "models", "work_dirs", "__pycache__"}
LARGE_SUFFIXES = {".safetensors", ".pth", ".pt", ".pkl", ".bin", ".tgz", ".zip"}


def audit_links() -> int:
    checked = 0
    for source in [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]:
        text = source.read_text(encoding="utf-8")
        for raw in LINK_RE.findall(text):
            target = raw.split("#", 1)[0]
            if not target or "://" in target or target.startswith("mailto:"):
                continue
            resolved = (source.parent / target).resolve()
            if not resolved.exists():
                raise AssertionError(f"Broken link in {source.relative_to(ROOT)}: {raw}")
            checked += 1
    return checked


def audit_outputs() -> None:
    report = json.loads((ROOT / "outputs/sample/prediction.json").read_text(encoding="utf-8"))
    metrics = report["metrics"]
    expected = {"ade_1s_m", "ade_2s_m", "ade_3s_m", "ade_5s_m", "fde_5s_m"}
    if set(metrics) != expected or not all(math.isfinite(metrics[key]) for key in expected):
        raise AssertionError(f"Invalid metrics: {metrics}")
    if len(report["prediction"]["speed_mps"]) != 10:
        raise AssertionError("Prediction must contain exactly 10 controls")
    yolo = json.loads((ROOT / "outputs/sample/yolo3d.json").read_text(encoding="utf-8"))
    if not yolo["detections_2d"] or Path(yolo["image"]).is_absolute():
        raise AssertionError("YOLO evidence is empty or leaks an absolute path")
    for relative in ["prediction.png", "yolo3d.png", "input_cam_front.jpg"]:
        if not (ROOT / "outputs/sample" / relative).is_file():
            raise AssertionError(f"Missing evidence image: {relative}")


def audit_assets() -> int:
    checked = 0
    for path in ROOT.rglob("*"):
        if not path.is_file() or any(part in SKIP_DIRS for part in path.parts):
            continue
        if path.suffix.lower() in LARGE_SUFFIXES:
            raise AssertionError(f"Large asset must not be published: {path.relative_to(ROOT)}")
        if path.stat().st_size > 10 * 1024 * 1024:
            raise AssertionError(f"Unexpected file over 10 MiB: {path.relative_to(ROOT)}")
        checked += 1
    return checked


def main() -> None:
    links = audit_links()
    audit_outputs()
    files = audit_assets()
    print(f"PASS: {links} local links, structured outputs, and {files} publishable files audited")


if __name__ == "__main__":
    main()

