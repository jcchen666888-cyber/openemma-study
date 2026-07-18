#!/usr/bin/env python3
"""Verify the pinned OpenEMMA study assets without loading the full VLM."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from nuscenes import NuScenes


MODEL_ID = "Qwen/Qwen2-VL-7B-Instruct"
MODEL_REVISION = "eed13092ef92e448dd6875b2a00151bd3f7db0ac"
UPSTREAM_REVISION = "8403ea636696c5c10e8fdeca566410de0a07e449"
TARGET_SCENES = {"scene-0103", "scene-1077"}


def model_snapshot(cache_dir: Path) -> Path:
    return (
        cache_dir
        / "models--Qwen--Qwen2-VL-7B-Instruct"
        / "snapshots"
        / MODEL_REVISION
    )


def verify_model(cache_dir: Path) -> dict[str, object]:
    snapshot = model_snapshot(cache_dir)
    index_path = snapshot / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"Missing model index: {index_path}")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    shards = sorted(set(index["weight_map"].values()))
    missing = [name for name in shards if not (snapshot / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing model shards: {missing}")
    sizes = {name: (snapshot / name).stat().st_size for name in shards}
    total = sum(sizes.values())
    if len(shards) != 5 or total < 15_000_000_000:
        raise RuntimeError(f"Unexpected model payload: {len(shards)} shards, {total} bytes")
    return {
        "model_id": MODEL_ID,
        "revision": MODEL_REVISION,
        "snapshot": str(snapshot.resolve()),
        "shards": sizes,
        "weight_bytes": total,
    }


def verify_dataset(dataroot: Path) -> dict[str, object]:
    nusc = NuScenes(version="v1.0-mini", dataroot=str(dataroot), verbose=False)
    names = {scene["name"] for scene in nusc.scene}
    missing = TARGET_SCENES - names
    if missing:
        raise RuntimeError(f"Required scenes are absent: {sorted(missing)}")
    if (len(nusc.scene), len(nusc.sample), len(nusc.sample_data)) != (10, 404, 31206):
        raise RuntimeError(
            "Unexpected nuScenes mini cardinality: "
            f"{len(nusc.scene)}, {len(nusc.sample)}, {len(nusc.sample_data)}"
        )
    return {
        "dataroot": str(dataroot.resolve()),
        "scenes": len(nusc.scene),
        "samples": len(nusc.sample),
        "sample_data": len(nusc.sample_data),
        "target_scenes": sorted(TARGET_SCENES),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.root.resolve()
    report = {
        "upstream_revision": UPSTREAM_REVISION,
        "dataset": verify_dataset(root / "data" / "nuscenes"),
        "model": verify_model(root / "artifacts" / "huggingface"),
        "runtime": {
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
    }
    if not report["runtime"]["cuda_available"]:
        raise RuntimeError("PyTorch cannot see CUDA")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("PASS: dataset, pinned model snapshot, and CUDA runtime are ready")


if __name__ == "__main__":
    main()

