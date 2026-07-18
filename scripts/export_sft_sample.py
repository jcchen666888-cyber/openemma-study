#!/usr/bin/env python3
"""Export one inspectable control-SFT record from nuScenes mini."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from nuscenes import NuScenes

from run_openemma_mini import DT_SECONDS, FUT_STEPS, OBS_STEPS, history_controls, scene_frames, signed_curvature


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataroot", type=Path, default=root / "data" / "nuscenes")
    parser.add_argument("--scene", default="scene-0103")
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--output", type=Path, default=root / "demo" / "openemma_sft_sample.jsonl")
    args = parser.parse_args()

    nusc = NuScenes(version="v1.0-mini", dataroot=str(args.dataroot), verbose=False)
    frames = scene_frames(nusc, args.scene)
    obs = frames[args.start_index : args.start_index + OBS_STEPS]
    future = frames[args.start_index + OBS_STEPS : args.start_index + OBS_STEPS + FUT_STEPS]
    obs_xyz = np.stack([frame.ego_translation for frame in obs])
    history_speeds, history_kappa = history_controls(obs_xyz)

    combined_xy = np.stack([obs[-1].ego_translation[:2]] + [frame.ego_translation[:2] for frame in future])
    future_speeds = np.linalg.norm(np.diff(combined_xy, axis=0), axis=1) / DT_SECONDS
    future_kappa = signed_curvature(combined_xy)[1:]
    target = ", ".join(
        f"[{speed:.2f}, {100.0 * curvature:.2f}]"
        for speed, curvature in zip(future_speeds, future_kappa)
    )
    history = ", ".join(
        f"[{speed:.2f}, {100.0 * curvature:.2f}]"
        for speed, curvature in zip(history_speeds, history_kappa)
    )
    relative_image = obs[-1].image_path.resolve().relative_to(args.dataroot.resolve()).as_posix()
    record = {
        "id": f"{args.scene}-{args.start_index:03d}",
        "image": relative_image,
        "sample_token": obs[-1].sample_token,
        "history_controls_speed_mps_curvature_x100": history,
        "instruction": (
            "Given the front camera image and ten historical [speed_m_per_s, curvature_x100] "
            "pairs, output exactly ten future pairs at 0.5-second intervals."
        ),
        "target": target,
        "metadata": {
            "dataset": "nuScenes v1.0-mini",
            "dt_seconds": DT_SECONDS,
            "note": "Control-only ground truth; rationale labels require a separate annotation process.",
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"PASS: wrote one SFT teaching record to {args.output.resolve()}")


if __name__ == "__main__":
    main()

