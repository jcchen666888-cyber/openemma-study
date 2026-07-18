#!/usr/bin/env python3
"""Run a bounded, paper-aligned OpenEMMA prediction on nuScenes mini.

The upstream repository loops over complete scenes and imports every optional
backbone at module import time.  This runner keeps the same Qwen prompting and
speed/curvature planning idea while adding explicit sample bounds, deterministic
decoding, unit-aware integration, structured output, and failure checks.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import matplotlib
import numpy as np
import torch
from nuscenes import NuScenes
from PIL import Image
from pyquaternion import Quaternion
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


MODEL_ID = "Qwen/Qwen2-VL-7B-Instruct"
MODEL_REVISION = "eed13092ef92e448dd6875b2a00151bd3f7db0ac"
UPSTREAM_REVISION = "8403ea636696c5c10e8fdeca566410de0a07e449"
DT_SECONDS = 0.5
OBS_STEPS = 10
FUT_STEPS = 10


@dataclass
class SceneFrame:
    sample_token: str
    timestamp_us: int
    image_path: Path
    ego_translation: np.ndarray
    ego_rotation: Quaternion
    calibrated_sensor: dict


def scene_frames(nusc: NuScenes, scene_name: str) -> list[SceneFrame]:
    matches = [s for s in nusc.scene if s["name"] == scene_name]
    if len(matches) != 1:
        raise ValueError(f"Expected one scene named {scene_name}, got {len(matches)}")
    frames: list[SceneFrame] = []
    token = matches[0]["first_sample_token"]
    while token:
        sample = nusc.get("sample", token)
        cam = nusc.get("sample_data", sample["data"]["CAM_FRONT"])
        pose = nusc.get("ego_pose", cam["ego_pose_token"])
        calib = nusc.get("calibrated_sensor", cam["calibrated_sensor_token"])
        frames.append(
            SceneFrame(
                sample_token=token,
                timestamp_us=int(sample["timestamp"]),
                image_path=Path(nusc.dataroot) / cam["filename"],
                ego_translation=np.asarray(pose["translation"], dtype=np.float64),
                ego_rotation=Quaternion(pose["rotation"]),
                calibrated_sensor=calib,
            )
        )
        token = sample["next"]
    if len(frames) < OBS_STEPS + FUT_STEPS:
        raise RuntimeError(f"Scene {scene_name} has only {len(frames)} frames")
    deltas = np.diff([f.timestamp_us for f in frames]) / 1e6
    if (
        not np.all(deltas > 0)
        or not np.isclose(np.median(deltas), DT_SECONDS, atol=0.02)
        or np.any((deltas < 0.35) | (deltas > 0.65))
    ):
        raise RuntimeError(f"Unexpected sample cadence: {deltas.tolist()}")
    return frames


def signed_curvature(points_xy: np.ndarray) -> np.ndarray:
    """Estimate signed discrete curvature using the circumcircle formula."""
    result = np.zeros(len(points_xy), dtype=np.float64)
    for i in range(1, len(points_xy) - 1):
        p1, p2, p3 = points_xy[i - 1 : i + 2]
        a = np.linalg.norm(p2 - p1)
        b = np.linalg.norm(p3 - p2)
        c = np.linalg.norm(p3 - p1)
        cross = np.cross(p2 - p1, p3 - p1)
        if a * b * c > 1e-9:
            result[i] = 2.0 * float(cross) / (a * b * c)
    if len(result) > 2:
        result[0], result[-1] = result[1], result[-2]
    return result


def history_controls(points_xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    diffs = np.diff(points_xyz[:, :2], axis=0, prepend=points_xyz[[0], :2])
    speeds = np.linalg.norm(diffs, axis=1) / DT_SECONDS
    if len(speeds) > 1:
        speeds[0] = speeds[1]
    return speeds, signed_curvature(points_xyz[:, :2])


def integrate_controls(
    speeds: np.ndarray,
    curvatures: np.ndarray,
    start_xy: np.ndarray,
    start_heading: float,
) -> np.ndarray:
    """Discrete form of theta'=kappa*v, x'=v*cos(theta), y'=v*sin(theta)."""
    if len(speeds) != len(curvatures):
        raise ValueError("Speed and curvature lengths differ")
    points = np.zeros((len(speeds), 2), dtype=np.float64)
    x, y = map(float, start_xy)
    theta = float(start_heading)
    for i, (speed, curvature) in enumerate(zip(speeds, curvatures)):
        theta_mid = theta + 0.5 * float(curvature) * float(speed) * DT_SECONDS
        x += float(speed) * math.cos(theta_mid) * DT_SECONDS
        y += float(speed) * math.sin(theta_mid) * DT_SECONDS
        theta += float(curvature) * float(speed) * DT_SECONDS
        points[i] = (x, y)
    return points


def matrix_from_pose(translation: Iterable[float], rotation: Iterable[float]) -> np.ndarray:
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = Quaternion(rotation).rotation_matrix
    matrix[:3, 3] = np.asarray(translation, dtype=np.float64)
    return matrix


def project_world(points_world: np.ndarray, frame: SceneFrame) -> np.ndarray:
    ego_to_global = matrix_from_pose(frame.ego_translation, frame.ego_rotation)
    sensor_to_ego = matrix_from_pose(
        frame.calibrated_sensor["translation"], frame.calibrated_sensor["rotation"]
    )
    sensor_to_global = ego_to_global @ sensor_to_ego
    global_to_sensor = np.linalg.inv(sensor_to_global)
    homogeneous = np.c_[points_world, np.ones(len(points_world))]
    camera = (global_to_sensor @ homogeneous.T).T[:, :3]
    valid = camera[:, 2] > 0.1
    pixels = np.full((len(points_world), 2), np.nan, dtype=np.float64)
    if valid.any():
        intrinsic = np.asarray(frame.calibrated_sensor["camera_intrinsic"], dtype=np.float64)
        projected = (intrinsic @ camera[valid].T).T
        pixels[valid] = projected[:, :2] / projected[:, 2:3]
    return pixels


def parse_controls(text: str) -> tuple[np.ndarray, np.ndarray]:
    pairs = re.findall(
        r"\[\s*([-+]?\d+(?:\.\d+)?)\s*,\s*([-+]?\d+(?:\.\d+)?)\s*\]",
        text,
    )
    if len(pairs) < FUT_STEPS:
        raise ValueError(f"Expected at least {FUT_STEPS} [speed, curvature] pairs, got {len(pairs)}")
    values = np.asarray([(float(v), float(k)) for v, k in pairs[:FUT_STEPS]])
    if not np.isfinite(values).all():
        raise ValueError("The model emitted non-finite controls")
    speeds = np.clip(values[:, 0], 0.0, 35.0)
    curvatures = np.clip(values[:, 1] / 100.0, -0.5, 0.5)
    return speeds, curvatures


class QwenReasoner:
    def __init__(self, cache_dir: Path) -> None:
        started = time.perf_counter()
        self.processor = AutoProcessor.from_pretrained(
            MODEL_ID,
            revision=MODEL_REVISION,
            cache_dir=str(cache_dir),
            local_files_only=True,
            use_fast=False,
        )
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            MODEL_ID,
            revision=MODEL_REVISION,
            cache_dir=str(cache_dir),
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            attn_implementation="sdpa",
        ).eval()
        # The upstream model card carries sampling-only defaults.  Clear them
        # so greedy decoding is explicit and Transformers emits no misleading
        # temperature/top-p warnings.
        self.model.generation_config.temperature = None
        self.model.generation_config.top_p = None
        self.model.generation_config.top_k = None
        self.load_seconds = time.perf_counter() - started

    @torch.inference_mode()
    def ask(self, image_path: Path, prompt: str, max_new_tokens: int) -> str:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": str(image_path.resolve())},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        chat = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[chat],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(self.model.device)
        output = self.model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=max_new_tokens,
            use_cache=True,
        )
        trimmed = output[:, inputs.input_ids.shape[1] :]
        return self.processor.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0].strip()


def make_prompts(speeds: np.ndarray, curvatures: np.ndarray) -> dict[str, str]:
    history = ", ".join(
        f"[{speed:.2f}, {100.0 * curvature:.2f}]"
        for speed, curvature in zip(speeds, curvatures)
    )
    return {
        "scene": (
            "You are an autonomous-driving scene analyst. Briefly describe this front-camera "
            "scene, including traffic lights, lane markings, road geometry, vehicles, cyclists, "
            "and pedestrians. State only evidence visible in the image."
        ),
        "objects": (
            "List the two or three road users or obstacles most important to the ego vehicle. "
            "For each, give its image location, current motion, and why it matters. Be concise."
        ),
        "intent": (
            "Infer a cautious high-level ego intent from the lane geometry and traffic: turn left, "
            "turn right, or go straight; and accelerate, maintain speed, decelerate, or stop. "
            "Explain the choice in one short paragraph."
        ),
        "history": history,
    }


def planning_prompt(prompts: dict[str, str], answers: dict[str, str]) -> str:
    return f"""You are planning the ego vehicle for the next 5 seconds at 0.5-second intervals.
Scene description: {answers['scene']}
Critical objects: {answers['objects']}
Driving intent: {answers['intent']}
Historical controls are [speed_m_per_s, curvature_times_100] from oldest to newest:
{prompts['history']}

Predict exactly 10 future controls. Curvature is signed: positive turns left, negative turns right,
and zero is straight. Output only this format with no prose:
[speed_1, curvature_x100_1], [speed_2, curvature_x100_2], ..., [speed_10, curvature_x100_10]"""


def horizon_ade(pred: np.ndarray, gt: np.ndarray, steps: int) -> float:
    return float(np.linalg.norm(pred[:steps] - gt[:steps], axis=1).mean())


def render_result(
    image_path: Path,
    frame: SceneFrame,
    pred_world: np.ndarray,
    gt_world: np.ndarray,
    speeds: np.ndarray,
    curvatures: np.ndarray,
    output_path: Path,
) -> None:
    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        raise FileNotFoundError(image_path)
    overlay = image_bgr.copy()
    ground_z = frame.ego_translation[2]
    pred_xyz = np.c_[pred_world, np.full(len(pred_world), ground_z)]
    gt_xyz = np.c_[gt_world, np.full(len(gt_world), ground_z)]
    for pixels, color in (
        (project_world(gt_xyz, frame), (0, 180, 0)),
        (project_world(pred_xyz, frame), (0, 0, 255)),
    ):
        valid_points = []
        for u, v in pixels:
            if np.isfinite(u) and np.isfinite(v) and 0 <= u < overlay.shape[1] and 0 <= v < overlay.shape[0]:
                valid_points.append((int(round(u)), int(round(v))))
        if len(valid_points) >= 2:
            cv2.polylines(overlay, [np.asarray(valid_points)], False, color, 4, cv2.LINE_AA)

    fig = plt.figure(figsize=(14, 8), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, width_ratios=(1.6, 1.0))
    ax_image = fig.add_subplot(grid[:, 0])
    ax_image.imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
    ax_image.set_title("OpenEMMA input and projected plan (red=prediction, green=GT)")
    ax_image.axis("off")

    ax_path = fig.add_subplot(grid[0, 1])
    ax_path.plot(gt_world[:, 0], gt_world[:, 1], "o-", label="ground truth")
    ax_path.plot(pred_world[:, 0], pred_world[:, 1], "o-", label="Qwen2-VL plan")
    ax_path.set_aspect("equal", adjustable="datalim")
    ax_path.set_title("5-second trajectory in global coordinates")
    ax_path.set_xlabel("global x (m)")
    ax_path.set_ylabel("global y (m)")
    ax_path.grid(alpha=0.3)
    ax_path.legend()

    ax_control = fig.add_subplot(grid[1, 1])
    times = DT_SECONDS * np.arange(1, len(speeds) + 1)
    ax_control.plot(times, speeds, "o-", color="tab:blue", label="speed (m/s)")
    ax_control.set_xlabel("future time (s)")
    ax_control.set_ylabel("speed (m/s)", color="tab:blue")
    ax_control.tick_params(axis="y", labelcolor="tab:blue")
    ax_kappa = ax_control.twinx()
    ax_kappa.plot(times, curvatures, "s--", color="tab:orange", label="curvature (1/m)")
    ax_kappa.set_ylabel("curvature (1/m)", color="tab:orange")
    ax_kappa.tick_params(axis="y", labelcolor="tab:orange")
    ax_control.set_title("Parsed future controls")
    ax_control.grid(alpha=0.3)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def run_prediction(args: argparse.Namespace) -> dict[str, object]:
    nusc = NuScenes(version="v1.0-mini", dataroot=str(args.dataroot), verbose=False)
    frames = scene_frames(nusc, args.scene)
    start = args.start_index
    obs = frames[start : start + OBS_STEPS]
    future = frames[start + OBS_STEPS : start + OBS_STEPS + FUT_STEPS]
    if len(obs) != OBS_STEPS or len(future) != FUT_STEPS:
        raise RuntimeError("Requested prediction window exceeds the scene")

    obs_xyz = np.stack([frame.ego_translation for frame in obs])
    gt_world = np.stack([frame.ego_translation[:2] for frame in future])
    history_speeds, history_curvatures = history_controls(obs_xyz)
    prompts = make_prompts(history_speeds, history_curvatures)
    reasoner = QwenReasoner(args.cache_dir)

    generation_started = time.perf_counter()
    answers = {
        "scene": reasoner.ask(obs[-1].image_path, prompts["scene"], 128),
        "objects": reasoner.ask(obs[-1].image_path, prompts["objects"], 128),
        "intent": reasoner.ask(obs[-1].image_path, prompts["intent"], 96),
    }
    answers["controls"] = reasoner.ask(
        obs[-1].image_path, planning_prompt(prompts, answers), 160
    )
    generation_seconds = time.perf_counter() - generation_started
    pred_speeds, pred_curvatures = parse_controls(answers["controls"])

    last_delta = obs_xyz[-1, :2] - obs_xyz[-2, :2]
    start_heading = math.atan2(last_delta[1], last_delta[0])
    pred_world = integrate_controls(
        pred_speeds, pred_curvatures, obs_xyz[-1, :2], start_heading
    )
    metrics = {
        "ade_1s_m": horizon_ade(pred_world, gt_world, 2),
        "ade_2s_m": horizon_ade(pred_world, gt_world, 4),
        "ade_3s_m": horizon_ade(pred_world, gt_world, 6),
        "ade_5s_m": horizon_ade(pred_world, gt_world, 10),
        "fde_5s_m": float(np.linalg.norm(pred_world[-1] - gt_world[-1])),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(obs[-1].image_path, args.output_dir / "input_cam_front.jpg")
    render_result(
        obs[-1].image_path,
        obs[-1],
        pred_world,
        gt_world,
        pred_speeds,
        pred_curvatures,
        args.output_dir / "prediction.png",
    )
    report = {
        "protocol": {
            "upstream_revision": UPSTREAM_REVISION,
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "dataset": "nuScenes v1.0-mini",
            "scene": args.scene,
            "start_index": start,
            "observation_steps": OBS_STEPS,
            "future_steps": FUT_STEPS,
            "dt_seconds": DT_SECONDS,
            "input_modality": "current CAM_FRONT image + 10 historical ego controls",
            "decoding": "greedy",
        },
        "tokens": {
            "observation": [frame.sample_token for frame in obs],
            "future": [frame.sample_token for frame in future],
            "timestamps_us": [frame.timestamp_us for frame in obs + future],
        },
        "history": {
            "speed_mps": history_speeds.tolist(),
            "curvature_per_m": history_curvatures.tolist(),
        },
        "reasoning": answers,
        "prediction": {
            "speed_mps": pred_speeds.tolist(),
            "curvature_per_m": pred_curvatures.tolist(),
            "trajectory_global_xy_m": pred_world.tolist(),
        },
        "ground_truth": {"trajectory_global_xy_m": gt_world.tolist()},
        "metrics": metrics,
        "timing": {
            "model_load_seconds": reasoner.load_seconds,
            "four_generations_seconds": generation_seconds,
        },
        "runtime": {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
        },
    }
    (args.output_dir / "prediction.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataroot", type=Path, default=root / "data" / "nuscenes")
    parser.add_argument("--cache-dir", type=Path, default=root / "artifacts" / "huggingface")
    parser.add_argument("--scene", default="scene-0103")
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=root / "outputs" / "sample")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for the pinned BF16 model")
    report = run_prediction(args)
    print(json.dumps(report["metrics"], indent=2))
    print(f"PASS: OpenEMMA sample written to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
