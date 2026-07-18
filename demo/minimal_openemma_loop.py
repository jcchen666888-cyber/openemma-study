#!/usr/bin/env python3
"""Transparent OpenEMMA planning demo with mathematical self-tests."""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

import matplotlib
import numpy as np


DT = 0.5


def integrate(speed: np.ndarray, curvature: np.ndarray) -> np.ndarray:
    state = np.zeros(3, dtype=float)  # x, y, heading
    points = []
    for velocity, kappa in zip(speed, curvature):
        middle_heading = state[2] + 0.5 * velocity * kappa * DT
        state[0] += velocity * math.cos(middle_heading) * DT
        state[1] += velocity * math.sin(middle_heading) * DT
        state[2] += velocity * kappa * DT
        points.append(state.copy())
    return np.asarray(points)


def parse_pairs(text: str, count: int = 10) -> np.ndarray:
    pairs = re.findall(
        r"\[\s*([-+]?\d+(?:\.\d+)?)\s*,\s*([-+]?\d+(?:\.\d+)?)\s*\]",
        text,
    )
    if len(pairs) < count:
        raise ValueError(f"Need {count} control pairs")
    return np.asarray([(float(v), float(k) / 100.0) for v, k in pairs[:count]])


def ade(prediction: np.ndarray, target: np.ndarray) -> float:
    return float(np.linalg.norm(prediction[:, :2] - target[:, :2], axis=1).mean())


def run_self_tests() -> None:
    straight = integrate(np.full(4, 2.0), np.zeros(4))
    assert np.allclose(straight[:, 0], [1, 2, 3, 4])
    assert np.allclose(straight[:, 1], 0)

    stopped = integrate(np.zeros(4), np.full(4, 0.2))
    assert np.allclose(stopped, 0)

    turn = integrate(np.full(10, 2.0), np.full(10, 0.1))
    assert turn[-1, 1] > 0 and np.isclose(turn[-1, 2], 1.0)

    parsed = parse_pairs(", ".join(f"[{i + 1}, {i}]" for i in range(10)))
    assert parsed.shape == (10, 2) and np.isclose(parsed[-1, 1], 0.09)

    assert np.isclose(ade(straight, straight), 0.0)
    print("PASS: 5/5 mathematical and closed-loop self-tests")


def make_demo(output: Path) -> None:
    history_speed = np.array([4.8, 4.9, 5.0, 5.0, 4.9, 4.7, 4.4, 4.1, 3.8, 3.6])
    history_kappa = np.array([0.0, 0.0, 0.002, 0.004, 0.006, 0.01, 0.016, 0.022, 0.026, 0.03])
    future_speed = np.array([3.5, 3.4, 3.3, 3.2, 3.1, 3.0, 3.0, 3.1, 3.2, 3.2])
    future_kappa = np.array([0.032, 0.035, 0.038, 0.04, 0.04, 0.038, 0.034, 0.028, 0.02, 0.012])
    future = integrate(future_speed, future_kappa)

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig = plt.figure(figsize=(14, 8), constrained_layout=True)
    grid = fig.add_gridspec(2, 3)
    ax_flow = fig.add_subplot(grid[:, 0])
    ax_flow.axis("off")
    boxes = [
        "Front camera\n+ history",
        "VLM reasoning\nscene / objects / intent",
        "Future controls\nspeed + curvature",
        "Kinematic integration\ntrajectory",
    ]
    for index, label in enumerate(boxes):
        y = 0.88 - index * 0.23
        ax_flow.text(
            0.5,
            y,
            label,
            ha="center",
            va="center",
            fontsize=12,
            bbox=dict(boxstyle="round,pad=0.6", facecolor="#e9f2ff", edgecolor="#376a9e"),
        )
        if index < len(boxes) - 1:
            ax_flow.annotate("", xy=(0.5, y - 0.16), xytext=(0.5, y - 0.07), arrowprops=dict(arrowstyle="->"))
    ax_flow.set_title("Minimal OpenEMMA loop")

    times = DT * np.arange(-9, 11)
    ax_speed = fig.add_subplot(grid[0, 1:])
    ax_speed.plot(times[:10], history_speed, "o-", label="history")
    ax_speed.plot(times[10:], future_speed, "o-", label="VLM prediction")
    ax_speed.axvline(0, color="black", alpha=0.3)
    ax_speed.set(xlabel="time (s)", ylabel="speed (m/s)", title="Interpretable control: speed")
    ax_speed.grid(alpha=0.3)
    ax_speed.legend()

    ax_path = fig.add_subplot(grid[1, 1])
    ax_path.plot(future[:, 0], future[:, 1], "o-", color="tab:red")
    ax_path.set_aspect("equal", adjustable="datalim")
    ax_path.set(xlabel="x (m)", ylabel="y (m)", title="Integrated future path")
    ax_path.grid(alpha=0.3)

    ax_text = fig.add_subplot(grid[1, 2])
    ax_text.axis("off")
    ax_text.text(
        0,
        0.9,
        "Synthetic rationale\n\n"
        "Scene: curved urban lane\n"
        "Critical object: slower lead car\n"
        "Intent: decelerate, follow left bend\n\n"
        f"Final heading: {future[-1, 2]:.3f} rad\n"
        f"Final displacement: {np.linalg.norm(future[-1, :2]):.2f} m",
        va="top",
        fontsize=11,
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#fff4df", edgecolor="#b27716"),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)
    plt.close(fig)
    print(f"Wrote {output.resolve()}")


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=root / "demo" / "minimal_openemma_loop.png")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        run_self_tests()
    make_demo(args.output)


if __name__ == "__main__":
    main()

