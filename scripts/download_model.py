#!/usr/bin/env python3
"""Download the exact Qwen2-VL snapshot used by this study."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

from huggingface_hub import snapshot_download

from verify_setup import MODEL_ID, MODEL_REVISION, verify_model


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path, default=root / "artifacts" / "huggingface")
    args = parser.parse_args()
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    # Xet endpoints are often blocked by enterprise/local proxies. Standard HTTP
    # is resumable and proved reliable on the validation machine.
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    path = None
    last_error: Exception | None = None
    for attempt in range(1, 11):
        try:
            path = snapshot_download(
                MODEL_ID,
                revision=MODEL_REVISION,
                cache_dir=str(args.cache_dir),
                max_workers=2,
            )
            break
        except Exception as error:  # Network/proxy failures are resumable.
            last_error = error
            print(f"Attempt {attempt}/10 interrupted: {type(error).__name__}: {error}")
            if attempt < 10:
                time.sleep(min(5 * attempt, 30))
    if path is None:
        raise RuntimeError("Model download did not complete after 10 attempts") from last_error
    report = verify_model(args.cache_dir)
    print(f"snapshot={path}")
    print(f"weight_bytes={report['weight_bytes']}")
    print("PASS: pinned Qwen2-VL-7B snapshot is complete")


if __name__ == "__main__":
    main()
