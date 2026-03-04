from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import requests


IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark /detect/image confidence on real+fake validation images")
    parser.add_argument("--url", default="http://127.0.0.1:5000/detect/image", help="Detection endpoint URL")
    parser.add_argument(
        "--root",
        default="datasets/image_val",
        help="Dataset root containing real/ and fake/ subfolders (relative to backend/)",
    )
    parser.add_argument("--per-class", type=int, default=20, help="Number of real and fake images to sample")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for deterministic sampling")
    parser.add_argument("--timeout", type=int, default=30, help="Request timeout in seconds")
    parser.add_argument("--retries", type=int, default=2, help="Retries per image when request times out")
    parser.add_argument("--retry-delay", type=float, default=0.5, help="Delay between retries in seconds")
    return parser.parse_args()


def _list_images(folder: Path) -> list[Path]:
    return [path for path in folder.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS]


def _load_sample_paths(root: Path, per_class: int, seed: int) -> tuple[list[Path], list[Path]]:
    real_paths = _list_images(root / "real")
    fake_paths = _list_images(root / "fake")

    random.seed(seed)
    random.shuffle(real_paths)
    random.shuffle(fake_paths)
    return real_paths[:per_class], fake_paths[:per_class]


def _normalize_prediction(value: str | None) -> str:
    return str(value or "").strip().lower()


def main() -> None:
    args = parse_args()

    backend_dir = Path(__file__).resolve().parents[1]
    dataset_root = (backend_dir / args.root).resolve()

    sample_real, sample_fake = _load_sample_paths(dataset_root, args.per_class, args.seed)
    if not sample_real or not sample_fake:
        raise RuntimeError(f"No images found under {dataset_root}/real and {dataset_root}/fake")

    rows: list[dict] = []
    errors = 0

    for true_label, paths in (("real", sample_real), ("fake", sample_fake)):
        for image_path in paths:
            payload = None
            for attempt in range(args.retries + 1):
                try:
                    with image_path.open("rb") as file_handle:
                        response = requests.post(
                            args.url,
                            files={"file": (image_path.name, file_handle)},
                            timeout=args.timeout,
                        )
                    response.raise_for_status()
                    payload = response.json()
                    break
                except requests.exceptions.ReadTimeout:
                    if attempt < args.retries:
                        time.sleep(args.retry_delay)
                        continue
                    errors += 1
                except Exception:
                    errors += 1
                    break

            if payload is None:
                continue

            rows.append(
                {
                    "true": true_label,
                    "pred": _normalize_prediction(payload.get("prediction")),
                    "confidence": float(payload.get("confidence", 0.0)),
                }
            )

    confidences = [item["confidence"] for item in rows]
    if not confidences:
        raise RuntimeError("No successful predictions; all requests failed or timed out")
    confidences_sorted = sorted(confidences)

    summary = {
        "requested": args.per_class * 2,
        "total": len(rows),
        "errors": errors,
        "real_as_real": sum(1 for item in rows if item["true"] == "real" and item["pred"] == "real"),
        "real_as_fake": sum(1 for item in rows if item["true"] == "real" and item["pred"] == "fake"),
        "fake_as_fake": sum(1 for item in rows if item["true"] == "fake" and item["pred"] == "fake"),
        "fake_as_real": sum(1 for item in rows if item["true"] == "fake" and item["pred"] == "real"),
        "uncertain": sum(1 for item in rows if item["pred"] not in {"real", "fake"}),
        "avg_confidence": round(sum(confidences) / len(confidences), 2),
        "min_confidence": round(min(confidences), 2),
        "max_confidence": round(max(confidences), 2),
        "p90_confidence": round(confidences_sorted[int(0.9 * (len(confidences_sorted) - 1))], 2),
    }

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
