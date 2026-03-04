from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import requests


VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".aac", ".ogg"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark video/audio endpoint confidence")
    parser.add_argument("--base-url", default="http://127.0.0.1:5001", help="Backend base URL")
    parser.add_argument("--video-dir", default="uploads/video", help="Video sample directory")
    parser.add_argument("--audio-dir", default="uploads/audio", help="Audio sample directory")
    parser.add_argument("--audio-extra-dir", default="uploads/samples", help="Extra audio sample directory")
    parser.add_argument("--video-max", type=int, default=50, help="Max number of video files to test")
    parser.add_argument("--audio-max", type=int, default=50, help="Max number of audio files to test")
    parser.add_argument("--timeout", type=int, default=120, help="Request timeout in seconds")
    parser.add_argument("--retries", type=int, default=2, help="Retries per file")
    parser.add_argument("--retry-delay", type=float, default=0.75, help="Delay between retries")
    return parser.parse_args()


def _collect_files(folder: Path, extensions: set[str], max_files: int) -> list[Path]:
    if not folder.exists():
        return []
    paths = [p for p in sorted(folder.iterdir()) if p.is_file() and p.suffix.lower() in extensions]
    return paths[:max_files]


def _call_endpoint(url: str, file_path: Path, timeout: int, retries: int, retry_delay: float) -> tuple[str, float, str]:
    for attempt in range(retries + 1):
        try:
            with file_path.open("rb") as fh:
                resp = requests.post(url, files={"file": (file_path.name, fh)}, timeout=timeout)
            if resp.status_code != 200:
                return "error", 0.0, f"http_{resp.status_code}"
            payload = resp.json()
            return str(payload.get("prediction", "")).strip().lower(), float(payload.get("confidence", 0.0)), ""
        except requests.exceptions.ReadTimeout:
            if attempt < retries:
                time.sleep(retry_delay)
                continue
            return "error", 0.0, "read_timeout"
        except Exception as exc:  # noqa: BLE001
            return "error", 0.0, str(exc)
    return "error", 0.0, "unknown"


def _summarize(rows: list[tuple[str, float, str]]) -> dict:
    confidences = [conf for _, conf, _ in rows]
    if not rows:
        return {
            "count": 0,
            "errors": 0,
            "avg_confidence": 0.0,
            "min_confidence": 0.0,
            "max_confidence": 0.0,
            "p90_confidence": 0.0,
            "pred_counts": {"real": 0, "fake": 0, "uncertain": 0, "error": 0},
            "sample_errors": [],
        }

    sorted_conf = sorted(confidences)
    return {
        "count": len(rows),
        "errors": sum(1 for pred, _, _ in rows if pred == "error"),
        "avg_confidence": round(sum(confidences) / len(confidences), 2),
        "min_confidence": round(min(confidences), 2),
        "max_confidence": round(max(confidences), 2),
        "p90_confidence": round(sorted_conf[int(0.9 * (len(sorted_conf) - 1))], 2),
        "pred_counts": {
            "real": sum(1 for pred, _, _ in rows if pred == "real"),
            "fake": sum(1 for pred, _, _ in rows if pred == "fake"),
            "uncertain": sum(1 for pred, _, _ in rows if pred == "uncertain"),
            "error": sum(1 for pred, _, _ in rows if pred == "error"),
        },
        "sample_errors": [err for pred, _, err in rows if pred == "error"][:3],
    }


def main() -> None:
    args = parse_args()
    backend_dir = Path(__file__).resolve().parents[1]

    video_paths = _collect_files((backend_dir / args.video_dir).resolve(), VIDEO_EXTENSIONS, args.video_max)

    audio_paths = _collect_files((backend_dir / args.audio_dir).resolve(), AUDIO_EXTENSIONS, args.audio_max)
    extra_audio_paths = _collect_files((backend_dir / args.audio_extra_dir).resolve(), AUDIO_EXTENSIONS, args.audio_max)
    seen = set(audio_paths)
    for path in extra_audio_paths:
        if path not in seen and len(audio_paths) < args.audio_max:
            audio_paths.append(path)
            seen.add(path)

    video_rows = [
        _call_endpoint(
            f"{args.base_url}/detect/video",
            file_path,
            args.timeout,
            args.retries,
            args.retry_delay,
        )
        for file_path in video_paths
    ]

    audio_rows = [
        _call_endpoint(
            f"{args.base_url}/detect/audio",
            file_path,
            args.timeout,
            args.retries,
            args.retry_delay,
        )
        for file_path in audio_paths
    ]

    output = {
        "video": _summarize(video_rows),
        "audio": _summarize(audio_rows),
    }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
