"""Flask API for TruthGuard AI deepfake detection.

This module exposes REST endpoints for image/video/audio detection,
stores results in SQLite, and returns prediction metadata for the UI.
"""

from __future__ import annotations

import os
import json
import subprocess
import time
import uuid
from pathlib import Path

from flask import Flask, jsonify, request
from flask_cors import CORS
from werkzeug.utils import secure_filename

from utils.db import fetch_history, init_db, insert_log
from utils.detector import DeepfakeDetector
from utils.security import validate_file_extension


# -------------------------------
# App and global configuration
# -------------------------------
BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"

app = Flask(__name__, static_folder="static", static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50 MB upload limit
app.config["JSON_SORT_KEYS"] = False
CORS(app)

init_db(BASE_DIR / "truthguard.db")
detector = DeepfakeDetector(base_dir=BASE_DIR)


def _save_upload(file_storage, media_type: str) -> tuple[Path, str]:
    """Save an uploaded file securely under uploads/<media_type>/.

    Returns:
        Tuple of (saved_path, original_filename)
    """
    original_name = secure_filename(file_storage.filename or "uploaded_file")
    extension = Path(original_name).suffix.lower()
    unique_name = f"{uuid.uuid4().hex}{extension}"

    target_dir = UPLOAD_DIR / media_type
    target_dir.mkdir(parents=True, exist_ok=True)

    saved_path = target_dir / unique_name
    file_storage.save(saved_path)
    return saved_path, original_name


def _build_response(result: dict, processing_seconds: float) -> dict:
    """Build standard JSON payload for detection APIs."""
    probabilities = result.get("probabilities", {})

    java_summary = None
    real_probability = probabilities.get("Real")
    fake_probability = probabilities.get("Fake")
    is_uncertain = str(result.get("prediction", "")).lower() == "uncertain"
    if not is_uncertain and real_probability is not None and fake_probability is not None:
        try:
            java_summary = _run_java_summary(float(real_probability), float(fake_probability))
        except Exception:  # noqa: BLE001
            java_summary = None

    return {
        "prediction": result["prediction"],
        "confidence": round(float(result["confidence"]), 2),
        "processing_time": f"{processing_seconds:.2f}s",
        "probabilities": probabilities,
        "gradcam_url": result.get("gradcam_url"),
        "java_summary": java_summary,
        "details": result.get("details", {}),
    }


def _run_java_summary(real_probability: float, fake_probability: float) -> dict:
    """Compile and run Java summary utility, returning parsed JSON output."""
    project_root = BASE_DIR.parent
    java_service_dir = project_root / "java-service"
    source_file = java_service_dir / "src" / "com" / "truthguard" / "PredictionSummary.java"
    output_dir = java_service_dir / "out"

    if not source_file.exists():
        raise FileNotFoundError("Java source file not found")

    output_dir.mkdir(parents=True, exist_ok=True)

    javac_candidates = sorted(Path("C:/Program Files").glob("**/jdk-*/bin/javac.exe"))
    java_candidates = sorted(Path("C:/Program Files").glob("**/jdk-*/bin/java.exe"))

    javac_cmd = str(javac_candidates[-1]) if javac_candidates else "javac"
    java_cmd = str(java_candidates[-1]) if java_candidates else "java"

    compile_result = subprocess.run(
        [javac_cmd, "-d", str(output_dir), str(source_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    if compile_result.returncode != 0:
        raise RuntimeError(compile_result.stderr or compile_result.stdout or "Java compile failed")

    run_result = subprocess.run(
        [java_cmd, "-cp", str(output_dir), "com.truthguard.PredictionSummary", str(real_probability), str(fake_probability)],
        capture_output=True,
        text=True,
        check=False,
    )
    if run_result.returncode != 0:
        raise RuntimeError(run_result.stderr or run_result.stdout or "Java execution failed")

    raw_output = (run_result.stdout or "").strip()
    if not raw_output:
        raise RuntimeError("Java summary returned empty output")

    return json.loads(raw_output)


def _handle_detection(media_type: str):
    """Shared upload + validation + inference handler for all media routes."""
    if "file" not in request.files:
        return jsonify({"error": "Missing file field"}), 400

    uploaded_file = request.files["file"]
    if not uploaded_file.filename:
        return jsonify({"error": "No file selected"}), 400

    if not validate_file_extension(uploaded_file.filename, media_type):
        return jsonify({"error": f"Unsupported {media_type} file type"}), 400

    try:
        file_path, original_name = _save_upload(uploaded_file, media_type)

        start_time = time.perf_counter()
        if media_type == "image":
            result = detector.detect_image(file_path)
        elif media_type == "video":
            result = detector.detect_video(file_path)
        elif media_type == "audio":
            result = detector.detect_audio(file_path)
        else:
            return jsonify({"error": "Invalid media type"}), 400

        elapsed = time.perf_counter() - start_time
        payload = _build_response(result, elapsed)

        insert_log(
            media_type=media_type,
            filename=original_name,
            prediction=payload["prediction"],
            confidence=payload["confidence"],
            processing_time=payload["processing_time"],
            details=payload,
        )

        return jsonify(payload), 200
    except Exception as exc:  # noqa: BLE001
        return jsonify({"error": str(exc)}), 500


# -------------------------------
# API routes
# -------------------------------
@app.post("/detect/image")
def detect_image():
    return _handle_detection("image")


@app.post("/detect/video")
def detect_video():
    return _handle_detection("video")


@app.post("/detect/audio")
def detect_audio():
    return _handle_detection("audio")


@app.get("/history")
def history():
    rows = fetch_history(limit=int(request.args.get("limit", 100)))
    return jsonify(rows), 200


@app.get("/health")
def health():
    return jsonify({"status": "ok", "service": "TruthGuard AI"}), 200


@app.get("/java/health")
def java_health():
    """Report Java runtime availability for optional Java module integration."""
    try:
        jdk_candidates = sorted(Path("C:/Program Files").glob("**/jdk-*/bin/java.exe"))
        java_cmd = str(jdk_candidates[-1]) if jdk_candidates else "java"

        result = subprocess.run(
            [java_cmd, "-version"],
            capture_output=True,
            text=True,
            check=False,
        )
        version_output = (result.stderr or result.stdout or "").strip()
        if result.returncode != 0:
            return jsonify({"available": False, "error": version_output}), 200
        return jsonify({"available": True, "runtime": java_cmd, "version": version_output}), 200
    except Exception as exc:  # noqa: BLE001
        return jsonify({"available": False, "error": str(exc)}), 200


@app.post("/java/summary")
def java_summary():
    """Return Java-calculated verdict summary from real/fake probabilities."""
    body = request.get_json(silent=True) or {}

    try:
        real_probability = float(body.get("real_probability"))
        fake_probability = float(body.get("fake_probability"))
    except (TypeError, ValueError):
        return jsonify({"error": "real_probability and fake_probability must be numeric"}), 400

    try:
        summary = _run_java_summary(real_probability, fake_probability)
        return jsonify(summary), 200
    except Exception as exc:  # noqa: BLE001
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    host = os.getenv("FLASK_HOST", "0.0.0.0")
    port = int(os.getenv("FLASK_PORT", "5000"))
    debug_mode = os.getenv("FLASK_DEBUG", "0") == "1"
    app.run(host=host, port=port, debug=debug_mode)
