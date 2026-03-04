"""Preprocessing utilities for image, video, and audio deepfake analysis."""

from __future__ import annotations

from pathlib import Path

import cv2
import librosa
import numpy as np

try:
    from mtcnn import MTCNN

    MTCNN_AVAILABLE = True
except Exception:  # noqa: BLE001
    MTCNN_AVAILABLE = False
    MTCNN = None


_FACE_DETECTOR = None


def _get_face_detector():
    """Lazy-load MTCNN detector to avoid startup overhead when unused."""
    global _FACE_DETECTOR
    if _FACE_DETECTOR is None and MTCNN_AVAILABLE:
        _FACE_DETECTOR = MTCNN()
    return _FACE_DETECTOR


def _crop_detected_face(frame_rgb: np.ndarray) -> np.ndarray | None:
    """Detect and crop the largest face from an RGB frame.

    Returns:
        Cropped face image or None if no face is detected.
    """
    detector = _get_face_detector()
    if detector is None:
        return None

    detections = detector.detect_faces(frame_rgb)
    if not detections:
        return None

    # Choose the largest face bounding box.
    best = max(detections, key=lambda item: item["box"][2] * item["box"][3])
    x, y, width, height = best["box"]

    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(frame_rgb.shape[1], x + max(1, width))
    y2 = min(frame_rgb.shape[0], y + max(1, height))

    if x2 <= x1 or y2 <= y1:
        return None

    return frame_rgb[y1:y2, x1:x2]


def preprocess_image(image_path: Path, target_size: tuple[int, int] = (224, 224)) -> np.ndarray:
    """Load an image and resize to model-ready tensor of shape (1, 224, 224, 3)."""
    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        raise ValueError("Could not read image file")
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image_resized = cv2.resize(image_rgb, target_size)
    image_float = image_resized.astype("float32") / 255.0
    return np.expand_dims(image_float, axis=0)


def extract_video_frames(
    video_path: Path,
    target_size: tuple[int, int] = (224, 224),
    max_frames: int = 24,
    detect_faces: bool = True,
    return_metadata: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict]:
    """Extract evenly sampled RGB frames from a video for temporal analysis.

    Returns:
        ndarray of shape (num_frames, 224, 224, 3)
    """
    capture = cv2.VideoCapture(str(video_path))
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        capture.release()
        raise ValueError("Could not read video frames")

    sample_count = min(max_frames, total_frames)
    indices = np.linspace(0, total_frames - 1, sample_count, dtype=int)
    frames = []
    faces_detected = 0

    current_index = 0
    next_target = 0
    while capture.isOpened() and next_target < len(indices):
        ret, frame = capture.read()
        if not ret:
            break

        if current_index == indices[next_target]:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            processed_frame = frame_rgb
            if detect_faces:
                cropped_face = _crop_detected_face(frame_rgb)
                if cropped_face is not None:
                    processed_frame = cropped_face
                    faces_detected += 1

            frame_resized = cv2.resize(processed_frame, target_size)
            frames.append(frame_resized.astype("float32") / 255.0)
            next_target += 1

        current_index += 1

    capture.release()

    if not frames:
        raise ValueError("No valid frames extracted from video")

    frame_array = np.array(frames, dtype="float32")

    if return_metadata:
        metadata = {
            "faces_detected": faces_detected,
            "mtcnn_enabled": bool(detect_faces and MTCNN_AVAILABLE),
            "frames_sampled": int(frame_array.shape[0]),
        }
        return frame_array, metadata

    return frame_array


def audio_to_spectrogram(
    audio_path: Path,
    sr: int = 22050,
    n_mels: int = 128,
    max_frames: int = 224,
) -> np.ndarray:
    """Convert audio waveform into mel-spectrogram image for CNN input.

    Returns:
        ndarray shape (1, 224, 224, 3)
    """
    signal, sample_rate = librosa.load(str(audio_path), sr=sr, mono=True)
    mel_spec = librosa.feature.melspectrogram(y=signal, sr=sample_rate, n_mels=n_mels)
    mel_db = librosa.power_to_db(mel_spec, ref=np.max)

    # Normalize to [0, 1]
    mel_norm = (mel_db - mel_db.min()) / (mel_db.max() - mel_db.min() + 1e-8)

    # Resize to fixed model input dimensions.
    mel_resized = cv2.resize(mel_norm, (224, 224))
    mel_three_channel = np.stack([mel_resized, mel_resized, mel_resized], axis=-1)

    return np.expand_dims(mel_three_channel.astype("float32"), axis=0)
