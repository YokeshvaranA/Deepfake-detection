"""Security and upload validation helpers."""

from pathlib import Path


ALLOWED_EXTENSIONS = {
    "image": {".jpg", ".jpeg", ".png", ".bmp", ".webp"},
    "video": {".mp4", ".avi", ".mov", ".mkv", ".webm"},
    "audio": {".wav", ".mp3", ".ogg", ".flac", ".m4a"},
}


def validate_file_extension(filename: str, media_type: str) -> bool:
    """Return True if file extension is allowed for the selected media type."""
    extension = Path(filename).suffix.lower()
    allowed = ALLOWED_EXTENSIONS.get(media_type, set())
    return extension in allowed
