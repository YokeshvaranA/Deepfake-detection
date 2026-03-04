"""Evaluate trained hybrid image model on a labeled dataset split.

Expected dataset structure:
dataset/
  real/
  fake/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from tensorflow.keras.layers import Layer


SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class PatchPositionEmbedding(Layer):
    """Trainable positional embedding used by the ViT branch."""

    def __init__(self, num_patches: int, embed_dim: int, **kwargs):
        super().__init__(**kwargs)
        self.num_patches = num_patches
        self.embed_dim = embed_dim

    def build(self, input_shape):
        self.position_embeddings = self.add_weight(
            name="position_embeddings",
            shape=(1, self.num_patches, self.embed_dim),
            initializer="random_normal",
            trainable=True,
        )
        super().build(input_shape)

    def call(self, inputs):
        return inputs + self.position_embeddings

    def get_config(self):
        config = super().get_config()
        config.update({"num_patches": self.num_patches, "embed_dim": self.embed_dim})
        return config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate hybrid image model")
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--model-path", default="../model/hybrid_cnn_vit_image_model.h5")
    parser.add_argument("--thresholds-path", default="../model/thresholds.json")
    parser.add_argument("--output", default="../model/image_eval_report.json")
    parser.add_argument("--img-size", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-samples", type=int, default=500)
    parser.add_argument("--num-parallel-calls", type=int, default=1)
    parser.add_argument("--prefetch-size", type=int, default=1)
    return parser.parse_args()


def collect_paths(dataset_dir: Path) -> tuple[list[str], list[int]]:
    real_files = sorted(
        [
            str(path)
            for path in (dataset_dir / "real").glob("**/*")
            if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
        ]
    )
    fake_files = sorted(
        [
            str(path)
            for path in (dataset_dir / "fake").glob("**/*")
            if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
        ]
    )
    paths = real_files + fake_files
    labels = [0] * len(real_files) + [1] * len(fake_files)
    if not paths:
        raise ValueError("No files found in dataset")
    return paths, labels


def apply_balanced_cap(paths: list[str], labels: list[int], max_samples: int) -> tuple[list[str], list[int]]:
    if max_samples <= 0 or len(paths) <= max_samples:
        return paths, labels

    real_items = [path for path, label in zip(paths, labels) if label == 0]
    fake_items = [path for path, label in zip(paths, labels) if label == 1]

    per_class = max_samples // 2
    selected_real = real_items[:per_class]
    selected_fake = fake_items[:per_class]

    remaining = max_samples - (len(selected_real) + len(selected_fake))
    if remaining > 0:
        real_remaining = real_items[len(selected_real) :]
        fake_remaining = fake_items[len(selected_fake) :]
        extra = real_remaining[:remaining]
        if len(extra) < remaining:
            extra += fake_remaining[: remaining - len(extra)]
        selected_paths = selected_real + selected_fake + extra
    else:
        selected_paths = selected_real + selected_fake

    selected_labels = [0 if path in set(selected_real) else 1 for path in selected_paths]
    return selected_paths, selected_labels


def make_dataset(
    paths: list[str],
    labels: list[int],
    img_size: int,
    batch_size: int,
    num_parallel_calls: int,
    prefetch_size: int,
) -> tf.data.Dataset:
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))

    def _decode(path, label):
        image = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
        image = tf.image.resize(image, (img_size, img_size))
        image = tf.cast(image, tf.float32) / 255.0
        return image, tf.cast(label, tf.float32)

    map_parallel_calls = max(1, int(num_parallel_calls))
    ds = ds.map(_decode, num_parallel_calls=map_parallel_calls).batch(batch_size)
    if prefetch_size > 0:
        ds = ds.prefetch(prefetch_size)
    return ds


def main() -> None:
    args = parse_args()
    dataset_dir = Path(args.dataset_dir).resolve()
    model_path = Path(args.model_path).resolve()
    thresholds_path = Path(args.thresholds_path).resolve()
    output_path = Path(args.output).resolve()

    paths, labels = collect_paths(dataset_dir)
    if args.max_samples > 0:
        paths, labels = apply_balanced_cap(paths, labels, args.max_samples)
    labels_np = np.array(labels)

    threshold = 0.5
    if thresholds_path.exists():
        try:
            threshold = float(json.loads(thresholds_path.read_text(encoding="utf-8")).get("image", 0.5))
        except Exception:  # noqa: BLE001
            threshold = 0.5

    model = tf.keras.models.load_model(
        model_path,
        compile=False,
        custom_objects={"PatchPositionEmbedding": PatchPositionEmbedding},
    )
    ds = make_dataset(
        paths,
        labels,
        args.img_size,
        args.batch_size,
        args.num_parallel_calls,
        args.prefetch_size,
    )
    probs = model.predict(ds, verbose=0).reshape(-1)
    preds = (probs >= threshold).astype(int)

    matrix = confusion_matrix(labels_np, preds).tolist()
    report = {
        "samples": len(paths),
        "threshold": threshold,
        "accuracy": float(accuracy_score(labels_np, preds)),
        "precision": float(precision_score(labels_np, preds, zero_division=0)),
        "recall": float(recall_score(labels_np, preds, zero_division=0)),
        "f1": float(f1_score(labels_np, preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels_np, probs)),
        "confusion_matrix": matrix,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
