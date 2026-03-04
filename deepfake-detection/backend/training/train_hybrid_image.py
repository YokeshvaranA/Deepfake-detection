"""Train and evaluate a hybrid CNN+ViT image deepfake detector.

Expected dataset structure:
dataset/
  real/
    img1.jpg
    ...
  fake/
    img2.jpg
    ...

Outputs:
- backend/model/hybrid_cnn_vit_image_model.h5
- backend/model/thresholds.json
- backend/model/image_metrics.json
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from collections import Counter

import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from tensorflow.keras import Model
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.layers import (
    Add,
    Concatenate,
    Conv2D,
    Dense,
    Dropout,
    GlobalAveragePooling1D,
    GlobalAveragePooling2D,
    Input,
    Layer,
    LayerNormalization,
    MultiHeadAttention,
    RandomFlip,
    RandomRotation,
    RandomZoom,
    Reshape,
)


SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class SplitData:
    train_paths: list[str]
    train_labels: list[int]
    val_paths: list[str]
    val_labels: list[int]
    test_paths: list[str]
    test_labels: list[int]


class PatchPositionEmbedding(Layer):
    """Trainable positional embedding for patch token sequence."""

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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Hybrid CNN+ViT Image Detector")
    parser.add_argument("--dataset-dir", required=True, help="Path containing real/ and fake/ folders")
    parser.add_argument("--model-dir", default="../model", help="Directory to save model artifacts")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--img-size", type=int, default=160)
    parser.add_argument("--val-split", type=float, default=0.15)
    parser.add_argument("--test-split", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--finetune-epochs", type=int, default=1)
    parser.add_argument("--finetune-layers", type=int, default=20)
    parser.add_argument("--max-calibration-samples", type=int, default=200)
    parser.add_argument("--max-test-metric-samples", type=int, default=400)
    parser.add_argument("--fake-class-weight-multiplier", type=float, default=1.0)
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
        raise ValueError("Dataset is empty. Ensure real/ and fake/ contain image files.")
    if len(real_files) == 0 or len(fake_files) == 0:
        raise ValueError("Both real/ and fake/ folders must contain samples.")
    if len(real_files) < 5 or len(fake_files) < 5:
        raise ValueError("Need at least 5 images per class to train (real>=5 and fake>=5).")

    return paths, labels


def split_dataset(paths: list[str], labels: list[int], val_split: float, test_split: float, seed: int) -> SplitData:
    rng = np.random.default_rng(seed)
    indices = np.arange(len(paths))
    rng.shuffle(indices)

    shuffled_paths = [paths[index] for index in indices]
    shuffled_labels = [labels[index] for index in indices]

    n_total = len(shuffled_paths)
    n_test = int(n_total * test_split)
    n_val = int(n_total * val_split)
    n_train = n_total - n_val - n_test

    train_paths = shuffled_paths[:n_train]
    train_labels = shuffled_labels[:n_train]

    val_paths = shuffled_paths[n_train : n_train + n_val]
    val_labels = shuffled_labels[n_train : n_train + n_val]

    test_paths = shuffled_paths[n_train + n_val :]
    test_labels = shuffled_labels[n_train + n_val :]

    return SplitData(train_paths, train_labels, val_paths, val_labels, test_paths, test_labels)


def decode_image(path: tf.Tensor, label: tf.Tensor, img_size: int):
    image_bytes = tf.io.read_file(path)
    image = tf.image.decode_image(image_bytes, channels=3, expand_animations=False)
    image = tf.image.resize(image, (img_size, img_size))
    image = tf.cast(image, tf.float32) / 255.0
    return image, tf.cast(label, tf.float32)


def make_dataset(
    paths: list[str],
    labels: list[int],
    img_size: int,
    batch_size: int,
    training: bool,
    num_parallel_calls: int,
    prefetch_size: int,
) -> tf.data.Dataset:
    if not paths:
        raise ValueError("Dataset split is empty. Add more images or reduce val/test split.")

    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        dataset = dataset.shuffle(buffer_size=len(paths), reshuffle_each_iteration=True)
    map_parallel_calls = max(1, int(num_parallel_calls))
    dataset = dataset.map(
        lambda path, label: decode_image(path, label, img_size),
        num_parallel_calls=map_parallel_calls,
    )
    dataset = dataset.batch(batch_size)
    if prefetch_size > 0:
        dataset = dataset.prefetch(prefetch_size)
    return dataset


def build_vit_branch(input_tensor, prefix: str, input_size: int):
    patch_size = 16
    embed_dim = 128
    num_patches = (input_size // patch_size) * (input_size // patch_size)

    patches = Conv2D(
        filters=embed_dim,
        kernel_size=patch_size,
        strides=patch_size,
        padding="valid",
        name=f"{prefix}_vit_patch_proj",
    )(input_tensor)
    tokens = Reshape((num_patches, embed_dim), name=f"{prefix}_vit_tokens")(patches)
    tokens = PatchPositionEmbedding(num_patches, embed_dim, name=f"{prefix}_vit_pos_embed")(tokens)

    encoded = tokens
    for block_idx in range(2):
        norm_1 = LayerNormalization(epsilon=1e-6, name=f"{prefix}_vit_ln1_{block_idx}")(encoded)
        attention = MultiHeadAttention(
            num_heads=4,
            key_dim=32,
            dropout=0.1,
            name=f"{prefix}_vit_attention_{block_idx}",
        )(norm_1, norm_1)
        encoded = Add(name=f"{prefix}_vit_attn_skip_{block_idx}")([encoded, attention])

        norm_2 = LayerNormalization(epsilon=1e-6, name=f"{prefix}_vit_ln2_{block_idx}")(encoded)
        mlp = Dense(embed_dim * 2, activation="gelu", name=f"{prefix}_vit_mlp_dense1_{block_idx}")(norm_2)
        mlp = Dropout(0.1, name=f"{prefix}_vit_mlp_dropout_{block_idx}")(mlp)
        mlp = Dense(embed_dim, name=f"{prefix}_vit_mlp_dense2_{block_idx}")(mlp)
        encoded = Add(name=f"{prefix}_vit_mlp_skip_{block_idx}")([encoded, mlp])

    encoded = LayerNormalization(epsilon=1e-6, name=f"{prefix}_vit_out_norm")(encoded)
    return GlobalAveragePooling1D(name=f"{prefix}_vit_gap")(encoded)


def build_hybrid_model(input_size: int = 224) -> Model:
    input_tensor = Input(shape=(input_size, input_size, 3), name="image_input")

    augment = tf.keras.Sequential(
        [
            RandomFlip("horizontal"),
            RandomRotation(0.08),
            RandomZoom(0.1),
        ],
        name="augmentation",
    )
    augmented = augment(input_tensor)

    cnn_backbone = EfficientNetB0(include_top=False, weights="imagenet", input_tensor=augmented)
    cnn_backbone.trainable = False
    cnn_features = GlobalAveragePooling2D(name="image_cnn_gap")(cnn_backbone.output)
    cnn_features = Dense(256, activation="relu", name="image_cnn_features")(cnn_features)

    vit_features = build_vit_branch(augmented, prefix="image", input_size=input_size)
    vit_features = Dense(256, activation="relu", name="image_vit_features")(vit_features)

    fused = Concatenate(name="image_feature_fusion")([cnn_features, vit_features])
    fused = Dense(256, activation="relu", name="fusion_dense_1")(fused)
    fused = Dropout(0.3, name="fusion_dropout")(fused)
    output = Dense(1, activation="sigmoid", name="classifier")(fused)

    model = Model(inputs=input_tensor, outputs=output, name="hybrid_cnn_vit_image_model")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.AUC(name="auc"),
        ],
    )
    return model


def calibrate_threshold(labels: np.ndarray, probabilities: np.ndarray) -> tuple[float, float, float]:
    candidates = np.linspace(0.3, 0.7, 81)
    best_threshold = 0.5
    best_f1 = -1.0
    best_balanced_acc = -1.0

    for threshold in candidates:
        predictions = (probabilities >= threshold).astype(int)
        current_balanced_acc = balanced_accuracy_score(labels, predictions)
        current_f1 = f1_score(labels, predictions, zero_division=0)

        if (current_balanced_acc > best_balanced_acc) or (
            np.isclose(current_balanced_acc, best_balanced_acc) and current_f1 > best_f1
        ):
            best_balanced_acc = float(current_balanced_acc)
            best_f1 = float(current_f1)
            best_threshold = float(threshold)

    return best_threshold, best_f1, best_balanced_acc


def compute_class_weights(labels: list[int]) -> dict[int, float]:
    counter = Counter(labels)
    total = len(labels)
    num_classes = len(counter)
    if total == 0 or num_classes == 0:
        return {0: 1.0, 1: 1.0}

    weights: dict[int, float] = {}
    for class_id, count in counter.items():
        weights[int(class_id)] = float(total / (num_classes * max(count, 1)))
    return weights


def class_balanced_cap(paths: list[str], labels: list[int], max_samples: int) -> tuple[list[str], list[int]]:
    if max_samples <= 0 or len(paths) <= max_samples:
        return paths, labels

    max_per_class = max(1, max_samples // 2)
    selected_paths: list[str] = []
    selected_labels: list[int] = []
    class_counts = {0: 0, 1: 0}

    for path, label in zip(paths, labels):
        class_id = int(label)
        if class_id not in class_counts:
            continue
        if class_counts[class_id] >= max_per_class:
            continue
        selected_paths.append(path)
        selected_labels.append(class_id)
        class_counts[class_id] += 1
        if class_counts[0] >= max_per_class and class_counts[1] >= max_per_class:
            break

    if len(selected_paths) < min(len(paths), max_samples):
        for path, label in zip(paths, labels):
            if len(selected_paths) >= max_samples:
                break
            if path in selected_paths:
                continue
            selected_paths.append(path)
            selected_labels.append(int(label))

    return selected_paths, selected_labels


def enable_backbone_finetune(model: Model, unfreeze_last_layers: int = 20) -> None:
    def _is_backbone_layer(layer_name: str) -> bool:
        prefixes = ("stem_", "block", "top_", "rescaling", "normalization")
        return layer_name.startswith(prefixes)

    backbone_layers = [layer for layer in model.layers if _is_backbone_layer(layer.name)]
    if not backbone_layers:
        return

    for layer in backbone_layers:
        layer.trainable = False

    if unfreeze_last_layers <= 0:
        return

    for layer in backbone_layers[-unfreeze_last_layers:]:
        layer.trainable = True


def evaluate_metrics(labels: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict:
    predictions = (probabilities >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "threshold": float(threshold),
    }


def main() -> None:
    args = parse_args()
    dataset_dir = Path(args.dataset_dir).resolve()
    model_dir = Path(args.model_dir).resolve()
    model_dir.mkdir(parents=True, exist_ok=True)

    paths, labels = collect_paths(dataset_dir)
    split_data = split_dataset(paths, labels, args.val_split, args.test_split, args.seed)

    train_ds = make_dataset(
        split_data.train_paths,
        split_data.train_labels,
        args.img_size,
        args.batch_size,
        training=True,
        num_parallel_calls=args.num_parallel_calls,
        prefetch_size=args.prefetch_size,
    )
    val_ds = make_dataset(
        split_data.val_paths,
        split_data.val_labels,
        args.img_size,
        args.batch_size,
        training=False,
        num_parallel_calls=args.num_parallel_calls,
        prefetch_size=args.prefetch_size,
    )
    test_ds = make_dataset(
        split_data.test_paths,
        split_data.test_labels,
        args.img_size,
        args.batch_size,
        training=False,
        num_parallel_calls=args.num_parallel_calls,
        prefetch_size=args.prefetch_size,
    )

    model = build_hybrid_model(args.img_size)

    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2),
    ]

    class_weights = compute_class_weights(split_data.train_labels)
    class_weights[1] = class_weights.get(1, 1.0) * max(0.1, float(args.fake_class_weight_multiplier))

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
        class_weight=class_weights,
        verbose=1,
    )

    if args.finetune_epochs > 0:
        enable_backbone_finetune(model, unfreeze_last_layers=args.finetune_layers)
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=5e-5),
            loss="binary_crossentropy",
            metrics=[
                "accuracy",
                tf.keras.metrics.Precision(name="precision"),
                tf.keras.metrics.Recall(name="recall"),
                tf.keras.metrics.AUC(name="auc"),
            ],
        )
        model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=args.finetune_epochs,
            callbacks=callbacks,
            class_weight=class_weights,
            verbose=1,
        )

    pred_batch_size = max(1, args.batch_size // 2)
    val_limit = min(len(split_data.val_paths), max(1, args.max_calibration_samples))
    val_paths_for_cal, val_labels_for_cal = class_balanced_cap(
        split_data.val_paths,
        split_data.val_labels,
        val_limit,
    )
    val_ds_for_cal = make_dataset(
        val_paths_for_cal,
        val_labels_for_cal,
        args.img_size,
        pred_batch_size,
        training=False,
        num_parallel_calls=args.num_parallel_calls,
        prefetch_size=args.prefetch_size,
    )

    val_prob = model.predict(val_ds_for_cal, verbose=0).reshape(-1)
    val_labels = np.array(val_labels_for_cal)
    threshold, val_best_f1, val_best_balanced_accuracy = calibrate_threshold(val_labels, val_prob)

    test_limit = min(len(split_data.test_paths), max(1, args.max_test_metric_samples))
    test_paths_for_metrics, test_labels_for_metrics = class_balanced_cap(
        split_data.test_paths,
        split_data.test_labels,
        test_limit,
    )
    test_ds_for_metrics = make_dataset(
        test_paths_for_metrics,
        test_labels_for_metrics,
        args.img_size,
        pred_batch_size,
        training=False,
        num_parallel_calls=args.num_parallel_calls,
        prefetch_size=args.prefetch_size,
    )

    test_prob = model.predict(test_ds_for_metrics, verbose=0).reshape(-1)
    test_labels = np.array(test_labels_for_metrics)
    metrics = evaluate_metrics(test_labels, test_prob, threshold)
    metrics["val_best_f1"] = val_best_f1
    metrics["val_best_balanced_accuracy"] = val_best_balanced_accuracy
    metrics["train_samples"] = len(split_data.train_paths)
    metrics["val_samples"] = len(split_data.val_paths)
    metrics["test_samples"] = len(split_data.test_paths)
    metrics["class_weights"] = class_weights

    model.save(model_dir / "hybrid_cnn_vit_image_model.h5")

    thresholds_path = model_dir / "thresholds.json"
    thresholds = {"image": threshold, "video": 0.5, "audio": 0.5, "uncertainty_margin": 0.1}
    if thresholds_path.exists():
        try:
            thresholds = json.loads(thresholds_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            thresholds = {"image": 0.5, "video": 0.5, "audio": 0.5, "uncertainty_margin": 0.1}
    thresholds["image"] = threshold
    thresholds.setdefault("uncertainty_margin", 0.1)
    thresholds_path.write_text(json.dumps(thresholds, indent=2), encoding="utf-8")

    metrics_path = model_dir / "image_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("Training complete")
    print(f"Model saved: {model_dir / 'hybrid_cnn_vit_image_model.h5'}")
    print(f"Threshold saved: {thresholds_path}")
    print(f"Metrics saved: {metrics_path}")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
