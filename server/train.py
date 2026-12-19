#!/usr/bin/env python3
"""
Transfer Learning Model Training Script for Wildlife Farm Protection.
Classes:
  0: leopard
  1: wild_boar
  2: monkey
  3: elephant
  4: empty

Architecture: MobileNetV2 with frozen ImageNet weights and custom classification head.
Outputs:
  - server/models/wildlife_model.keras
  - server/labels.txt
  - server/models/training_history.png & .json
  - server/models/confusion_matrix.png & .json
  - server/models/evaluation_metrics.json
"""

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless/server use
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "dataset"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = ["leopard", "wild_boar", "monkey", "elephant", "empty"]
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
SEED = 42
EPOCHS = 10


def load_split(split, shuffle):
    directory = DATASET_DIR / split
    if not directory.is_dir():
        raise FileNotFoundError(f"Missing dataset split: {directory}")
    for name in CLASS_NAMES:
        cls_dir = directory / name
        if not cls_dir.is_dir():
            raise FileNotFoundError(f"Missing class folder: {cls_dir}")
        img_count = len(list(cls_dir.glob("*.jpg")) + list(cls_dir.glob("*.jpeg")) + list(cls_dir.glob("*.png")))
        print(f"  [{split}] class '{name}': {img_count} images")

    return tf.keras.utils.image_dataset_from_directory(
        directory,
        class_names=CLASS_NAMES,
        label_mode="categorical",
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        seed=SEED
    )


def compute_metrics(y_true_indices, y_pred_indices, class_names):
    n_classes = len(class_names)
    matrix = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true_indices, y_pred_indices):
        matrix[t, p] += 1

    per_class = {}
    total_correct = int(np.trace(matrix))
    total_samples = int(np.sum(matrix))
    accuracy = float(total_correct / total_samples) if total_samples > 0 else 0.0

    for i, name in enumerate(class_names):
        tp = int(matrix[i, i])
        fp = int(np.sum(matrix[:, i]) - tp)
        fn = int(np.sum(matrix[i, :]) - tp)
        support = int(np.sum(matrix[i, :]))

        precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float(2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        per_class[name] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1, 4),
            "support": support
        }

    macro_precision = float(np.mean([v["precision"] for v in per_class.values()]))
    macro_recall = float(np.mean([v["recall"] for v in per_class.values()]))
    macro_f1 = float(np.mean([v["f1_score"] for v in per_class.values()]))

    return {
        "accuracy": round(accuracy, 4),
        "macro_precision": round(macro_precision, 4),
        "macro_recall": round(macro_recall, 4),
        "macro_f1": round(macro_f1, 4),
        "total_test_samples": total_samples,
        "per_class": per_class,
        "confusion_matrix": matrix.tolist()
    }


def plot_confusion_matrix(matrix, class_names, out_path):
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(matrix, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        title="Wildlife Classification Confusion Matrix",
        ylabel="True Label",
        xlabel="Predicted Label"
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = np.max(matrix) / 2.0
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            ax.text(
                j, i, format(matrix[i][j], 'd'),
                ha="center", va="center",
                color="white" if matrix[i][j] > thresh else "black",
                fontweight="bold"
            )
    fig.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"Saved confusion matrix plot: {out_path}")


def plot_history(history_dict, out_path):
    epochs_range = range(1, len(history_dict["loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    # Accuracy
    ax1.plot(epochs_range, history_dict.get("accuracy", []), "b-o", label="Training Accuracy")
    if "val_accuracy" in history_dict:
        ax1.plot(epochs_range, history_dict["val_accuracy"], "g-s", label="Validation Accuracy")
    ax1.set_title("Training and Validation Accuracy")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(loc="lower right")

    # Loss
    ax2.plot(epochs_range, history_dict.get("loss", []), "b-o", label="Training Loss")
    if "val_loss" in history_dict:
        ax2.plot(epochs_range, history_dict["val_loss"], "r-s", label="Validation Loss")
    ax2.set_title("Training and Validation Loss")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(loc="upper right")

    fig.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"Saved training history plot: {out_path}")


def main():
    print("==================================================")
    print("Wildlife Classifier — MobileNetV2 Training")
    print("Classes:", CLASS_NAMES)
    print("==================================================")

    print("\n1. Verifying and loading dataset splits...")
    train_ds = load_split("train", shuffle=True)
    val_ds = load_split("val", shuffle=False)
    test_ds = load_split("test", shuffle=False)

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(autotune)
    val_ds = val_ds.prefetch(autotune)
    test_ds = test_ds.prefetch(autotune)

    print("\n2. Building MobileNetV2 model architecture...")
    augmentation = tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.08),
        layers.RandomZoom(0.10),
    ], name="data_augmentation")

    inputs = tf.keras.Input(shape=(224, 224, 3), name="input_image")
    x = augmentation(inputs)
    # Scale from [0, 255] to [-1, 1] for MobileNetV2
    x = layers.Rescaling(scale=1.0 / 127.5, offset=-1.0, name="mobilenet_preprocess")(x)

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights="imagenet",
        pooling="avg"
    )
    base_model.trainable = False

    x = base_model(x, training=False)
    x = layers.Dropout(0.25, name="top_dropout")(x)
    outputs = layers.Dense(len(CLASS_NAMES), activation="softmax", name="class_probabilities")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="wildlife_mobilenetv2")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
            verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(MODEL_DIR / "best_model.keras"),
            monitor="val_loss",
            save_best_only=True,
            verbose=1
        )
    ]

    print("\n3. Training model...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks
    )

    # Save training history
    history_dict = {k: [float(x) for x in v] for k, v in history.history.items()}
    with open(MODEL_DIR / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(history_dict, f, indent=2)
    plot_history(history_dict, MODEL_DIR / "training_history.png")

    best_checkpoint = MODEL_DIR / "best_model.keras"
    if best_checkpoint.exists():
        print(f"Loading best checkpoint from {best_checkpoint}...")
        model = tf.keras.models.load_model(best_checkpoint)

    print("\n4. Evaluating on held-out test split...")
    test_eval = model.evaluate(test_ds, return_dict=True)
    print("Test loss and accuracy:", test_eval)

    # Compute per-class predictions and metrics
    all_true = []
    all_pred = []
    for images, labels_batch in test_ds:
        preds = model.predict(images, verbose=0)
        all_true.extend(np.argmax(labels_batch.numpy(), axis=1))
        all_pred.extend(np.argmax(preds, axis=1))

    metrics_result = compute_metrics(all_true, all_pred, CLASS_NAMES)
    print("\nTest Metrics Report:")
    print(json.dumps(metrics_result, indent=2))

    with open(MODEL_DIR / "evaluation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_result, f, indent=2)

    plot_confusion_matrix(metrics_result["confusion_matrix"], CLASS_NAMES, MODEL_DIR / "confusion_matrix.png")

    # Save final model & labels
    final_model_path = MODEL_DIR / "wildlife_model.keras"
    model.save(final_model_path)
    print(f"\nFinal model saved to: {final_model_path}")

    labels_file = ROOT / "labels.txt"
    labels_file.write_text("\n".join(CLASS_NAMES) + "\n", encoding="utf-8")
    print(f"Class labels saved to: {labels_file}")
    print("\nPhase 1 training and evaluation complete successfully!")


if __name__ == "__main__":
    main()
