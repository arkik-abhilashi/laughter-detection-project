r"""
Final result-generation script for the completed MediaPipe + FER emotion project.

Run from Anaconda Prompt:
    conda activate vision_env
    cd "C:\Users\arkik\OneDrive\Desktop\Laughter Detection Project\src"
    python generate_results.py

Outputs are saved to:
    results/research_graphs/
"""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


BASE_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = BASE_DIR / "dataset"
MODEL_PATH = BASE_DIR / "models" / "emotion_model1.h5"
RESULTS_DIR = BASE_DIR / "results" / "research_graphs"

FER_LABELS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
IMG_SIZE = 48
BATCH_SIZE = 32

MEDIAPIPE_THRESHOLDS = {
    "Smile laugh min": 4.35,
    "Strong laugh min": 4.60,
    "Nervous smile min": 3.65,
    "Eye squint max": 0.23,
    "Hard squint max": 0.18,
    "Raised eye min": 0.32,
    "Brow raise min": 1.30,
}


def ensure_results_dir() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def save_figure(filename: str) -> None:
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close()


def count_images(split: str) -> dict[str, int]:
    split_dir = DATASET_DIR / split
    counts = {}

    for label in FER_LABELS:
        class_dir = split_dir / label
        if not class_dir.exists():
            counts[label] = 0
            continue

        counts[label] = sum(
            1
            for file_path in class_dir.rglob("*")
            if file_path.is_file() and file_path.suffix.lower() in IMAGE_EXTENSIONS
        )

    return counts


def save_dataset_distribution_csv(train_counts: dict[str, int], test_counts: dict[str, int]) -> None:
    with (RESULTS_DIR / "dataset_distribution.csv").open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["class", "train", "test", "total"])

        for label in FER_LABELS:
            train = train_counts[label]
            test = test_counts[label]
            writer.writerow([label, train, test, train + test])


def plot_dataset_distribution(train_counts: dict[str, int], test_counts: dict[str, int]) -> None:
    train_values = [train_counts[label] for label in FER_LABELS]
    test_values = [test_counts[label] for label in FER_LABELS]

    x = np.arange(len(FER_LABELS))
    width = 0.38

    plt.figure(figsize=(11, 6))
    plt.bar(x - width / 2, train_values, width, label="Train", color="#2F6B9A")
    plt.bar(x + width / 2, test_values, width, label="Test", color="#D9822B")
    plt.title("FER-2013 Dataset Distribution by Split", pad=14)
    plt.xlabel("Emotion Class")
    plt.ylabel("Number of Images")
    plt.xticks(x, FER_LABELS, rotation=20, ha="right")
    plt.ylim(0, max(train_values + test_values) * 1.18)
    plt.legend()
    plt.grid(axis="y", alpha=0.25)
    save_figure("dataset_distribution_by_split.png")


def plot_total_class_distribution(train_counts: dict[str, int], test_counts: dict[str, int]) -> None:
    totals = [train_counts[label] + test_counts[label] for label in FER_LABELS]
    dataset_total = sum(totals)
    max_count = max(totals)
    colors = ["#2F6B9A", "#C44E52", "#8172B3", "#55A868", "#4C72B0", "#D9822B", "#2F9C95"]

    plt.figure(figsize=(11, 6.5))
    bars = plt.bar(FER_LABELS, totals, color=colors, width=0.72)
    plt.title("FER-2013 Total Class Distribution", pad=16)
    plt.xlabel("Emotion Class")
    plt.ylabel("Number of Images")
    plt.xticks(rotation=20, ha="right")
    plt.ylim(0, max_count * 1.20)
    plt.grid(axis="y", alpha=0.25)

    for bar, count in zip(bars, totals):
        percentage = (count / dataset_total) * 100 if dataset_total else 0
        label = f"{count}\n{percentage:.1f}%"
        x_position = bar.get_x() + bar.get_width() / 2

        if count >= max_count * 0.92:
            y_position = count - (max_count * 0.055)
            text_color = "white"
            vertical_alignment = "top"
        else:
            y_position = count + (max_count * 0.025)
            text_color = "black"
            vertical_alignment = "bottom"

        plt.text(
            x_position,
            y_position,
            label,
            ha="center",
            va=vertical_alignment,
            fontsize=9,
            color=text_color,
            fontweight="bold",
        )

    save_figure("dataset_total_distribution.png")


def load_test_predictions():
    try:
        from tensorflow.keras.models import load_model
        from tensorflow.keras.preprocessing.image import ImageDataGenerator
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "TensorFlow/Keras is required for model evaluation. Run this inside vision_env."
        ) from exc

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    test_dir = DATASET_DIR / "test"
    if not test_dir.exists():
        raise FileNotFoundError(f"Test dataset folder not found: {test_dir}")

    model = load_model(MODEL_PATH)
    test_datagen = ImageDataGenerator(rescale=1.0 / 255.0)
    test_generator = test_datagen.flow_from_directory(
        test_dir,
        target_size=(IMG_SIZE, IMG_SIZE),
        color_mode="grayscale",
        batch_size=BATCH_SIZE,
        class_mode="sparse",
        shuffle=False,
        classes=FER_LABELS,
    )

    probabilities = model.predict(test_generator, verbose=1)
    y_pred = np.argmax(probabilities, axis=1)
    y_true = test_generator.classes.astype(int)
    loss, accuracy = model.evaluate(test_generator, verbose=0)

    return y_true, y_pred, probabilities, float(loss), float(accuracy)


def confusion_matrix_numpy(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    matrix = np.zeros((len(FER_LABELS), len(FER_LABELS)), dtype=int)
    for true_label, pred_label in zip(y_true, y_pred):
        matrix[int(true_label), int(pred_label)] += 1
    return matrix


def plot_confusion_matrix(matrix: np.ndarray, normalized: bool) -> None:
    if normalized:
        row_sums = matrix.sum(axis=1, keepdims=True)
        plot_matrix = np.divide(matrix, row_sums, out=np.zeros_like(matrix, dtype=float), where=row_sums != 0) * 100
        filename = "confusion_matrix_normalized.png"
        title = "Confusion Matrix - Normalized (%)"
        cmap = "Greens"
    else:
        plot_matrix = matrix
        filename = "confusion_matrix_raw.png"
        title = "Confusion Matrix - Raw Counts"
        cmap = "Blues"

    plt.figure(figsize=(8.5, 7))
    plt.imshow(plot_matrix, cmap=cmap)
    plt.colorbar(label="Percentage" if normalized else "Samples")
    plt.title(title, pad=14)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.xticks(np.arange(len(FER_LABELS)), FER_LABELS, rotation=25, ha="right")
    plt.yticks(np.arange(len(FER_LABELS)), FER_LABELS)

    threshold = plot_matrix.max() / 2 if plot_matrix.size else 0
    for row in range(plot_matrix.shape[0]):
        for col in range(plot_matrix.shape[1]):
            value = plot_matrix[row, col]
            text = f"{value:.1f}" if normalized else str(int(value))
            color = "white" if value > threshold else "black"
            plt.text(col, row, text, ha="center", va="center", color=color, fontsize=8)

    save_figure(filename)


def classification_metrics_from_matrix(matrix: np.ndarray) -> list[dict[str, float]]:
    rows = []
    for idx, label in enumerate(FER_LABELS):
        tp = matrix[idx, idx]
        fp = matrix[:, idx].sum() - tp
        fn = matrix[idx, :].sum() - tp
        support = matrix[idx, :].sum()

        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        rows.append({"label": label, "precision": precision, "recall": recall, "f1": f1, "support": support})

    return rows


def save_classification_report(metrics: list[dict[str, float]], accuracy: float, loss: float) -> None:
    lines = [
        "FER Emotion Model Evaluation Report",
        "===================================",
        f"Model: {MODEL_PATH.name}",
        f"Test loss: {loss:.4f}",
        f"Test accuracy: {accuracy:.4f}",
        "",
        f"{'class':<18}{'precision':>10}{'recall':>10}{'f1-score':>10}{'support':>10}",
    ]

    total_support = sum(row["support"] for row in metrics)
    weighted_precision = 0.0
    weighted_recall = 0.0
    weighted_f1 = 0.0

    for row in metrics:
        lines.append(
            f"{row['label']:<18}{row['precision']:>10.4f}{row['recall']:>10.4f}{row['f1']:>10.4f}{int(row['support']):>10}"
        )
        weighted_precision += row["precision"] * row["support"]
        weighted_recall += row["recall"] * row["support"]
        weighted_f1 += row["f1"] * row["support"]

    if total_support:
        weighted_precision /= total_support
        weighted_recall /= total_support
        weighted_f1 /= total_support

    lines.extend([
        "",
        f"{'weighted avg':<18}{weighted_precision:>10.4f}{weighted_recall:>10.4f}{weighted_f1:>10.4f}{int(total_support):>10}",
    ])

    (RESULTS_DIR / "classification_report.txt").write_text("\n".join(lines), encoding="utf-8")


def plot_classification_metrics(metrics: list[dict[str, float]]) -> None:
    labels = [row["label"] for row in metrics]
    precision = [row["precision"] for row in metrics]
    recall = [row["recall"] for row in metrics]
    f1 = [row["f1"] for row in metrics]

    x = np.arange(len(labels))
    width = 0.25

    plt.figure(figsize=(11, 6))
    plt.bar(x - width, precision, width, label="Precision", color="#2F6B9A")
    plt.bar(x, recall, width, label="Recall", color="#D9822B")
    plt.bar(x + width, f1, width, label="F1-score", color="#2F9C95")
    plt.title("Classification Metrics by Emotion Class", pad=14)
    plt.xlabel("Emotion Class")
    plt.ylabel("Score")
    plt.ylim(0, 1)
    plt.xticks(x, labels, rotation=20, ha="right")
    plt.legend()
    plt.grid(axis="y", alpha=0.25)
    save_figure("classification_metrics.png")


def plot_confidence_distribution(probabilities: np.ndarray) -> None:
    confidence = np.max(probabilities, axis=1)

    plt.figure(figsize=(9, 5.5))
    plt.hist(confidence, bins=20, color="#2F6B9A", edgecolor="white")
    plt.title("Prediction Confidence Distribution", pad=14)
    plt.xlabel("Maximum Predicted Probability")
    plt.ylabel("Number of Samples")
    plt.xlim(0, 1)
    plt.grid(axis="y", alpha=0.25)
    save_figure("confidence_distribution.png")


def plot_accuracy_loss_summary(accuracy: float, loss: float) -> None:
    plt.figure(figsize=(7, 5))
    bars = plt.bar(["Test Accuracy", "Test Loss"], [accuracy, loss], color=["#2F9C95", "#C44E52"])
    plt.title("Model Evaluation Summary", pad=14)
    plt.ylabel("Value")
    plt.grid(axis="y", alpha=0.25)

    for bar, value in zip(bars, [accuracy, loss]):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{value:.3f}", ha="center", va="bottom")

    save_figure("evaluation_summary.png")


def save_predictions_sample(y_true: np.ndarray, y_pred: np.ndarray, sample_size: int = 200) -> None:
    with (RESULTS_DIR / "predictions_sample.csv").open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["y_true", "y_pred"])
        for true_idx, pred_idx in zip(y_true[:sample_size], y_pred[:sample_size]):
            writer.writerow([FER_LABELS[int(true_idx)], FER_LABELS[int(pred_idx)]])


def plot_mediapipe_thresholds() -> None:
    labels = list(MEDIAPIPE_THRESHOLDS.keys())
    values = list(MEDIAPIPE_THRESHOLDS.values())

    plt.figure(figsize=(10, 5.5))
    bars = plt.bar(labels, values, color="#8C4F2B")
    plt.title("MediaPipe Laughter Rule Thresholds", pad=14)
    plt.xlabel("Feature Threshold")
    plt.ylabel("Threshold Value")
    plt.xticks(rotation=25, ha="right")
    plt.grid(axis="y", alpha=0.25)

    for bar, value in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{value:.2f}", ha="center", va="bottom")

    save_figure("mediapipe_thresholds.png")


def main() -> None:
    ensure_results_dir()

    train_counts = count_images("train")
    test_counts = count_images("test")
    save_dataset_distribution_csv(train_counts, test_counts)
    plot_dataset_distribution(train_counts, test_counts)
    plot_total_class_distribution(train_counts, test_counts)
    plot_mediapipe_thresholds()

    y_true, y_pred, probabilities, loss, accuracy = load_test_predictions()
    matrix = confusion_matrix_numpy(y_true, y_pred)
    metrics = classification_metrics_from_matrix(matrix)

    plot_confusion_matrix(matrix, normalized=False)
    plot_confusion_matrix(matrix, normalized=True)
    save_classification_report(metrics, accuracy=accuracy, loss=loss)
    plot_classification_metrics(metrics)
    plot_confidence_distribution(probabilities)
    plot_accuracy_loss_summary(accuracy=accuracy, loss=loss)
    save_predictions_sample(y_true, y_pred)

    print(f"Final results saved in: {RESULTS_DIR}")


if __name__ == "__main__":
    main()

