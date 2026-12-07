#!/usr/bin/env python3
"""COL774 Assignment 1.2, Part (b): imbalance-aware softmax regression."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


N_FEATURES = 78
N_CLASSES = 3
SEED = 774
EPOCHS = 200
LEARNING_RATE = 0.3
BATCH_SIZE = 32
ADAGRAD_EPSILON = 1e-8
FOCAL_GAMMA = 2.0
METHODS = ("baseline", "classweight", "classweight2", "focal")


def stable_softmax(logits: np.ndarray) -> np.ndarray:
    """Compute the handout's exact stabilized softmax in float64."""
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    shifted = np.clip(shifted, -60.0, 0.0)
    exponentials = np.exp(shifted)
    return exponentials / np.sum(exponentials, axis=1, keepdims=True)


def load_data(
    train_path: Path, test_path: Path
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Read the CSVs and standardize using training statistics only."""
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)

    if "label" not in train.columns:
        raise ValueError("Training CSV must contain a 'label' column.")

    feature_names = [
        column for column in train.columns if column not in {"release_id", "label"}
    ]
    if len(feature_names) != N_FEATURES:
        raise ValueError(
            f"Expected {N_FEATURES} feature columns, found {len(feature_names)}."
        )

    missing = [column for column in feature_names if column not in test.columns]
    if missing:
        raise ValueError(f"Test CSV is missing feature columns: {missing}")

    x_train = train.loc[:, feature_names].to_numpy(dtype=np.float64, copy=True)
    x_test = test.loc[:, feature_names].to_numpy(dtype=np.float64, copy=True)
    if not np.all(np.isfinite(x_train)) or not np.all(np.isfinite(x_test)):
        raise ValueError("Part (b) feature matrices must contain only finite values.")

    raw_labels = train["label"].to_numpy()
    labels = raw_labels.astype(np.int64)
    if not np.array_equal(raw_labels, labels):
        raise ValueError("Labels must be integers in {0, 1, 2}.")
    if np.any((labels < 0) | (labels >= N_CLASSES)):
        raise ValueError("Labels must be integers in {0, 1, 2}.")

    means = np.mean(x_train, axis=0)
    scales = np.std(x_train, axis=0)
    scales[scales == 0.0] = 1.0
    x_train = (x_train - means) / scales
    x_test = (x_test - means) / scales
    return x_train, labels, x_test, feature_names


def class_weights(labels: np.ndarray) -> np.ndarray:
    counts = np.bincount(labels, minlength=N_CLASSES).astype(np.float64)
    if np.any(counts == 0.0):
        raise ValueError("All three classes must occur in the training data.")
    return labels.size / (N_CLASSES * counts)


def batch_gradient(
    x_batch: np.ndarray,
    labels_batch: np.ndarray,
    one_hot_batch: np.ndarray,
    weights: np.ndarray,
    bias: np.ndarray,
    method: str,
    alpha: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    probabilities = stable_softmax(x_batch @ weights + bias)
    difference = probabilities - one_hot_batch

    if method == "baseline":
        gradient_weights = x_batch.T @ difference / labels_batch.size
        gradient_bias = np.sum(difference, axis=0) / labels_batch.size
        return gradient_weights, gradient_bias
    elif method in {"classweight", "classweight2"}:
        exponent = 1.0 if method == "classweight" else 0.3
        sample_weights = alpha[labels_batch] ** exponent
        normalized_weights = sample_weights / np.sum(sample_weights)
        logit_gradient = difference * normalized_weights[:, None]
    else:
        row_indices = np.arange(labels_batch.size)
        true_probabilities = probabilities[row_indices, labels_batch]
        clipped_true_probabilities = np.clip(
            true_probabilities, 1e-12, 1.0 - 1e-12
        )
        focal_alpha = alpha[labels_batch] ** 0.5
        factor = (
            focal_alpha
            * (1.0 - clipped_true_probabilities) ** (FOCAL_GAMMA - 1.0)
            * (
                (1.0 - clipped_true_probabilities)
                - FOCAL_GAMMA
                * clipped_true_probabilities
                * np.log(clipped_true_probabilities)
            )
        )
        logit_gradient = difference * factor[:, None]
        gradient_weights = x_batch.T @ logit_gradient / labels_batch.size
        gradient_bias = np.sum(logit_gradient, axis=0) / labels_batch.size
        return gradient_weights, gradient_bias

    return x_batch.T @ logit_gradient, np.sum(logit_gradient, axis=0)


def objective(
    x: np.ndarray,
    labels: np.ndarray,
    weights: np.ndarray,
    bias: np.ndarray,
    method: str,
    alpha: np.ndarray,
) -> float:
    probabilities = stable_softmax(x @ weights + bias)
    true_probabilities = probabilities[np.arange(labels.size), labels]
    negative_log_likelihood = -np.log(true_probabilities)
    if method == "baseline":
        return float(-np.mean(np.log(true_probabilities)))
    if method in {"classweight", "classweight2"}:
        exponent = 1.0 if method == "classweight" else 0.3
        sample_weights = alpha[labels] ** exponent
        return float(
            np.sum(sample_weights * negative_log_likelihood)
            / np.sum(sample_weights)
        )
    clipped = np.clip(true_probabilities, 1e-12, 1.0 - 1e-12)
    return float(
        np.mean(
            (alpha[labels] ** 0.5)
            * ((1.0 - clipped) ** FOCAL_GAMMA)
            * (-np.log(clipped))
        )
    )


def train_model(
    x: np.ndarray, labels: np.ndarray, method: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}; choose one of {METHODS}.")

    n_examples, n_features = x.shape
    weights = np.zeros((n_features, N_CLASSES), dtype=np.float64)
    bias = np.zeros(N_CLASSES, dtype=np.float64)
    one_hot = np.eye(N_CLASSES, dtype=np.float64)[labels]
    alpha = class_weights(labels)

    weight_accumulator = np.zeros_like(weights)
    bias_accumulator = np.zeros_like(bias)
    losses = np.empty(EPOCHS, dtype=np.float64)
    rng = np.random.default_rng(SEED)

    for epoch in range(EPOCHS):
        order = rng.permutation(n_examples)
        for start in range(0, n_examples, BATCH_SIZE):
            indices = order[start : start + BATCH_SIZE]
            gradient_weights, gradient_bias = batch_gradient(
                x[indices],
                labels[indices],
                one_hot[indices],
                weights,
                bias,
                method,
                alpha,
            )
            weight_accumulator += gradient_weights * gradient_weights
            bias_accumulator += gradient_bias * gradient_bias
            weights -= LEARNING_RATE * gradient_weights / (
                np.sqrt(weight_accumulator) + ADAGRAD_EPSILON
            )
            bias -= LEARNING_RATE * gradient_bias / (
                np.sqrt(bias_accumulator) + ADAGRAD_EPSILON
            )

        losses[epoch] = objective(x, labels, weights, bias, method, alpha)

    return weights, bias, losses


def write_outputs(
    predictions_path: Path,
    weights_path: Path,
    probabilities: np.ndarray,
    weights: np.ndarray,
    bias: np.ndarray,
) -> None:
    if not np.all(np.isfinite(probabilities)) or not np.all(np.isfinite(weights)):
        raise FloatingPointError("Training produced a non-finite output.")
    parameters = np.vstack((bias, weights))
    np.savetxt(predictions_path, probabilities, delimiter=",", fmt="%.18e")
    np.savetxt(weights_path, parameters, delimiter=",", fmt="%.18e")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_csv", type=Path)
    parser.add_argument("test_csv", type=Path)
    parser.add_argument("method", choices=METHODS)
    parser.add_argument("predictions_path", type=Path)
    parser.add_argument("weights_path", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    x_train, labels, x_test, _ = load_data(args.train_csv, args.test_csv)
    weights, bias, _ = train_model(x_train, labels, args.method)
    probabilities = stable_softmax(x_test @ weights + bias)
    write_outputs(
        args.predictions_path, args.weights_path, probabilities, weights, bias
    )


if __name__ == "__main__":
    main()
