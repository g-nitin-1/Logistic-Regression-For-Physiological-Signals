#!/usr/bin/env python3
"""COL774 Part (c): row-local quadratic logistic regression.

Usage
-----
    python3 part_c.py dataset_dir/ model.pkl final_features.csv

Every output row is computed solely from the 392 supplied features in the
corresponding input row.  ``patient`` and ``release_id`` are metadata and are
never model inputs.  No row ordering, neighbouring rows, patient aggregates or
test-set statistics are used.
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.feature_selection import f_classif
from sklearn.linear_model import LogisticRegression


SEED = 774
MAX_FINAL_DIMENSION = 499
N_FINAL_FEATURES = 490
CLIP_STANDARDIZED_VALUE = 10.0
MINIMUM_RECALL = 0.10
FALSE_POSITIVE_PENALTY = 100.0
METADATA_COLUMNS = {"release_id", "patient", "label"}

ANCHOR_C = 0.01
SECONDARY_C = 0.007
SECONDARY_POSITIVE_WEIGHT_RATIO = 6.0
ANCHOR_BLEND_WEIGHT = 0.4
LABEL_SMOOTHING_ALPHA = 0.03  # Rejected experiment; not used by production run().
MAX_VALIDATION_FALSE_POSITIVES = None
ROBUST_C = 0.007
EXAMPLE_WEIGHT_POWER = 0.3
EXAMPLE_WEIGHT_ITERATIONS = 4
EXAMPLE_WEIGHT_FLOOR = 0.05


def _read_dataset(dataset_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    paths = [dataset_dir / name for name in ("train.csv", "val.csv", "test.csv")]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Dataset directory is missing: {missing}")
    train, validation, test = (pd.read_csv(path) for path in paths)
    for name, frame in (("train", train), ("val", validation)):
        if "label" not in frame.columns:
            raise ValueError(f"{name}.csv does not contain label.")
        labels = frame["label"].to_numpy()
        if not np.all(np.isin(labels, (0, 1))):
            raise ValueError(f"{name}.csv labels must be binary 0/1.")
    if "release_id" not in test.columns:
        raise ValueError("test.csv does not contain release_id.")
    return train, validation, test


def _raw_matrix(frame: pd.DataFrame, feature_names: list[str]) -> np.ndarray:
    missing = [name for name in feature_names if name not in frame.columns]
    if missing:
        raise ValueError(f"Input data is missing feature columns: {missing}")
    matrix = frame.loc[:, feature_names].to_numpy(dtype=np.float64, copy=True)
    matrix[~np.isfinite(matrix)] = np.nan
    return matrix


def _fit_feature_map(train: pd.DataFrame) -> tuple[np.ndarray, dict]:
    feature_names = [name for name in train.columns if name not in METADATA_COLUMNS]
    if not feature_names:
        raise ValueError("No predictive feature columns were found.")

    matrix = _raw_matrix(train, feature_names)
    # An entirely missing column has no train-derived imputation value or
    # predictive evidence. Drop it using training data alone.
    observed = np.any(np.isfinite(matrix), axis=0)
    feature_names = [name for name, keep in zip(feature_names, observed) if keep]
    matrix = matrix[:, observed]
    if not feature_names:
        raise ValueError("No observed predictive training features were found.")
    medians = np.nanmedian(matrix, axis=0)
    missing_rows, missing_columns = np.where(np.isnan(matrix))
    matrix[missing_rows, missing_columns] = medians[missing_columns]

    means = np.mean(matrix, axis=0)
    scales = np.std(matrix, axis=0)
    scales[scales == 0.0] = 1.0
    standardized = np.clip(
        (matrix - means) / scales,
        -CLIP_STANDARDIZED_VALUE,
        CLIP_STANDARDIZED_VALUE,
    )

    # Candidate terms are row-local x_j and x_j^2 values. Joint selection lets
    # a feature contribute its linear term, its quadratic term, or both.
    quadratic_candidates = np.column_stack((standardized, standardized * standardized))
    candidate_names = [*feature_names, *(f"{name}^2" for name in feature_names)]
    labels = train["label"].to_numpy(dtype=np.int64)
    variable = np.std(quadratic_candidates, axis=0) > 0.0
    selection_scores = np.full(len(candidate_names), -np.inf, dtype=np.float64)
    if np.any(variable):
        scores, _ = f_classif(quadratic_candidates[:, variable], labels)
        selection_scores[variable] = np.nan_to_num(
            scores, nan=-np.inf, posinf=np.finfo(np.float64).max
        )
    selected_count = min(
        N_FINAL_FEATURES,
        MAX_FINAL_DIMENSION,
        int(np.sum(variable)),
    )
    if selected_count == 0:
        raise ValueError("No non-constant predictive features were found.")
    ranking = np.argsort(-selection_scores, kind="stable")
    selected_term_indices = ranking[:selected_count]

    selected_terms = quadratic_candidates[:, selected_term_indices]
    quadratic_means = np.mean(selected_terms, axis=0)
    quadratic_scales = np.std(selected_terms, axis=0)
    quadratic_scales[quadratic_scales == 0.0] = 1.0
    final_features = (selected_terms - quadratic_means) / quadratic_scales
    if final_features.shape[1] >= 500:
        raise AssertionError("The final feature dimension must be less than 500.")

    state = {
        "input_feature_names": feature_names,
        "medians": medians,
        "means": means,
        "scales": scales,
        "selected_term_indices": selected_term_indices,
        "selected_term_names": [candidate_names[i] for i in selected_term_indices],
        "quadratic_means": quadratic_means,
        "quadratic_scales": quadratic_scales,
        "clip": CLIP_STANDARDIZED_VALUE,
    }
    return final_features, state


def _transform_rows(frame: pd.DataFrame, state: dict) -> np.ndarray:
    """Apply the fitted map independently to every row."""
    matrix = _raw_matrix(frame, list(state["input_feature_names"]))
    missing_rows, missing_columns = np.where(np.isnan(matrix))
    matrix[missing_rows, missing_columns] = state["medians"][missing_columns]
    standardized = np.clip(
        (matrix - state["means"]) / state["scales"],
        -float(state["clip"]),
        float(state["clip"]),
    )
    quadratic = np.column_stack((standardized, standardized * standardized))
    selected_terms = quadratic[:, state["selected_term_indices"]]
    final_features = (
        selected_terms - state["quadratic_means"]
    ) / state["quadratic_scales"]
    if not np.all(np.isfinite(final_features)):
        raise FloatingPointError("Feature transformation produced non-finite values.")
    return final_features


def _fit_logistic_components(features: np.ndarray, labels: np.ndarray):
    """Fit the original two logistic objectives as deterministic initializers."""
    anchor = LogisticRegression(
        C=ANCHOR_C,
        class_weight="balanced",
        solver="lbfgs",
        max_iter=1500,
        tol=1e-8,
        random_state=SEED,
    )
    anchor.fit(features, labels)

    negatives = int(np.sum(labels == 0))
    positives = int(np.sum(labels == 1))
    negative_weight = len(labels) / (
        negatives + SECONDARY_POSITIVE_WEIGHT_RATIO * positives
    )
    secondary = LogisticRegression(
        C=SECONDARY_C,
        class_weight={
            0: negative_weight,
            1: SECONDARY_POSITIVE_WEIGHT_RATIO * negative_weight,
        },
        solver="lbfgs",
        max_iter=1500,
        tol=1e-8,
        random_state=SEED,
    )
    secondary.fit(features, labels)
    return anchor, secondary


def _fit_anchor_logistic(features: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, float]:
    """Unsmoothed historical baseline, retained for paired comparisons."""
    anchor, secondary = _fit_logistic_components(features, labels)
    weights = (
        ANCHOR_BLEND_WEIGHT * anchor.coef_[0]
        + (1.0 - ANCHOR_BLEND_WEIGHT) * secondary.coef_[0]
    )
    bias = (
        ANCHOR_BLEND_WEIGHT * anchor.intercept_[0]
        + (1.0 - ANCHOR_BLEND_WEIGHT) * secondary.intercept_[0]
    )
    return weights.copy(), float(bias)


def _smoothed_objective(theta, features, labels, alpha, sample_weights, c):
    if not np.isfinite(alpha) or not 0 <= alpha <= 1 or c <= 0:
        raise ValueError("Alpha must be in [0, 1] and C must be positive.")
    weights, bias = theta[:-1], theta[-1]
    logits = features @ weights + bias
    margin = (2 * labels - 1) * logits
    losses = ((1 - alpha / 2) * np.logaddexp(0., -margin)
              + (alpha / 2) * np.logaddexp(0., margin))
    value = np.mean(sample_weights * losses) + (weights @ weights) / (2 * c * len(labels))
    targets = (1 - alpha) * labels + alpha / 2
    dz = sample_weights * (_sigmoid(logits) - targets) / len(labels)
    gradient = np.r_[features.T @ dz + weights / (c * len(labels)), dz.sum()]
    return float(value), gradient


def _fit_smoothed_logistic(features, labels, alpha=LABEL_SMOOTHING_ALPHA):
    """Experimental smoothed fit, retained to reproduce the rejected candidate."""
    anchor, secondary = _fit_logistic_components(features, labels)
    counts = np.bincount(labels, minlength=2)
    ratio = SECONDARY_POSITIVE_WEIGHT_RATIO
    balanced_weights = len(labels) / (2 * counts[labels])
    secondary_weights = (len(labels) / (counts[0] + ratio * counts[1])
                         * np.where(labels == 1, ratio, 1.))
    configs = ((anchor, balanced_weights, ANCHOR_C),
               (secondary, secondary_weights, SECONDARY_C))
    fitted = []
    for initial, sample_weights, c in configs:
        result = minimize(
            _smoothed_objective, np.r_[initial.coef_[0], initial.intercept_[0]],
            args=(features, labels, alpha, sample_weights, c), jac=True,
            method="L-BFGS-B", options=dict(maxiter=1500, ftol=1e-11, gtol=1e-7),
        )
        if not result.success or not np.isfinite(result.x).all():
            raise RuntimeError(f"Smoothed logistic optimization failed: {result.message}")
        fitted.append(result.x)
    coefficients = ANCHOR_BLEND_WEIGHT * fitted[0] + (1 - ANCHOR_BLEND_WEIGHT) * fitted[1]
    return coefficients[:-1].copy(), float(coefficients[-1])


def _fit_logistic(features, labels, sample_weight=None):
    """Experimental example-weighted fit; not used by the submitted pipeline."""
    classifier = LogisticRegression(
        C=ROBUST_C, class_weight="balanced", solver="lbfgs",
        max_iter=1500, tol=1e-8, random_state=SEED, warm_start=True,
    )
    classifier.fit(features, labels, sample_weight=sample_weight)
    for _ in range(EXAMPLE_WEIGHT_ITERATIONS):
        correct_probability = _sigmoid(
            (2 * labels - 1) * classifier.decision_function(features)
        )
        example_weights = np.maximum(
            EXAMPLE_WEIGHT_FLOOR, correct_probability ** EXAMPLE_WEIGHT_POWER
        )
        if sample_weight is not None:
            example_weights = example_weights * sample_weight
        classifier.fit(features, labels, sample_weight=example_weights)
    return classifier.coef_[0].copy(), float(classifier.intercept_[0])


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    # Match the evaluator, including floating-point saturation. Overflow at
    # very negative logits correctly produces probability zero.
    with np.errstate(over="ignore", under="ignore"):
        return 1.0 / (1.0 + np.exp(-np.asarray(logits, dtype=np.float64)))


def _select_threshold(
    labels: np.ndarray,
    logits: np.ndarray,
    max_false_positives: int | None = MAX_VALIDATION_FALSE_POSITIVES,
) -> tuple[float, dict]:
    labels = np.asarray(labels)
    logits = np.asarray(logits, dtype=np.float64)
    if labels.ndim != 1 or logits.shape != labels.shape:
        raise ValueError("Threshold inputs must be matching one-dimensional arrays.")
    if not np.all(np.isfinite(logits)) or not np.all(np.isin(labels, (0, 1))):
        raise ValueError("Threshold selection requires finite logits and binary labels.")
    positives = int(np.sum(labels == 1))
    negatives = int(np.sum(labels == 0))
    if positives == 0 or negatives == 0:
        raise ValueError("Threshold selection requires both validation classes.")

    order = np.argsort(-logits, kind="stable")
    ordered_logits = logits[order]
    ordered_probabilities = _sigmoid(ordered_logits)
    ordered_labels = labels[order]
    true_positives = np.cumsum(ordered_labels == 1)
    false_positives = np.cumsum(ordered_labels == 0)
    recall = true_positives / positives
    fpr = false_positives / negatives
    metric = recall - FALSE_POSITIVE_PENALTY * fpr
    # The evaluator thresholds probabilities, so saturated or rounded ties
    # cannot be separated even when their original logits differ.
    distinct = np.r_[ordered_probabilities[:-1] > ordered_probabilities[1:], True]
    eligible = distinct & (recall >= MINIMUM_RECALL)
    if max_false_positives is not None:
        eligible &= false_positives <= max_false_positives
    candidates = np.flatnonzero(eligible)
    if candidates.size == 0:
        raise ValueError("No validation threshold reaches the minimum recall.")
    best = int(candidates[np.argmax(metric[candidates])])
    # Preserve the existing logit-midpoint cutoff when it separates the
    # evaluator's probabilities; otherwise choose a representable cutoff.
    if best == len(ordered_logits) - 1:
        threshold_logit = float(ordered_logits[best])
    else:
        threshold_logit = float(
            ordered_logits[best] / 2.0 + ordered_logits[best + 1] / 2.0
        )
    threshold_probability = float(_sigmoid(np.asarray(threshold_logit)))
    if best < len(ordered_logits) - 1:
        upper = ordered_probabilities[best]
        lower = ordered_probabilities[best + 1]
        if not lower < threshold_probability <= upper:
            threshold_probability = float(np.nextafter(lower, upper))
            threshold_logit = None  # No reliable finite logit midpoint.
    actual = _sigmoid(logits) >= threshold_probability
    if (int(np.sum(actual & (labels == 1))) != int(true_positives[best]) or
            int(np.sum(actual & (labels == 0))) != int(false_positives[best])):
        raise AssertionError("Threshold metrics do not match evaluator decisions.")
    return threshold_probability, {
        "M": float(metric[best]),
        "tp": int(true_positives[best]),
        "fp": int(false_positives[best]),
        "P": positives,
        "N": negatives,
        "recall": float(recall[best]),
        "fpr": float(fpr[best]),
        "threshold_logit": threshold_logit,
    }


def _feature_frame(release_ids: pd.Series, features: np.ndarray) -> pd.DataFrame:
    names = [f"feat_{index}" for index in range(features.shape[1])]
    result = pd.DataFrame(features, columns=names)
    result.insert(0, "release_id", release_ids.to_numpy())
    return result


def run(dataset_dir: Path, model_path: Path, final_features_path: Path) -> dict:
    train, validation, test = _read_dataset(dataset_dir)
    train_features, feature_state = _fit_feature_map(train)
    validation_features = _transform_rows(validation, feature_state)
    test_features = _transform_rows(test, feature_state)

    train_labels = train["label"].to_numpy(dtype=np.int64)
    validation_labels = validation["label"].to_numpy(dtype=np.int64)
    weights, bias = _fit_anchor_logistic(train_features, train_labels)
    validation_logits = validation_features @ weights + bias
    threshold, metrics = _select_threshold(validation_labels, validation_logits)

    model = {
        "weights": weights,
        "bias": bias,
        "threshold": threshold,
        "method": "row-local quadratic logistic regression with coefficient blending",
        "feature_names": [f"feat_{index}" for index in range(len(weights))],
        "source_feature_names": list(feature_state["selected_term_names"]),
        "feature_state": feature_state,
        "validation_metrics": metrics,
        "seed": SEED,
        "anchor_C": ANCHOR_C,
        "secondary_C": SECONDARY_C,
        "secondary_positive_weight_ratio": SECONDARY_POSITIVE_WEIGHT_RATIO,
        "anchor_blend_weight": ANCHOR_BLEND_WEIGHT,
        "label_smoothing_alpha": 0.0,
        "threshold_strategy": "maximize validation M subject to recall >= 0.10",
    }
    with model_path.open("wb") as handle:
        pickle.dump(model, handle, protocol=pickle.HIGHEST_PROTOCOL)
    _feature_frame(test["release_id"], test_features).to_csv(
        final_features_path, index=False
    )
    return model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_dir", type=Path)
    parser.add_argument("model_path", type=Path)
    parser.add_argument("final_features_path", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = run(args.dataset_dir, args.model_path, args.final_features_path)
    metrics = model["validation_metrics"]
    print(
        f"validation: M={metrics['M']:.6f} TP={metrics['tp']} FP={metrics['fp']} "
        f"recall={metrics['recall']:.6f} fpr={metrics['fpr']:.6f} "
        f"d={len(model['weights'])} threshold={model['threshold']:.9f}"
    )


if __name__ == "__main__":
    main()
