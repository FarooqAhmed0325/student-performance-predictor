"""Model selection, training, evaluation and serialization.

Workflow (each step maps to a function below):

1. ``split_data``         - stratified train/test split. The test set is touched once, at the end.
2. ``select_model``       - cross-validated comparison of a baseline, Logistic Regression and a
                            Random Forest. The scaler lives *inside* a Pipeline here, so it is
                            re-fitted on each training fold and never sees validation data
                            (no data leakage).
3. ``fit_final``          - fit the scaler on the training split only, then fit the winning
                            classifier on the scaled training data. Two separate objects are
                            returned because the backend loads ``scaler.pkl`` and ``model.pkl``.
4. ``evaluate``           - accuracy, precision, recall, F1 and a confusion matrix.
5. ``save_artifacts``     - write ``model.pkl``, ``scaler.pkl`` and ``metadata.json``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import ClassifierMixin, clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from dataset import FEATURE_COLUMNS, TARGET_COLUMN

logger = logging.getLogger(__name__)

MODEL_FILENAME = "model.pkl"
SCALER_FILENAME = "scaler.pkl"
METADATA_FILENAME = "metadata.json"
METADATA_SCHEMA_VERSION = 1

BASELINE_NAME = "dummy_baseline"
MODEL_CHOICES = ("auto", "random_forest", "logistic_regression")

# The exported model must beat the "always predict the most common class" baseline
# by at least this much macro-F1 on the test set, otherwise export is refused.
MIN_MACRO_F1_GAIN_OVER_BASELINE = 0.05


class TrainingError(RuntimeError):
    """Raised when training produces a model that should not be exported."""


# --------------------------------------------------------------------------- split


def split_data(
    df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Stratified split into (X_train, X_test, y_train, y_test).

    Features are plain float NumPy arrays (no column names) so that the fitted
    scaler/model expect arrays at inference time, exactly like the API provides.
    """
    features = df[FEATURE_COLUMNS].to_numpy(dtype=float)
    target = df[TARGET_COLUMN].to_numpy()
    return train_test_split(
        features,
        target,
        test_size=test_size,
        random_state=random_state,
        stratify=target,
    )


# ------------------------------------------------------------------ model selection


def _candidates(random_state: int) -> dict[str, tuple[Pipeline, dict[str, list[Any]]]]:
    """Candidate pipelines and the hyper-parameter grids to search."""
    return {
        BASELINE_NAME: (
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", DummyClassifier(strategy="most_frequent")),
                ]
            ),
            {},
        ),
        "logistic_regression": (
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", LogisticRegression(max_iter=2000, random_state=random_state)),
                ]
            ),
            {"clf__C": [0.1, 1.0, 10.0]},
        ),
        "random_forest": (
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        RandomForestClassifier(
                            n_estimators=200, random_state=random_state, n_jobs=1
                        ),
                    ),
                ]
            ),
            {
                "clf__max_depth": [4, 6, 8, None],
                "clf__min_samples_leaf": [1, 3, 5, 10],
            },
        ),
    }


def select_model(
    x_train: np.ndarray,
    y_train: np.ndarray,
    random_state: int = 42,
    cv_folds: int = 5,
    n_jobs: int = -1,
) -> dict[str, dict[str, Any]]:
    """Cross-validate every candidate on the *training* data only.

    Returns, per candidate: best hyper-parameters (without the pipeline prefix),
    mean/std cross-validated macro-F1 and accuracy for those parameters.
    """
    folds = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    results: dict[str, dict[str, Any]] = {}

    for name, (pipeline, grid) in _candidates(random_state).items():
        search = GridSearchCV(
            pipeline,
            param_grid=grid,
            scoring={"f1_macro": "f1_macro", "accuracy": "accuracy"},
            refit=False,  # we refit manually so scaler and model stay separate objects
            cv=folds,
            n_jobs=n_jobs,
        )
        search.fit(x_train, y_train)
        best = int(np.argmin(search.cv_results_["rank_test_f1_macro"]))
        cv = search.cv_results_
        results[name] = {
            "best_params": {k.removeprefix("clf__"): v for k, v in cv["params"][best].items()},
            "cv_f1_macro_mean": float(cv["mean_test_f1_macro"][best]),
            "cv_f1_macro_std": float(cv["std_test_f1_macro"][best]),
            "cv_accuracy_mean": float(cv["mean_test_accuracy"][best]),
        }
        logger.info(
            "%-20s CV macro-F1 %.4f (+/- %.4f)  params=%s",
            name,
            results[name]["cv_f1_macro_mean"],
            results[name]["cv_f1_macro_std"],
            results[name]["best_params"],
        )
    return results


def choose_model_name(cv_results: dict[str, dict[str, Any]], requested: str = "auto") -> str:
    """Pick the model to export: the best CV macro-F1 (excluding the baseline) or a forced one."""
    if requested not in MODEL_CHOICES:
        raise ValueError(f"model must be one of {MODEL_CHOICES}, got '{requested}'.")
    if requested != "auto":
        return requested
    contenders = {k: v for k, v in cv_results.items() if k != BASELINE_NAME}
    return max(contenders, key=lambda k: contenders[k]["cv_f1_macro_mean"])


# ---------------------------------------------------------------------- final fit


def _make_classifier(name: str, params: dict[str, Any], random_state: int) -> ClassifierMixin:
    pipeline, _ = _candidates(random_state)[name]
    classifier = clone(pipeline.named_steps["clf"])
    classifier.set_params(**params)
    return classifier


def fit_final(
    name: str,
    params: dict[str, Any],
    x_train: np.ndarray,
    y_train: np.ndarray,
    random_state: int = 42,
) -> tuple[StandardScaler, ClassifierMixin]:
    """Fit the scaler on the training data, then the classifier on scaled data."""
    scaler = StandardScaler().fit(x_train)
    classifier = _make_classifier(name, params, random_state)
    classifier.fit(scaler.transform(x_train), y_train)
    # Serving runs one small prediction per request: avoid spawning worker threads.
    if "n_jobs" in classifier.get_params():
        classifier.set_params(n_jobs=1)
    return scaler, classifier


# -------------------------------------------------------------------- evaluation


def evaluate(
    scaler: StandardScaler,
    model: ClassifierMixin,
    x: np.ndarray,
    y: np.ndarray,
) -> dict[str, Any]:
    """Compute headline and per-class metrics for ``(x, y)``."""
    predictions = model.predict(scaler.transform(x))
    labels = [str(c) for c in model.classes_]

    metrics: dict[str, Any] = {"accuracy": float(accuracy_score(y, predictions))}
    for average in ("macro", "weighted"):
        precision, recall, f1, _ = precision_recall_fscore_support(
            y, predictions, average=average, zero_division=0
        )
        metrics[f"precision_{average}"] = float(precision)
        metrics[f"recall_{average}"] = float(recall)
        metrics[f"f1_{average}"] = float(f1)

    precision, recall, f1, support = precision_recall_fscore_support(
        y, predictions, labels=labels, zero_division=0
    )
    metrics["per_class"] = {
        label: {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
        for i, label in enumerate(labels)
    }
    metrics["confusion_matrix"] = {
        "labels": labels,
        "matrix": confusion_matrix(y, predictions, labels=labels).tolist(),
    }
    return metrics


# ----------------------------------------------------------------- serialization


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_dump(obj: Any, path: Path) -> None:
    """Write via a temporary file so a crash never leaves a half-written artifact."""
    temporary = path.with_name(path.name + ".tmp")
    joblib.dump(obj, temporary, compress=3)
    temporary.replace(path)


def save_artifacts(
    scaler: StandardScaler,
    model: ClassifierMixin,
    output_dir: Path,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    """Write model.pkl, scaler.pkl and metadata.json (with SHA-256 checksums)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / MODEL_FILENAME
    scaler_path = output_dir / SCALER_FILENAME
    _atomic_dump(model, model_path)
    _atomic_dump(scaler, scaler_path)

    metadata = {
        **metadata,
        "files": {
            MODEL_FILENAME: {"sha256": _sha256(model_path), "bytes": model_path.stat().st_size},
            SCALER_FILENAME: {"sha256": _sha256(scaler_path), "bytes": scaler_path.stat().st_size},
        },
    }
    metadata_path = output_dir / METADATA_FILENAME
    temporary = metadata_path.with_name(metadata_path.name + ".tmp")
    temporary.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    temporary.replace(metadata_path)
    return metadata


def verify_roundtrip(
    output_dir: Path, x_check: np.ndarray, expected_predictions: np.ndarray
) -> None:
    """Reload the exported files and check they reproduce the in-memory predictions."""
    scaler = joblib.load(output_dir / SCALER_FILENAME)
    model = joblib.load(output_dir / MODEL_FILENAME)
    reloaded = model.predict(scaler.transform(x_check))
    if not np.array_equal(reloaded, expected_predictions):
        raise TrainingError("Reloaded artifacts do not reproduce the in-memory predictions.")


# ------------------------------------------------------------------ orchestration


def train_and_export(
    df: pd.DataFrame,
    output_dir: Path,
    model_choice: str = "auto",
    random_state: int = 42,
    test_size: float = 0.2,
    data_source: str = "unspecified",
    cv_folds: int = 5,
    n_jobs: int = -1,
    enforce_quality_gate: bool = True,
) -> dict[str, Any]:
    """Run the whole pipeline on a validated DataFrame and export the artifacts."""
    x_train, x_test, y_train, y_test = split_data(df, test_size, random_state)
    logger.info("Split: %d train rows, %d test rows", len(x_train), len(x_test))

    cv_results = select_model(x_train, y_train, random_state, cv_folds, n_jobs)
    chosen = choose_model_name(cv_results, model_choice)
    params = cv_results[chosen]["best_params"]
    logger.info("Exporting '%s' with params %s", chosen, params)

    scaler, model = fit_final(chosen, params, x_train, y_train, random_state)
    test_metrics = evaluate(scaler, model, x_test, y_test)
    train_metrics = evaluate(scaler, model, x_train, y_train)

    # Baseline measured on the same test set for an honest comparison.
    baseline_scaler, baseline_model = fit_final(BASELINE_NAME, {}, x_train, y_train, random_state)
    baseline_test = evaluate(baseline_scaler, baseline_model, x_test, y_test)

    gain = test_metrics["f1_macro"] - baseline_test["f1_macro"]
    if enforce_quality_gate and gain < MIN_MACRO_F1_GAIN_OVER_BASELINE:
        raise TrainingError(
            f"Model macro-F1 ({test_metrics['f1_macro']:.3f}) beats the baseline "
            f"({baseline_test['f1_macro']:.3f}) by only {gain:.3f}; "
            f"need at least {MIN_MACRO_F1_GAIN_OVER_BASELINE}. Nothing was exported."
        )

    metadata = {
        "schema_version": METADATA_SCHEMA_VERSION,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_type": type(model).__name__,
        "model_name": chosen,
        "hyperparameters": {k: v for k, v in params.items()},
        "feature_order": FEATURE_COLUMNS,
        "classes": [str(c) for c in model.classes_],
        "random_state": random_state,
        "test_size": test_size,
        "dataset": {
            "source": data_source,
            "rows": int(len(df)),
            "class_counts": {k: int(v) for k, v in df[TARGET_COLUMN].value_counts().items()},
        },
        "cross_validation": cv_results,
        "metrics": {
            "test": test_metrics,
            "train": {"accuracy": train_metrics["accuracy"], "f1_macro": train_metrics["f1_macro"]},
            "baseline_test": {
                "accuracy": baseline_test["accuracy"],
                "f1_macro": baseline_test["f1_macro"],
            },
        },
        "environment": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
        },
        "notes": (
            "Artifacts are Python pickles (joblib). Only load files you produced yourself, "
            "and use the same scikit-learn version as recorded above."
        ),
    }
    saved = save_artifacts(scaler, model, Path(output_dir), metadata)
    verify_roundtrip(
        Path(output_dir), x_test, model.predict(scaler.transform(x_test))
    )
    logger.info("Artifacts written to %s", output_dir)
    return saved
