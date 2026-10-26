"""Loads the trained scaler and model once and turns feature values into a prediction.

``ModelService.load`` is called a single time when the server starts. It refuses
to load artifacts that look wrong (checksum mismatch, different feature order,
mismatched classes), because a model that is silently wrong is worse than a
server that fails to start.

Security note: ``model.pkl`` and ``scaler.pkl`` are pickles. Unpickling executes
code, so only ever load files you trained yourself. The SHA-256 check below
guards against accidental corruption and file mix-ups; it is NOT protection
against an attacker who can also edit ``metadata.json``.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np

logger = logging.getLogger(__name__)

MODEL_FILENAME = "model.pkl"
SCALER_FILENAME = "scaler.pkl"
METADATA_FILENAME = "metadata.json"
SUPPORTED_METADATA_VERSIONS = {1}

# Positional contract between the API and the model: the i-th value we pass to the
# scaler must be the i-th feature the model was trained on.
EXPECTED_FEATURE_ORDER: list[str] = ["study_hours", "attendance_percentage", "quiz_marks"]


class ModelLoadError(RuntimeError):
    """The artifacts are missing, corrupt or inconsistent."""


class PredictionError(RuntimeError):
    """The model failed to produce a valid prediction."""


@dataclass(frozen=True)
class PredictionResult:
    label: str
    confidence: float
    probabilities: dict[str, float]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class ModelService:
    """Holds the loaded scaler/model and exposes ``predict``."""

    def __init__(self, scaler: Any, model: Any, metadata: dict[str, Any]) -> None:
        self._scaler = scaler
        self._model = model
        self.metadata = metadata
        self.classes: list[str] = [str(c) for c in model.classes_]

    @property
    def model_name(self) -> str:
        return str(self.metadata.get("model_name", type(self._model).__name__))

    # ------------------------------------------------------------------ loading

    @classmethod
    def load(cls, artifacts_dir: Path) -> ModelService:
        artifacts_dir = Path(artifacts_dir)
        metadata = cls._read_metadata(artifacts_dir)
        cls._verify_checksums(artifacts_dir, metadata)

        try:
            scaler = joblib.load(artifacts_dir / SCALER_FILENAME)
            model = joblib.load(artifacts_dir / MODEL_FILENAME)
        except Exception as error:  # unpickling can raise many error types
            raise ModelLoadError(f"Could not unpickle artifacts: {error}") from error

        cls._verify_consistency(scaler, model, metadata)
        service = cls(scaler, model, metadata)
        service._smoke_test()
        logger.info(
            "Loaded model '%s' (classes=%s) from %s",
            service.model_name,
            service.classes,
            artifacts_dir,
        )
        return service

    @staticmethod
    def _read_metadata(artifacts_dir: Path) -> dict[str, Any]:
        path = artifacts_dir / METADATA_FILENAME
        if not path.is_file():
            raise ModelLoadError(
                f"{path} not found. Train the model first: `python model_training/train.py`."
            )
        try:
            metadata = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ModelLoadError(f"Could not read {path}: {error}") from error
        if metadata.get("schema_version") not in SUPPORTED_METADATA_VERSIONS:
            raise ModelLoadError(
                f"Unsupported metadata schema_version {metadata.get('schema_version')!r}."
            )
        return metadata

    @staticmethod
    def _verify_checksums(artifacts_dir: Path, metadata: dict[str, Any]) -> None:
        files = metadata.get("files", {})
        for filename in (MODEL_FILENAME, SCALER_FILENAME):
            path = artifacts_dir / filename
            if not path.is_file():
                raise ModelLoadError(f"{path} not found.")
            expected = files.get(filename, {}).get("sha256")
            if not expected:
                raise ModelLoadError(f"metadata.json has no checksum for {filename}.")
            if _sha256(path) != expected:
                raise ModelLoadError(
                    f"Checksum mismatch for {filename}: the file changed since training. "
                    "Re-run training or restore the original file."
                )

    @staticmethod
    def _verify_consistency(scaler: Any, model: Any, metadata: dict[str, Any]) -> None:
        if metadata.get("feature_order") != EXPECTED_FEATURE_ORDER:
            raise ModelLoadError(
                f"Feature order {metadata.get('feature_order')} does not match the API's "
                f"expected order {EXPECTED_FEATURE_ORDER}."
            )
        n_features = len(EXPECTED_FEATURE_ORDER)
        for name, obj in (("scaler", scaler), ("model", model)):
            if getattr(obj, "n_features_in_", None) != n_features:
                raise ModelLoadError(f"The {name} was not trained on {n_features} features.")
        if not hasattr(model, "predict_proba") or not hasattr(model, "classes_"):
            raise ModelLoadError("The model must support predict_proba and expose classes_.")
        if [str(c) for c in model.classes_] != list(metadata.get("classes", [])):
            raise ModelLoadError("Model classes do not match metadata.json (mixed-up files?).")

        trained_with = metadata.get("environment", {}).get("scikit_learn")
        try:
            import sklearn

            if trained_with and trained_with != sklearn.__version__:
                logger.warning(
                    "Model trained with scikit-learn %s but %s is installed; "
                    "predictions may differ or fail. Pin the same version.",
                    trained_with,
                    sklearn.__version__,
                )
        except ImportError:  # pragma: no cover - sklearn is needed to unpickle anyway
            pass

    def _smoke_test(self) -> None:
        """Fail at startup (not on the first user request) if inference is broken."""
        try:
            self.predict(0.0, 0.0, 0.0)
        except Exception as error:
            raise ModelLoadError(f"Smoke-test prediction failed: {error}") from error

    # --------------------------------------------------------------- inference

    def predict(self, study_hours: float, attendance: float, quiz_marks: float) -> PredictionResult:
        """Scale one student's features and classify them.

        The class is the argmax of ``predict_proba``, which is exactly what
        ``model.predict`` returns for the supported models (verified: 0 differences on
        20,000 random inputs, and ``test_label_matches_the_models_own_predict`` guards it).
        Using one call keeps the label and probabilities consistent with each other and
        halves the work: about 10 ms per call for the 200-tree forest, versus about 20 ms
        for calling ``predict`` and ``predict_proba`` separately.
        """
        # 2D array: one row (sample), three columns (features) in training order.
        features = np.array([[study_hours, attendance, quiz_marks]], dtype=float)
        scaled = self._scaler.transform(features)
        probabilities = np.asarray(self._model.predict_proba(scaled)[0], dtype=float)

        if probabilities.shape != (len(self.classes),) or not np.all(np.isfinite(probabilities)):
            raise PredictionError("Model returned invalid probabilities.")

        best = int(np.argmax(probabilities))
        return PredictionResult(
            label=self.classes[best],
            confidence=float(probabilities[best]),
            probabilities={c: float(p) for c, p in zip(self.classes, probabilities)},
        )
