"""In-memory ML inference service wrapping the saved scaler and classifier."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import joblib
import pandas as pd

from app.schemas import FEATURE_COLUMNS


@dataclass(frozen=True)
class PredictionResult:
    """Structured inference output from the heart disease classifier."""

    risk_score: float
    threshold_used: float
    status: str
    recommendation: str
    model_name: str


class HeartDiseasePredictor:
    """Loads joblib artifacts once and serves low-latency predictions."""

    def __init__(self, model_path: Path, scaler_path: Path, threshold: float = 0.40) -> None:
        self.model_path = Path(model_path)
        self.scaler_path = Path(scaler_path)
        self.threshold = threshold
        self._model: Any = None
        self._scaler: Any = None

    def load(self) -> None:
        """Load the StandardScaler and classifier artifacts into memory."""
        if not self.scaler_path.is_file():
            raise FileNotFoundError(f"Scaler artifact not found: {self.scaler_path}")
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Model artifact not found: {self.model_path}")

        self._scaler = joblib.load(self.scaler_path)
        self._model = joblib.load(self.model_path)

    @property
    def is_loaded(self) -> bool:
        """Return True when both scaler and model artifacts are loaded."""
        return self._scaler is not None and self._model is not None

    @property
    def model_name(self) -> str | None:
        """Return the loaded estimator class name, or None if unloaded."""
        if self._model is None:
            return None
        return type(self._model).__name__

    def predict(self, features: dict[str, int | float]) -> PredictionResult:
        """Scale 13 raw features and compute heart disease risk prediction."""
        if not self.is_loaded:
            raise RuntimeError("ML artifacts must be loaded before calling predict().")

        expected_columns = list(getattr(self._scaler, "feature_names_in_", FEATURE_COLUMNS))
        raw_df = pd.DataFrame([{col: features[col] for col in expected_columns}])

        # Re-wrap transformed array into a DataFrame so RandomForest receives matching feature names.
        scaled_df = pd.DataFrame(self._scaler.transform(raw_df), columns=raw_df.columns)
        probabilities = self._model.predict_proba(scaled_df)
        risk_score = float(probabilities[0][1])

        if risk_score >= self.threshold:
            status = "ALERT"
            recommendation = "Segera jadwalkan pemeriksaan laboratorium dan EKG rujukan."
        else:
            status = "SAFE"
            recommendation = "Pertahankan pola hidup sehat dan kontrol rutin."

        return PredictionResult(
            risk_score=risk_score,
            threshold_used=self.threshold,
            status=status,
            recommendation=recommendation,
            model_name=self.model_name or "UnknownModel",
        )
