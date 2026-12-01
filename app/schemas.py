"""Pydantic schemas for request validation and JSON API responses."""

from datetime import datetime
from pydantic import BaseModel, ConfigDict, Field, computed_field, field_validator

FEATURE_COLUMNS: tuple[str, ...] = (
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
)


class PatientCreate(BaseModel):
    """Input payload for registering a new patient."""

    full_name: str = Field(..., min_length=1, max_length=120, description="Nama lengkap pasien")
    medical_record_no: str | None = Field(
        default=None,
        min_length=1,
        max_length=64,
        description="Nomor rekam medis unik (opsional)",
    )

    @field_validator("full_name", "medical_record_no")
    @classmethod
    def _strip_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field tidak boleh hanya berisi spasi.")
        return cleaned


class PatientResponse(BaseModel):
    """Serialized patient representation."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    full_name: str
    medical_record_no: str | None
    created_at: datetime


class DiagnosisFeatures(BaseModel):
    """The 13 raw medical features required by the Heart Disease ML model."""

    age: int = Field(..., ge=1, le=120, description="Usia pasien (tahun)")
    sex: int = Field(..., ge=0, le=1, description="Jenis kelamin (1 = Pria, 0 = Wanita)")
    cp: int = Field(..., ge=0, le=4, description="Tipe nyeri dada")
    trestbps: float = Field(..., gt=0, le=350, description="Tekanan darah istirahat (mm Hg)")
    chol: float = Field(..., gt=0, le=1000, description="Kolesterol serum (mg/dl)")
    fbs: int = Field(..., ge=0, le=1, description="Gula darah puasa > 120 mg/dl (1 = Ya, 0 = Tidak)")
    restecg: int = Field(..., ge=0, le=2, description="Hasil EKG istirahat")
    thalach: float = Field(..., gt=0, le=300, description="Detak jantung maksimum")
    exang: int = Field(..., ge=0, le=1, description="Angina induksi olahraga (1 = Ya, 0 = Tidak)")
    oldpeak: float = Field(..., ge=0, le=15, description="Depresi segmen ST")
    slope: int = Field(..., ge=0, le=3, description="Kemiringan segmen ST")
    ca: float = Field(..., ge=0, le=4, description="Pembuluh darah tersumbat (fluoroskopi)")
    thal: float = Field(..., ge=0, le=7, description="Status thalassemia")


class DiagnosisCreate(DiagnosisFeatures):
    """Input payload for running a heart disease risk diagnosis."""

    patient_id: int | None = Field(
        default=None, gt=0, description="ID pasien terdaftar (opsional)"
    )

    def to_feature_dict(self) -> dict[str, int | float]:
        """Extract the 13 raw medical features in canonical order."""
        return {col: getattr(self, col) for col in FEATURE_COLUMNS}


class DiagnosisResponse(DiagnosisFeatures):
    """Serialized diagnosis record returned after persistence."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    patient_id: int | None
    risk_score: float
    threshold_used: float
    status: str
    recommendation: str
    model_name: str
    created_at: datetime

    @computed_field
    @property
    def risk_percentage(self) -> float:
        """Return risk probability formatted as percentage (0-100)."""
        return round(self.risk_score * 100, 2)


class HealthResponse(BaseModel):
    """Health check response indicating server and ML artifact readiness."""

    status: str
    model_loaded: bool
    model_name: str | None
    threshold: float
