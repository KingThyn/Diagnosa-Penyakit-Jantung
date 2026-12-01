"""SQLAlchemy ORM models for patients and heart disease diagnosis records."""

from datetime import datetime, timezone
from sqlalchemy import DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base


def _utc_now() -> datetime:
    """Return current timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


class Patient(Base):
    """Represents a registered patient whose screening records are tracked."""

    __tablename__ = "patients"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    full_name: Mapped[str] = mapped_column(String(120), nullable=False, index=True)
    medical_record_no: Mapped[str | None] = mapped_column(
        String(64), unique=True, nullable=True, index=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False
    )

    diagnoses: Mapped[list["DiagnosisRecord"]] = relationship(back_populates="patient")


class DiagnosisRecord(Base):
    """Stores the 13 raw medical features alongside the AI risk assessment."""

    __tablename__ = "diagnosis_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    patient_id: Mapped[int | None] = mapped_column(
        ForeignKey("patients.id", ondelete="SET NULL"), nullable=True, index=True
    )

    age: Mapped[int] = mapped_column(Integer, nullable=False)
    sex: Mapped[int] = mapped_column(Integer, nullable=False)
    cp: Mapped[int] = mapped_column(Integer, nullable=False)
    trestbps: Mapped[float] = mapped_column(Float, nullable=False)
    chol: Mapped[float] = mapped_column(Float, nullable=False)
    fbs: Mapped[int] = mapped_column(Integer, nullable=False)
    restecg: Mapped[int] = mapped_column(Integer, nullable=False)
    thalach: Mapped[float] = mapped_column(Float, nullable=False)
    exang: Mapped[int] = mapped_column(Integer, nullable=False)
    oldpeak: Mapped[float] = mapped_column(Float, nullable=False)
    slope: Mapped[int] = mapped_column(Integer, nullable=False)
    ca: Mapped[float] = mapped_column(Float, nullable=False)
    thal: Mapped[float] = mapped_column(Float, nullable=False)

    risk_score: Mapped[float] = mapped_column(Float, nullable=False)
    threshold_used: Mapped[float] = mapped_column(Float, nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    recommendation: Mapped[str] = mapped_column(Text, nullable=False)
    model_name: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False, index=True
    )

    patient: Mapped[Patient | None] = relationship(back_populates="diagnoses")
