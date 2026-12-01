"""REST endpoints for running heart disease predictions and querying history."""

from typing import Literal
from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database import get_db
from app.db_models import DiagnosisRecord
from app.ml_service import HeartDiseasePredictor
from app.routers.patients import get_patient_or_404
from app.schemas import DiagnosisCreate, DiagnosisResponse

router = APIRouter(prefix="/api/diagnoses", tags=["Diagnoses"])


def _get_predictor(request: Request) -> HeartDiseasePredictor:
    """Retrieve the loaded ML predictor from FastAPI application state."""
    predictor: HeartDiseasePredictor | None = getattr(request.app.state, "predictor", None)
    if predictor is None or not predictor.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model prediksi belum siap di memori.",
        )
    return predictor


def _get_diagnosis_or_404(db: Session, diagnosis_id: int) -> DiagnosisRecord:
    """Fetch a diagnosis record by ID or raise HTTP 404 if not found."""
    record = db.get(DiagnosisRecord, diagnosis_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Riwayat diagnosa dengan ID {diagnosis_id} tidak ditemukan.",
        )
    return record


@router.post("", response_model=DiagnosisResponse, status_code=status.HTTP_201_CREATED)
def create_diagnosis(
    payload: DiagnosisCreate,
    db: Session = Depends(get_db),
    predictor: HeartDiseasePredictor = Depends(_get_predictor),
) -> DiagnosisRecord:
    """Validate 13 clinical features, run ML risk inference, and persist to DB."""
    if payload.patient_id is not None:
        get_patient_or_404(db, payload.patient_id)

    prediction = predictor.predict(payload.to_feature_dict())
    record = DiagnosisRecord(
        **payload.model_dump(),
        risk_score=prediction.risk_score,
        threshold_used=prediction.threshold_used,
        status=prediction.status,
        recommendation=prediction.recommendation,
        model_name=prediction.model_name,
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


@router.get("", response_model=list[DiagnosisResponse])
def list_diagnoses(
    patient_id: int | None = Query(default=None, gt=0),
    status_filter: Literal["ALERT", "SAFE"] | None = Query(default=None, alias="status"),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> list[DiagnosisRecord]:
    """Retrieve stored diagnosis history with optional patient/status filters."""
    stmt = select(DiagnosisRecord)
    if patient_id is not None:
        stmt = stmt.where(DiagnosisRecord.patient_id == patient_id)
    if status_filter is not None:
        stmt = stmt.where(DiagnosisRecord.status == status_filter)

    stmt = (
        stmt.order_by(DiagnosisRecord.created_at.desc(), DiagnosisRecord.id.desc())
        .offset(offset)
        .limit(limit)
    )
    return list(db.scalars(stmt).all())


@router.get("/{diagnosis_id}", response_model=DiagnosisResponse)
def get_diagnosis(diagnosis_id: int, db: Session = Depends(get_db)) -> DiagnosisRecord:
    """Retrieve a single diagnosis record by ID."""
    return _get_diagnosis_or_404(db, diagnosis_id)


@router.delete("/{diagnosis_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_diagnosis(diagnosis_id: int, db: Session = Depends(get_db)) -> Response:
    """Delete a diagnosis record by ID."""
    record = _get_diagnosis_or_404(db, diagnosis_id)
    db.delete(record)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
