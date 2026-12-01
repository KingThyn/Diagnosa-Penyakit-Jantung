"""REST endpoints for managing patient records."""

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from app.database import get_db
from app.db_models import Patient
from app.schemas import PatientCreate, PatientResponse

router = APIRouter(prefix="/api/patients", tags=["Patients"])


def get_patient_or_404(db: Session, patient_id: int) -> Patient:
    """Fetch a patient by ID or raise HTTP 404 if not found."""
    patient = db.get(Patient, patient_id)
    if patient is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Pasien dengan ID {patient_id} tidak ditemukan.",
        )
    return patient


@router.post("", response_model=PatientResponse, status_code=status.HTTP_201_CREATED)
def create_patient(payload: PatientCreate, db: Session = Depends(get_db)) -> Patient:
    """Register a new patient in the database."""
    if payload.medical_record_no is not None:
        existing = db.scalar(
            select(Patient).where(Patient.medical_record_no == payload.medical_record_no)
        )
        if existing is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Nomor rekam medis '{payload.medical_record_no}' sudah terdaftar.",
            )

    patient = Patient(**payload.model_dump())
    db.add(patient)
    db.commit()
    db.refresh(patient)
    return patient


@router.get("", response_model=list[PatientResponse])
def list_patients(
    search: str | None = Query(default=None, min_length=1, max_length=120),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> list[Patient]:
    """List registered patients with optional text search and pagination."""
    stmt = select(Patient)
    if search:
        pattern = f"%{search.strip()}%"
        stmt = stmt.where(
            or_(
                Patient.full_name.ilike(pattern),
                Patient.medical_record_no.ilike(pattern),
            )
        )

    stmt = stmt.order_by(Patient.id.desc()).offset(offset).limit(limit)
    return list(db.scalars(stmt).all())


@router.get("/{patient_id}", response_model=PatientResponse)
def get_patient(patient_id: int, db: Session = Depends(get_db)) -> Patient:
    """Retrieve a single patient by ID."""
    return get_patient_or_404(db, patient_id)
