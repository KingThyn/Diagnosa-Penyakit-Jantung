"""Integration tests for FastAPI endpoints, ML inference, and SQLite persistence."""

import sys
import tempfile
import unittest
from pathlib import Path
from fastapi.testclient import TestClient

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from app.config import Settings  # noqa: E402
from main import create_app  # noqa: E402

SAMPLE_HIGH_RISK_PATIENT = {
    "age": 67,
    "sex": 1,
    "cp": 0,
    "trestbps": 160,
    "chol": 286,
    "fbs": 1,
    "restecg": 2,
    "thalach": 108,
    "exang": 1,
    "oldpeak": 3.5,
    "slope": 2,
    "ca": 3,
    "thal": 2,
}

SAMPLE_LOW_RISK_PATIENT = {
    "age": 38,
    "sex": 0,
    "cp": 2,
    "trestbps": 115,
    "chol": 185,
    "fbs": 0,
    "restecg": 0,
    "thalach": 175,
    "exang": 0,
    "oldpeak": 0.0,
    "slope": 1,
    "ca": 0,
    "thal": 2,
}


class TestHeartDiseaseAPI(unittest.TestCase):
    """End-to-end tests using an isolated temporary SQLite database."""

    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "test_diagnosa.db"
        self.settings = Settings(database_url=f"sqlite:///{self.db_path.as_posix()}")

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_health_endpoint_loads_model(self) -> None:
        with TestClient(create_app(self.settings)) as client:
            response = client.get("/health")
            self.assertEqual(response.status_code, 200)
            body = response.json()
            self.assertEqual(body["status"], "ok")
            self.assertTrue(body["model_loaded"])
            self.assertEqual(body["model_name"], "RandomForestClassifier")
            self.assertAlmostEqual(body["threshold"], 0.40)

    def test_patient_and_diagnosis_lifecycle_and_persistence(self) -> None:
        with TestClient(create_app(self.settings)) as client:
            # 1. Create patient and check duplicate medical_record_no rejection
            p_resp = client.post(
                "/api/patients",
                json={"full_name": "Budi Santoso", "medical_record_no": "RM-001"},
            )
            self.assertEqual(p_resp.status_code, 201)
            patient_id = p_resp.json()["id"]

            dup_resp = client.post(
                "/api/patients",
                json={"full_name": "Duplikat", "medical_record_no": "RM-001"},
            )
            self.assertEqual(dup_resp.status_code, 409)

            # 2. Run high-risk diagnosis linked to patient
            diag_resp = client.post(
                "/api/diagnoses",
                json={"patient_id": patient_id, **SAMPLE_HIGH_RISK_PATIENT},
            )
            self.assertEqual(diag_resp.status_code, 201)
            diag_body = diag_resp.json()
            self.assertEqual(diag_body["patient_id"], patient_id)
            self.assertEqual(diag_body["status"], "ALERT")
            self.assertGreaterEqual(diag_body["risk_score"], 0.40)
            self.assertAlmostEqual(
                diag_body["risk_percentage"], round(diag_body["risk_score"] * 100, 2)
            )
            diagnosis_id = diag_body["id"]

            # 3. Run anonymous diagnosis (patient_id=None)
            anon_resp = client.post("/api/diagnoses", json=SAMPLE_LOW_RISK_PATIENT)
            self.assertEqual(anon_resp.status_code, 201)
            self.assertIn(anon_resp.json()["status"], ("SAFE", "ALERT"))

            # 4. Filter diagnoses by patient_id
            list_resp = client.get(f"/api/diagnoses?patient_id={patient_id}")
            self.assertEqual(list_resp.status_code, 200)
            self.assertEqual(len(list_resp.json()), 1)
            self.assertEqual(list_resp.json()[0]["id"], diagnosis_id)

        # 5. Re-initialize app against same SQLite file to verify persistence across restarts
        with TestClient(create_app(self.settings)) as client_restarted:
            detail_resp = client_restarted.get(f"/api/diagnoses/{diagnosis_id}")
            self.assertEqual(detail_resp.status_code, 200)
            self.assertEqual(detail_resp.json()["age"], 67)

            del_resp = client_restarted.delete(f"/api/diagnoses/{diagnosis_id}")
            self.assertEqual(del_resp.status_code, 204)

            missing_resp = client_restarted.get(f"/api/diagnoses/{diagnosis_id}")
            self.assertEqual(missing_resp.status_code, 404)

    def test_validation_and_missing_patient_errors(self) -> None:
        with TestClient(create_app(self.settings)) as client:
            bad_payload = client.post("/api/diagnoses", json={"age": -5})
            self.assertEqual(bad_payload.status_code, 422)

            unknown_patient = client.post(
                "/api/diagnoses",
                json={"patient_id": 9999, **SAMPLE_HIGH_RISK_PATIENT},
            )
            self.assertEqual(unknown_patient.status_code, 404)


if __name__ == "__main__":
    unittest.main(verbosity=2)
