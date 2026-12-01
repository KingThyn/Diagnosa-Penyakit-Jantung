"""Application configuration loaded from environment variables or defaults."""

from functools import lru_cache
from pathlib import Path
import sys
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

if getattr(sys, "frozen", False):
    BUNDLE_DIR = Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
    DATA_DIR = Path(sys.executable).resolve().parent
else:
    BUNDLE_DIR = Path(__file__).resolve().parent.parent
    DATA_DIR = BUNDLE_DIR

PROJECT_DIR = BUNDLE_DIR
DEFAULT_SQLITE_URL = f"sqlite:///{(DATA_DIR / 'diagnosa.db').as_posix()}"


class Settings(BaseSettings):
    """Runtime settings for the Heart Disease Diagnosis backend."""

    app_title: str = "Heart Disease Diagnosis API"
    app_version: str = "1.0.0"
    database_url: str = Field(default=DEFAULT_SQLITE_URL)
    risk_threshold: float = Field(default=0.40, ge=0.0, le=1.0)
    model_path: Path = Field(default=BUNDLE_DIR / "otak_ai_jantung.joblib")
    scaler_path: Path = Field(default=BUNDLE_DIR / "timbangan_skala.joblib")
    cors_origins: str = Field(default="*")

    model_config = SettingsConfigDict(
        env_file=DATA_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    def cors_origin_list(self) -> list[str]:
        """Parse comma-separated CORS origins into a clean list."""
        origins = [item.strip() for item in self.cors_origins.split(",") if item.strip()]
        return origins or ["*"]


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
