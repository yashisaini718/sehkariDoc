import os
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import Optional

BASE_DIR = Path(__file__).resolve().parent.parent

class Settings(BaseSettings):
    APP_NAME: str = "Hindi Gov Document Intelligence"
    APP_ENV: str = "development"
    DEBUG: bool = True
    HOST: str = "0.0.0.0"
    PORT: int = 8000

    # LLM Settings
    LLM_PROVIDER: str = "gemini"  # 'gemini', 'openai', or 'mock'
    GEMINI_API_KEY: Optional[str] = None
    OPENAI_API_KEY: Optional[str] = None
    LLM_MODEL: str = "gemini-2.5-flash"

    # OCR Settings
    TESSERACT_CMD: str = "tesseract"
    TESSERACT_LANG: str = "hin+eng"

    # Storage Paths
    DATABASE_URL: str = f"sqlite:///{BASE_DIR}/gov_documents.db"
    CHROMA_PERSIST_DIRECTORY: str = str(BASE_DIR / "chroma_db")
    UPLOAD_DIR: str = str(BASE_DIR / "uploads")

    # Safeguards & Confidence
    CONFIDENCE_THRESHOLD: float = 0.80
    SKEW_CORRECTION_ENABLED: bool = True
    MAX_FILE_SIZE_MB: int = 25

    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore"
    )

settings = Settings()

# Ensure required directories exist
os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
os.makedirs(settings.CHROMA_PERSIST_DIRECTORY, exist_ok=True)
