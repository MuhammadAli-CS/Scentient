from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Read from environment variables (prefix SCENTIENT_) or a .env file."""

    model_config = SettingsConfigDict(env_prefix="SCENTIENT_", env_file=".env", extra="ignore")

    database_url: str = "postgresql+psycopg://scentient:scentient@localhost:5432/scentient"
    src_dir: Path = REPO_ROOT / "src"
    models_dir: Path = REPO_ROOT / "models"
    odor_csv: Path = REPO_ROOT / "data" / "odor_molecules.csv"  # training molecules and their descriptors
    cache_enabled: bool = True
    cache_size: int = 2048
    cors_origins: list[str] = ["http://localhost:5173", "http://localhost:8080"]
    log_level: str = "INFO"
    db_pool_size: int = 10
