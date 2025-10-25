
from __future__ import annotations
import os
from pathlib import Path
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()

@dataclass(frozen=True)
class Settings:
    app_title: str = os.getenv("APP_TITLE", "AI Model Insight Studio")
    mlflow_tracking_uri: str = os.getenv("MLFLOW_TRACKING_URI", "artifacts/runs")
    reports_dir: Path = Path(os.getenv("REPORTS_DIR", "artifacts/reports"))
    def ensure(self) -> None:
        Path(self.mlflow_tracking_uri).mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)

SETTINGS = Settings()
SETTINGS.ensure()
