"""Central configuration. Every value can be overridden with an environment variable."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))
MODEL_DIR = Path(os.getenv("MODEL_DIR", ROOT / "models"))
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{ROOT / 'predictions.db'}")
API_URL = os.getenv("API_URL", "http://localhost:8000")
SEED = int(os.getenv("SEED", "42"))

FRAUD_FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount", "Time"]
LIAR_COLUMNS = ["id", "label", "text", "subject", "speaker", "job", "state", "party",
                "bt", "f", "ht", "mt", "pf", "context"]
LIAR_FAKE = {"pants-fire", "false", "barely-true"}
LIAR_LABELS = ["pants-fire", "false", "barely-true", "half-true", "mostly-true", "true"]
