"""Central configuration for GraftGuard AI."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
ARTIFACT_DIR = BASE_DIR / "artifacts"
INSTANCE_DIR = BASE_DIR / "instance"

RAW_CSV = DATA_DIR / "bone-marrow.csv"
NOTES_CSV = DATA_DIR / "clinical_notes.csv"
DB_PATH = INSTANCE_DIR / "graftguard.db"

# Clinical language model used as the text encoder (frozen, token-level embeddings).
CLINICAL_BERT = os.environ.get("GRAFTGUARD_BERT", "emilyalsentzer/Bio_ClinicalBERT")
MAX_TEXT_TOKENS = 384

SEED = 42
HIGH_RISK_THRESHOLD = 0.5
BORDERLINE_BAND = (0.4, 0.6)

# Optional generative LLM (Claude) for free-text extraction, explanations and case Q&A.
LLM_MODEL = os.environ.get("GRAFTGUARD_LLM_MODEL", "claude-opus-5")

MAX_UPLOAD_MB = 5
SECRET_KEY = os.environ.get("GRAFTGUARD_SECRET", "graftguard-dev-secret-change-me")
