"""Caminhos e constantes do projeto."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
TLA_RAW_DIR = DATA_DIR / "tla_raw"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
SEED = 42
