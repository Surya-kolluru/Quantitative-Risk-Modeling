import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Base paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
RESULTS_DIR = BASE_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"

# Ensure directories exist
for d in [
    RAW_DATA_DIR / "market_data",
    RAW_DATA_DIR / "macro_data",
    PROCESSED_DATA_DIR,
    FIGURES_DIR,
    TABLES_DIR,
]:
    os.makedirs(d, exist_ok=True)

# API Keys
FRED_API_KEY = os.getenv("FRED_API_KEY")

# Simulation Parameters
RANDOM_SEED = 42
N_SCENARIOS = 100_000
PORTFOLIO_VALUE = 50_000_000
LOAN_PORTFOLIO = 30_000_000
LGD = 0.60

# Visualization Settings
PLOT_DPI = 300
