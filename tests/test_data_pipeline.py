import pytest
import pandas as pd
import numpy as np
import os
import sys

# Add parent directory to path so we can import project modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import DATA_DIR


def test_config_paths_exist():
    """Verify that configuration defines sensible directory paths that have been built."""
    assert DATA_DIR.exists()
    assert (DATA_DIR / "raw").exists()
    assert (DATA_DIR / "processed").exists()


def test_integrated_data_integrity():
    """Test if the generated integrated_risk_data.csv is structurally sound."""
    data_path = DATA_DIR / "processed" / "integrated_risk_data.csv"
    if not data_path.exists():
        pytest.skip("Integrated data not generated yet.")

    df = pd.read_csv(data_path, index_col=0, parse_dates=True)

    # Must have date index
    assert isinstance(df.index, pd.DatetimeIndex)

    # Check for core columns
    expected_cols = [
        "SP500_Return",
        "VIX",
        "GDP_Growth",
        "Unemployment_Rate",
        "Delinquency_Rate",
        "Op_Loss_30d",
    ]
    for col in expected_cols:
        assert col in df.columns, f"Missing critical column: {col}"

    # Must not have NaNs inside the series
    assert (
        df.isnull().sum().sum() == 0
    ), "Integrated data contains NaNs, which will break ML models."
