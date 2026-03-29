import pandas as pd
import logging
from fredapi import Fred
from config import FRED_API_KEY, RAW_DATA_DIR

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def download_fred_series(
    fred_client: Fred, series_id: str, name: str, start_date: str, output_path: str
):
    """Download a single series from FRED."""
    logger.info(f"Downloading {name} ({series_id})...")
    try:
        data = fred_client.get_series(series_id, observation_start=start_date)
        data.to_csv(output_path, header=["value"])
        logger.info(
            f"Successfully downloaded {len(data)} observations for {series_id}."
        )
    except Exception as e:
        logger.error(f"Failed to download {series_id}: {e}")
        raise


def main():
    if not FRED_API_KEY or FRED_API_KEY == "your_api_key_here":
        logger.error("FRED API Key is missing or invalid. Please check your .env file.")
        return

    fred = Fred(api_key=FRED_API_KEY)
    macro_data_dir = RAW_DATA_DIR / "macro_data"
    start_date = "2010-01-01"

    series_config = {
        "FEDFUNDS": "Federal Funds Rate",
        "GDPC1": "Real GDP",
        "UNRATE": "Unemployment Rate",
        "DRCCLACBS": "Credit Card Delinquency Rate",
        "DGS10": "10-Year Treasury Rate",
    }

    logger.info("Starting FRED data downloads...")
    for series_id, name in series_config.items():
        output_path = macro_data_dir / f"{series_id}.csv"
        download_fred_series(fred, series_id, name, start_date, str(output_path))

    logger.info("Macro data download complete.")


if __name__ == "__main__":
    main()
