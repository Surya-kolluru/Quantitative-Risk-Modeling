import yfinance as yf
import pandas as pd
import logging
from config import RAW_DATA_DIR

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def download_index_data(
    ticker: str, start_date: str, end_date: str, output_path: str
) -> pd.DataFrame:
    """Download market index data using yfinance."""
    logger.info(f"Downloading {ticker} data from {start_date} to {end_date}...")
    try:
        t = yf.Ticker(ticker)
        data = t.history(start=start_date, end=end_date)
        if len(data) == 0:
            raise ValueError(
                f"yfinance returned empty data for {ticker}. Check internet or yfinance version."
            )
        # history() returns adjusted data, so we duplicate Close to Adj Close for downstream logic
        if "Adj Close" not in data.columns:
            data["Adj Close"] = data["Close"]
        data.to_csv(output_path)
        logger.info(f"Successfully downloaded {len(data)} days of {ticker} data.")
        return data
    except Exception as e:
        logger.error(f"Failed to download {ticker}: {e}")
        raise


def download_bank_stocks(stocks: dict, start_date: str, end_date: str, output_dir: str):
    """Download data for a list of bank stocks."""
    logger.info("Downloading bank stocks...")
    for ticker, name in stocks.items():
        logger.info(f"Downloading {name} ({ticker})...")
        try:
            t = yf.Ticker(ticker)
            data = t.history(start=start_date, end=end_date)
            if "Adj Close" not in data.columns:
                data["Adj Close"] = data["Close"]
            data.to_csv(f"{output_dir}/{ticker}_raw.csv")
            logger.info(f"Successfully downloaded {ticker}.")
        except Exception as e:
            logger.error(f"Failed to download {ticker}: {e}")


def main():
    market_data_dir = RAW_DATA_DIR / "market_data"
    start_date = "2010-01-01"
    end_date = "2024-12-31"

    # Download S&P 500
    sp500_path = market_data_dir / "sp500_raw.csv"
    download_index_data("SPY", start_date, end_date, str(sp500_path))

    # Download VIX
    vix_path = market_data_dir / "vix_raw.csv"
    download_index_data("^VIX", start_date, end_date, str(vix_path))

    # Download Bank Stocks
    stocks = {
        "JPM": "JP Morgan",
        "BAC": "Bank of America",
        "GS": "Goldman Sachs",
        "C": "Citigroup",
        "WFC": "Wells Fargo",
    }
    download_bank_stocks(stocks, start_date, end_date, str(market_data_dir))

    logger.info("Market data download complete.")


if __name__ == "__main__":
    main()
