import pandas as pd
import logging
from config import RAW_DATA_DIR, PROCESSED_DATA_DIR

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def load_and_fix_market_data(filepath: str, name: str) -> pd.DataFrame:
    """Load and format market data CSVs."""
    try:
        data = pd.read_csv(filepath, index_col=0, parse_dates=True)
        # Convert to UTC, remove time component to explicitly align with purely daily macro data
        data.index = pd.to_datetime(data.index, utc=True).normalize().tz_localize(None)
        logger.info(f"Loaded {name} data: {len(data)} rows.")
        return data
    except Exception as e:
        logger.error(f"Error loading {name} market data: {e}")
        raise


def main():
    logger.info("Starting data preprocessing...")

    # Market Data
    market_dir = RAW_DATA_DIR / "market_data"
    sp500 = load_and_fix_market_data(market_dir / "sp500_raw.csv", "S&P 500")
    vix = load_and_fix_market_data(market_dir / "vix_raw.csv", "VIX")

    sp500["Return"] = sp500["Adj Close"].pct_change()
    sp500["Volatility_30d"] = sp500["Return"].rolling(30).std()

    market_data = sp500[["Adj Close", "Return", "Volatility_30d"]].copy()
    market_data.columns = ["SP500_Price", "SP500_Return", "Market_Volatility"]
    market_data["VIX"] = vix["Adj Close"]
    market_data = market_data.dropna()

    # Macro Data
    macro_dir = RAW_DATA_DIR / "macro_data"

    def load_macro(name):
        return (
            pd.read_csv(macro_dir / f"{name}.csv", index_col=0, parse_dates=True)
            .resample("D")
            .ffill()
        )

    unemployment = load_macro("UNRATE")
    unemployment.columns = ["Unemployment_Rate"]

    gdp = load_macro("GDPC1")
    gdp["GDP_Growth"] = gdp["value"].pct_change(252)  # Approximate daily growth proxy

    delinquency = load_macro("DRCCLACBS")
    delinquency.columns = ["Delinquency_Rate"]

    fedfunds = load_macro("FEDFUNDS")
    fedfunds.columns = ["Fed_Funds_Rate"]

    # Operational Data
    op_path = RAW_DATA_DIR / "operational_risk" / "synthetic_losses.csv"
    if op_path.exists():
        op_risk = pd.read_csv(op_path, parse_dates=["date"]).set_index("date")
        op_loss_daily = op_risk.groupby(op_risk.index.date).agg({"loss_amount": "sum"})
        op_loss_daily.index = pd.to_datetime(op_loss_daily.index)

        full_date_range = pd.date_range(start="2010-01-01", end="2024-12-31", freq="D")
        op_loss_daily = op_loss_daily.reindex(full_date_range, fill_value=0)
        op_loss_daily.columns = ["Op_Loss_Daily"]
        op_loss_daily["Op_Loss_30d"] = op_loss_daily["Op_Loss_Daily"].rolling(30).sum()
    else:
        logger.warning("Operational risk data not found. Skipping.")
        op_loss_daily = pd.DataFrame()

    # Merge
    merged = market_data.copy()
    for df in [unemployment, gdp[["GDP_Growth"]], delinquency, fedfunds, op_loss_daily]:
        if not df.empty:
            merged = merged.join(df, how="left")

    merged = merged.ffill().dropna()

    if len(merged) == 0:
        logger.error(
            "Data integration resulted in 0 rows! Ensure market and macro data are populated."
        )
        raise ValueError("Integrated data is empty after dropping missing values.")

    # Derived Metrics
    merged["Credit_Risk_Index"] = (
        merged["Unemployment_Rate"] / merged["Unemployment_Rate"].mean()
    ) * 0.6 + (merged["Delinquency_Rate"] / merged["Delinquency_Rate"].mean()) * 0.4
    merged["Market_Stress"] = (merged["VIX"] / merged["VIX"].mean()) * 0.7 + (
        merged["Market_Volatility"] / merged["Market_Volatility"].mean()
    ) * 0.3

    out_file = PROCESSED_DATA_DIR / "integrated_risk_data.csv"
    merged.to_csv(out_file)
    logger.info(
        f"Preprocessing complete. Integrated data saved to {out_file} ({len(merged)} rows)"
    )


if __name__ == "__main__":
    main()
