import pandas as pd
import os

print("=" * 70)
print("PERMANENTLY FIXING CSV FILES")
print("=" * 70)


def fix_csv_file(input_file, output_file, name):
    """Fix Yahoo Finance CSV with 3-row headers"""
    print(f"\nFixing {name}...")
    print(f"  Input: {input_file}")

    # Read raw CSV without any parsing
    raw = pd.read_csv(input_file, header=None)
    print(f"  Raw shape: {raw.shape}")
    print(f"  First 5 rows:\n{raw.head()}")

    # Row 0: Price, Close, High, Low, Open, Volume
    # Row 1: Ticker, ^GSPC, ^GSPC, ^GSPC, ^GSPC, ^GSPC
    # Row 2: Date, (blank), (blank), (blank), (blank), (blank)
    # Row 3+: Actual data

    # Extract headers from row 0
    headers = raw.iloc[0].tolist()
    headers[0] = "Date"  # First column is Date

    print(f"  Headers: {headers}")

    # Data starts from row 3 (index 3)
    data_rows = raw.iloc[3:].copy()
    data_rows.columns = headers

    # Set Date as index
    data_rows = data_rows.set_index("Date")
    data_rows.index = pd.to_datetime(data_rows.index)

    # Convert ALL columns to numeric (THIS IS THE CRITICAL FIX)
    print("  Converting to numeric...")
    for col in data_rows.columns:
        data_rows[col] = pd.to_numeric(data_rows[col], errors="coerce")

    # Rename Price to Adj Close
    if "Price" in data_rows.columns:
        data_rows = data_rows.rename(columns={"Price": "Adj Close"})
        print("  Renamed 'Price' to 'Adj Close'")

    # If no Adj Close, use Close
    if "Adj Close" not in data_rows.columns and "Close" in data_rows.columns:
        data_rows["Adj Close"] = data_rows["Close"]
        print("  Created 'Adj Close' from 'Close'")

    print(f"  Final shape: {data_rows.shape}")
    print(f"  Final columns: {list(data_rows.columns)}")
    print(f"  Data types:\n{data_rows.dtypes}")
    print(f"  Sample:\n{data_rows.head(2)}")

    # Save cleaned version
    data_rows.to_csv(output_file)
    print(f"  ✅ Saved: {output_file}")

    return data_rows


# Create directories
os.makedirs("data/raw/market_data", exist_ok=True)

# Fix S&P 500
sp500_clean = fix_csv_file(
    "data/raw/market_data/sp500_raw.csv",
    "data/raw/market_data/sp500_clean.csv",
    "S&P 500",
)

# Fix VIX
vix_clean = fix_csv_file(
    "data/raw/market_data/vix_raw.csv", "data/raw/market_data/vix_clean.csv", "VIX"
)

# Replace original files with cleaned versions
import shutil

print("\n" + "=" * 70)
print("REPLACING ORIGINAL FILES WITH CLEANED VERSIONS")
print("=" * 70)

shutil.copy(
    "data/raw/market_data/sp500_clean.csv", "data/raw/market_data/sp500_raw.csv"
)
print("✅ Replaced sp500_raw.csv with cleaned version")

shutil.copy("data/raw/market_data/vix_clean.csv", "data/raw/market_data/vix_raw.csv")
print("✅ Replaced vix_raw.csv with cleaned version")

print("\n" + "=" * 70)
print("✅ ALL CSV FILES FIXED!")
print("=" * 70)
print("\nNow run: python 04_data_preprocessing.py")
