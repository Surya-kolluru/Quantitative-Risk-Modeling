import numpy as np
import pandas as pd
from scipy.stats import lognorm, genpareto
import matplotlib.pyplot as plt
import logging
from config import RAW_DATA_DIR, FIGURES_DIR, RANDOM_SEED, PLOT_DPI

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def generate_synthetic_losses(lambda_annual: int = 12, years: int = 15) -> pd.DataFrame:
    """Generate synthetic operational loss data simulating real banking risk."""
    np.random.seed(RANDOM_SEED)

    total_events = np.random.poisson(lambda_annual * years)
    logger.info(f"Generated {total_events} synthetic operational loss events.")

    # Dates
    start_date = pd.Timestamp("2010-01-01")
    end_date = pd.Timestamp("2024-12-31")
    date_range = (end_date - start_date).days
    event_dates = [
        start_date + pd.Timedelta(days=int(np.random.uniform(0, date_range)))
        for _ in range(total_events)
    ]
    event_dates.sort()

    # Severities (95% Lognormal, 5% Generalized Pareto)
    n_body = int(0.95 * total_events)
    body_losses = lognorm.rvs(s=2, scale=np.exp(10), size=n_body)

    n_tail = total_events - n_body
    tail_losses = genpareto.rvs(c=0.5, loc=500000, scale=1000000, size=n_tail)

    all_losses = np.concatenate([body_losses, tail_losses])
    np.random.shuffle(all_losses)

    # Categories
    event_types = [
        "Internal Fraud",
        "External Fraud",
        "Employment Practices",
        "Clients/Products/Business",
        "Damage to Physical Assets",
        "Business Disruption",
        "Execution/Delivery/Process",
    ]
    event_probs = [0.10, 0.25, 0.15, 0.20, 0.05, 0.10, 0.15]
    event_categories = np.random.choice(event_types, size=total_events, p=event_probs)

    df = pd.DataFrame(
        {"date": event_dates, "loss_amount": all_losses, "event_type": event_categories}
    )
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["quarter"] = df["date"].dt.quarter

    return df.sort_values("date").reset_index(drop=True)


def plot_operational_losses(df: pd.DataFrame, output_path: str):
    """Plot operational loss distributions."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    axes[0, 0].hist(
        df["loss_amount"] / 1e6, bins=50, edgecolor="black", color="steelblue"
    )
    axes[0, 0].set_title("Operational Loss Distribution ($M)")

    axes[0, 1].hist(
        np.log10(df["loss_amount"]), bins=50, edgecolor="black", color="coral"
    )
    axes[0, 1].set_title("Loss Distribution (Log10 Scale)")

    event_summary = df.groupby("event_type")["loss_amount"].sum() / 1e6
    event_summary.plot(kind="bar", ax=axes[1, 0], color="coral", edgecolor="black")
    axes[1, 0].set_title("Losses by Event Type")
    axes[1, 0].tick_params(axis="x", rotation=45)

    annual_losses = df.groupby("year")["loss_amount"].sum() / 1e6
    axes[1, 1].plot(
        annual_losses.index,
        annual_losses.values,
        marker="o",
        color="darkred",
        linewidth=2,
    )
    axes[1, 1].set_title("Annual Operational Losses ($M)")

    plt.tight_layout()
    plt.savefig(output_path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close()
    logger.info(f"Visualizations saved to {output_path}")


def main():
    logger.info("Starting operational data generation...")
    op_dir = RAW_DATA_DIR / "operational_risk"
    op_dir.mkdir(parents=True, exist_ok=True)

    op_df = generate_synthetic_losses()
    out_csv = op_dir / "synthetic_losses.csv"
    op_df.to_csv(out_csv, index=False)
    logger.info(f"Operational data saved to {out_csv}")

    plot_path = str(FIGURES_DIR / "operational_loss_distribution.png")
    plot_operational_losses(op_df, plot_path)


if __name__ == "__main__":
    main()
