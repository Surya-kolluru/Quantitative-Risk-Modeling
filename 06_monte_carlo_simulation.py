import numpy as np
import pandas as pd
import json
import logging
import matplotlib.pyplot as plt
from config import (
    PROCESSED_DATA_DIR,
    TABLES_DIR,
    FIGURES_DIR,
    RANDOM_SEED,
    PLOT_DPI,
    N_SCENARIOS,
    PORTFOLIO_VALUE,
    LOAN_PORTFOLIO,
    LGD,
)

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Set global random seed immediately when module is loaded
np.random.seed(RANDOM_SEED)


def load_environment() -> tuple[dict, pd.DataFrame]:
    """Load configuration and required historical data."""
    try:
        with open(PROCESSED_DATA_DIR / "network_config.json", "r") as f:
            config = json.load(f)
        data = pd.read_csv(
            PROCESSED_DATA_DIR / "integrated_risk_data.csv",
            index_col=0,
            parse_dates=True,
        )
        return config, data
    except Exception as e:
        logger.error(f"Failed to load required data: {e}")
        raise


def sample_exogenous(data: pd.DataFrame, n_scenarios: int) -> pd.DataFrame:
    """Sample exogenous variables from fitted historical distributions."""
    vix_mean, vix_std = data["VIX"].mean(), data["VIX"].std()
    gdp_mean, gdp_std = data["GDP_Growth"].mean(), data["GDP_Growth"].std()
    unemp_mean, unemp_std = (
        data["Unemployment_Rate"].mean(),
        data["Unemployment_Rate"].std(),
    )

    exogenous = pd.DataFrame(
        {
            "VIX": np.random.normal(vix_mean, vix_std, n_scenarios),
            "GDP_Growth": np.random.normal(gdp_mean, gdp_std, n_scenarios),
            "Unemployment_Rate": np.random.normal(unemp_mean, unemp_std, n_scenarios),
        }
    )

    exogenous["VIX"] = exogenous["VIX"].clip(10, 80)
    exogenous["GDP_Growth"] = exogenous["GDP_Growth"].clip(-0.10, 0.10)
    exogenous["Unemployment_Rate"] = exogenous["Unemployment_Rate"].clip(3, 15)
    return exogenous


def calculate_market_volatility(
    vix: np.ndarray, gdp: np.ndarray, params: dict
) -> np.ndarray:
    mean = (
        params["intercept"]
        + params["coefficients"]["VIX"] * vix
        + params["coefficients"]["GDP_Growth"] * gdp
    )
    return mean + np.random.normal(0, np.sqrt(params["variance"]), len(vix))


def calculate_sp500_return(
    market_vol: np.ndarray, vix: np.ndarray, params: dict
) -> np.ndarray:
    mean = (
        params["intercept"]
        + params["coefficients"]["Market_Volatility"] * market_vol
        + params["coefficients"]["VIX"] * vix
    )
    return mean + np.random.normal(0, np.sqrt(params["variance"]), len(vix))


def calculate_delinquency_rate(
    unemp: np.ndarray, gdp: np.ndarray, vix: np.ndarray, params: dict
) -> np.ndarray:
    mean = (
        params["intercept"]
        + params["coefficients"]["Unemployment_Rate"] * unemp
        + params["coefficients"]["GDP_Growth"] * gdp
        + params["coefficients"]["VIX"] * vix
    )
    return np.maximum(
        mean + np.random.normal(0, np.sqrt(params["variance"]), len(vix)), 0
    )


def calculate_op_loss(
    vix: np.ndarray, market_vol: np.ndarray, params: dict
) -> np.ndarray:
    mean = (
        params["intercept"]
        + params["coefficients"]["VIX"] * vix
        + params["coefficients"]["Market_Volatility"] * market_vol
    )
    log_mean = np.log(np.maximum(mean, 1))
    return np.random.lognormal(log_mean, 1.5)


def run_simulation(config: dict, exogenous: pd.DataFrame) -> pd.DataFrame:
    """Propagate values through the network to calculate final losses."""
    cpd = config["cpd_parameters"]
    results = exogenous.copy()

    results["Market_Volatility"] = calculate_market_volatility(
        results["VIX"].values, results["GDP_Growth"].values, cpd["Market_Volatility"]
    )
    results["SP500_Return"] = calculate_sp500_return(
        results["Market_Volatility"].values, results["VIX"].values, cpd["SP500_Return"]
    )
    results["Delinquency_Rate"] = calculate_delinquency_rate(
        results["Unemployment_Rate"].values,
        results["GDP_Growth"].values,
        results["VIX"].values,
        cpd["Delinquency_Rate"],
    )
    results["Op_Loss_30d"] = calculate_op_loss(
        results["VIX"].values, results["Market_Volatility"].values, cpd["Op_Loss_30d"]
    )

    results["Market_Loss"] = results["SP500_Return"] * PORTFOLIO_VALUE
    results["Credit_Loss"] = results["Delinquency_Rate"] / 100 * LGD * LOAN_PORTFOLIO
    results["Operational_Loss"] = results["Op_Loss_30d"]
    results["Total_Loss"] = (
        results["Market_Loss"] + results["Credit_Loss"] + results["Operational_Loss"]
    )

    return results


def calculate_var(losses: np.ndarray, confidence: float) -> float:
    return np.percentile(losses, confidence * 100)


def calculate_cvar(losses: np.ndarray, var: float) -> float:
    tail = losses[losses >= var]
    return np.mean(tail) if len(tail) > 0 else var


def plot_results(results: pd.DataFrame, risk_metrics: dict, simple_var_95: float):
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    var95, cvar95 = risk_metrics["VaR_95"], risk_metrics["CVaR_95"]

    # Plot 1
    axes[0, 0].hist(
        results["Total_Loss"] / 1e6,
        bins=100,
        edgecolor="black",
        alpha=0.7,
        color="steelblue",
    )
    axes[0, 0].axvline(
        var95 / 1e6,
        color="red",
        linestyle="--",
        linewidth=2,
        label=f"VaR₉₅: ${var95/1e6:.2f}M",
    )
    axes[0, 0].axvline(
        cvar95 / 1e6,
        color="darkred",
        linestyle="--",
        linewidth=2,
        label=f"CVaR₉₅: ${cvar95/1e6:.2f}M",
    )
    axes[0, 0].set_title("Total Loss Distribution", fontsize=14, fontweight="bold")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # Plot 2
    loss_comp = results[["Market_Loss", "Credit_Loss", "Operational_Loss"]] / 1e6
    loss_comp.boxplot(ax=axes[0, 1])
    axes[0, 1].set_title("Loss by Component", fontsize=14, fontweight="bold")

    # Plot 3
    axes[1, 0].bar(
        ["Simple Addition", "BN-MC Model"],
        [simple_var_95 / 1e6, var95 / 1e6],
        color=["lightcoral", "darkgreen"],
    )
    axes[1, 0].set_title("VaR₉₅ Comparison", fontsize=14, fontweight="bold")

    # Plot 4
    cutoff = np.percentile(results["Total_Loss"], 95)
    tail = results[results["Total_Loss"] >= cutoff]["Total_Loss"] / 1e6
    axes[1, 1].hist(tail, bins=50, edgecolor="black", alpha=0.7, color="darkred")
    axes[1, 1].set_title("Tail Risk", fontsize=14, fontweight="bold")

    plt.tight_layout()
    plot_path = FIGURES_DIR / "simulation_results.png"
    plt.savefig(plot_path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close()
    logger.info(f"Visualizations saved to {plot_path}")


def main():
    logger.info("Starting Monte Carlo Simulation...")
    config, data = load_environment()

    exogenous = sample_exogenous(data, N_SCENARIOS)
    results = run_simulation(config, exogenous)
    logger.info(f"Simulation of {N_SCENARIOS} scenarios complete.")

    risk_metrics = {}
    for conf in [0.90, 0.95, 0.99]:
        var = calculate_var(results["Total_Loss"].values, conf)
        cvar = calculate_cvar(results["Total_Loss"].values, var)
        risk_metrics[f"VaR_{int(conf*100)}"] = var
        risk_metrics[f"CVaR_{int(conf*100)}"] = cvar

    simple_var95 = (
        calculate_var(results["Market_Loss"].values, 0.95)
        + calculate_var(results["Credit_Loss"].values, 0.95)
        + calculate_var(results["Operational_Loss"].values, 0.95)
    )

    underestimate = ((risk_metrics["VaR_95"] - simple_var95) / simple_var95) * 100
    logger.info(f"Integrated VaR 95: ${risk_metrics['VaR_95']/1e6:.2f}M")
    logger.info(f"Traditional VaR 95: ${simple_var95/1e6:.2f}M")
    logger.info(f"Traditional methods underestimate risk by {underestimate:.1f}%")

    # Save
    pd.DataFrame([risk_metrics]).to_csv(TABLES_DIR / "risk_metrics.csv", index=False)
    results[
        ["Total_Loss", "Market_Loss", "Credit_Loss", "Operational_Loss"]
    ].describe().to_csv(TABLES_DIR / "loss_statistics.csv")

    plot_results(results, risk_metrics, simple_var95)
    logger.info("Simulation outputs saved successfully.")


if __name__ == "__main__":
    main()
