import pandas as pd
import numpy as np
import logging
from SALib.sample import saltelli
from SALib.analyze import sobol
import matplotlib.pyplot as plt
import json
from config import PROCESSED_DATA_DIR, TABLES_DIR, FIGURES_DIR, PLOT_DPI

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Need to import our simulation functions
from importlib import import_module

mc_sim = import_module("06_monte_carlo_simulation")


def run_sensitivity_analysis():
    """Run Sobol variance-based sensitivity analysis on total loss."""
    logger.info("Starting Advanced Sensitivity Analysis (Sobol)...")

    with open(PROCESSED_DATA_DIR / "network_config.json", "r") as f:
        config = json.load(f)

    data = pd.read_csv(
        PROCESSED_DATA_DIR / "integrated_risk_data.csv", index_col=0, parse_dates=True
    )

    # Define problem context
    problem = {
        "num_vars": 3,
        "names": ["VIX", "GDP_Growth", "Unemployment_Rate"],
        "bounds": [
            [10.0, 60.0],  # VIX realistically ranges 10 to 60 during stress
            [-0.05, 0.05],  # GDP growth ranges -5% to +5%
            [3.0, 10.0],  # Unemployment ranges 3% to 10%
        ],
    }

    # Generate samples using Saltelli's extension of Sobol sequence
    logger.info("Generating Saltelli parameter samples...")
    # N is base samples. True simulation size = N * (2D + 2). Using 64 for speed (512 evals).
    param_values = saltelli.sample(problem, 64, calc_second_order=True)
    
    logger.info(f"Generated {len(param_values)} hyper-parameter sets. Running model eval...")
    
    # Evaluate model for each parameter set
    total_losses = np.zeros(len(param_values))
    
    # Drastically reduce scenarios ONLY for the inner loop of sensitivity analysis
    config['num_scenarios'] = 1000 

    for i, params in enumerate(param_values):
        exogenous = pd.DataFrame(
            {
                "VIX": [params[0]],
                "GDP_Growth": [params[1]],
                "Unemployment_Rate": [params[2]],
            }
        )
        # Simulate deterministically avoiding internal noise for raw sensitivity
        res = mc_sim.run_simulation(config, exogenous)
        total_losses[i] = res["Total_Loss"].iloc[0]

    # Calculate Sobol indices
    logger.info("Calculating Variance-Based First-Order Sensitivity Indices...")
    Si = sobol.analyze(
        problem, total_losses, calc_second_order=True, print_to_console=False
    )

    # Save indices to CSV
    sobol_df = pd.DataFrame(
        {
            "Parameter": problem["names"],
            "S1 (First-Order)": Si["S1"],
            "ST (Total-Order)": Si["ST"],
        }
    )

    out_csv = TABLES_DIR / "sobol_sensitivity_indices.csv"
    sobol_df.to_csv(out_csv, index=False)
    logger.info(f"Saved numerical indices to {out_csv}")

    # Plot S1
    sobol_df.set_index("Parameter").plot(
        kind="bar",
        y=["S1 (First-Order)", "ST (Total-Order)"],
        figsize=(10, 6),
        colormap="Set2",
    )
    plt.title(
        "Sobol Variance-Based Sensitivity Analysis on Integrated Risk", fontsize=14
    )
    plt.ylabel("Sensitivity Index")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plot_path = FIGURES_DIR / "sobol_indices.png"
    plt.savefig(plot_path, dpi=PLOT_DPI)
    plt.close()

    logger.info(f"Visualizations saved to {plot_path}")


def main():
    run_sensitivity_analysis()


if __name__ == "__main__":
    main()
