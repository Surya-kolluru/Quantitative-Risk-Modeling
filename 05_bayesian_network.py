import pandas as pd
import numpy as np
from pgmpy.models import LinearGaussianBayesianNetwork
from sklearn.linear_model import LinearRegression
import networkx as nx
import matplotlib.pyplot as plt
import json
import logging
from config import PROCESSED_DATA_DIR, FIGURES_DIR, PLOT_DPI

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def load_data() -> pd.DataFrame:
    """Load preprocessed risk data."""
    data_path = PROCESSED_DATA_DIR / "integrated_risk_data.csv"
    try:
        data = pd.read_csv(data_path, index_col=0, parse_dates=True)
        logger.info(f"Data loaded: {len(data)} observations.")
        return data
    except FileNotFoundError:
        logger.error("Processed data not found. Run 04_data_preprocessing.py first.")
        raise


def build_network_structure() -> tuple[LinearGaussianBayesianNetwork, list]:
    """Define the Bayesian Network DAG."""
    edges = [
        ("VIX", "Market_Volatility"),
        ("GDP_Growth", "Market_Volatility"),
        ("Market_Volatility", "SP500_Return"),
        ("VIX", "SP500_Return"),
        ("Unemployment_Rate", "Delinquency_Rate"),
        ("GDP_Growth", "Delinquency_Rate"),
        ("VIX", "Delinquency_Rate"),
        ("VIX", "Op_Loss_30d"),
        ("Market_Volatility", "Op_Loss_30d"),
    ]
    model = LinearGaussianBayesianNetwork(edges)
    logger.info(
        f"Network structure created with {len(model.nodes())} nodes and {len(model.edges())} edges."
    )
    return model, edges


def fit_linear_cpd(data: pd.DataFrame, target: str, predictors: list) -> dict:
    """Fit a linear Gaussian CPD using linear regression."""
    X = data[predictors].values
    y = data[target].values
    lr = LinearRegression()
    lr.fit(X, y)

    y_pred = lr.predict(X)
    variance = np.var(y - y_pred)

    return {
        "intercept": float(lr.intercept_),
        "coefficients": dict(zip(predictors, [float(c) for c in lr.coef_])),
        "variance": float(variance),
        "r_squared": float(lr.score(X, y)),
    }


def fit_all_cpds(data: pd.DataFrame) -> dict:
    """Estimate parameters for all network nodes."""
    cpd_params = {}
    cpd_params["Market_Volatility"] = fit_linear_cpd(
        data, "Market_Volatility", ["VIX", "GDP_Growth"]
    )
    cpd_params["SP500_Return"] = fit_linear_cpd(
        data, "SP500_Return", ["Market_Volatility", "VIX"]
    )
    cpd_params["Delinquency_Rate"] = fit_linear_cpd(
        data, "Delinquency_Rate", ["Unemployment_Rate", "GDP_Growth", "VIX"]
    )
    cpd_params["Op_Loss_30d"] = fit_linear_cpd(
        data, "Op_Loss_30d", ["VIX", "Market_Volatility"]
    )

    logger.info("Fitted CPDs for all dependent nodes.")
    return cpd_params


def plot_network(model: LinearGaussianBayesianNetwork):
    """Visualize and save the network DAG."""
    fig, ax = plt.subplots(figsize=(16, 10))
    pos = {
        "VIX": (0, 4),
        "GDP_Growth": (2, 4),
        "Unemployment_Rate": (4, 4),
        "Market_Volatility": (0.5, 3),
        "Delinquency_Rate": (3.5, 3),
        "SP500_Return": (0.5, 2),
        "Op_Loss_30d": (2, 2),
    }

    node_colors = []
    for node in model.nodes():
        if node in ["VIX", "GDP_Growth", "Unemployment_Rate"]:
            node_colors.append("#FF6B6B")
        elif node in ["Market_Volatility", "SP500_Return"]:
            node_colors.append("#4ECDC4")
        elif node == "Delinquency_Rate":
            node_colors.append("#95E1D3")
        elif node == "Op_Loss_30d":
            node_colors.append("#F38181")
        else:
            node_colors.append("#AA96DA")

    nx.draw(
        model,
        pos,
        with_labels=True,
        node_color=node_colors,
        node_size=4000,
        font_size=9,
        font_weight="bold",
        font_color="white",
        arrows=True,
        arrowsize=20,
        arrowstyle="->",
        edge_color="gray",
        linewidths=2,
        width=2,
        ax=ax,
    )

    plt.title(
        "Bayesian Network Structure for Risk Assessment",
        fontsize=14,
        fontweight="bold",
        pad=20,
    )
    plt.tight_layout()

    plot_path = FIGURES_DIR / "bayesian_network_structure.png"
    plt.savefig(plot_path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close()
    logger.info(f"Network visualization saved to {plot_path}")


def main():
    logger.info("Starting Bayesian Network Construction...")
    data = load_data()
    model, edges = build_network_structure()
    cpd_params = fit_all_cpds(data)

    # Save CPDs
    cpd_path = PROCESSED_DATA_DIR / "cpd_parameters.json"
    with open(cpd_path, "w") as f:
        json.dump(cpd_params, f, indent=2)

    # Save network config
    network_config = {
        "edges": edges,
        "nodes": list(model.nodes()),
        "cpd_parameters": cpd_params,
        "constants": {"description": "BN for Integrated Risk Assessment"},
    }
    config_path = PROCESSED_DATA_DIR / "network_config.json"
    with open(config_path, "w") as f:
        json.dump(network_config, f, indent=2)

    logger.info("Network configs and CPDs saved successfully.")

    # Validate
    if nx.is_directed_acyclic_graph(model):
        logger.info("Validation passed: Network is a Directed Acyclic Graph.")
    else:
        logger.warning("Validation failed: Network contains cycles!")

    plot_network(model)
    logger.info("Bayesian Network construction complete.")


if __name__ == "__main__":
    main()
