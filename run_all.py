import os
import importlib
import logging
from config import BASE_DIR

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("PipelineRunner")


def run_module(module_name: str):
    """Dynamically import and run a project module's main function."""
    logger.info("=" * 70)
    logger.info(f"RUNNING: {module_name}")
    logger.info("=" * 70)

    try:
        mod = importlib.import_module(module_name)
        if hasattr(mod, "main"):
            mod.main()
        else:
            logger.warning(
                f"No main() function found in {module_name}. Executing script globally."
            )
        logger.info(f"✅ {module_name} completed successfully!\n")
    except Exception as e:
        logger.error(f"❌ ERROR: {module_name} failed with exception: {e}")
        raise


def main():
    logger.info("=" * 70)
    logger.info("FINANCIAL RISK BN-MC PROJECT - MASTER RUNNER")
    logger.info("=" * 70)

    # Change working directory to ensure paths in config.py resolve correctly
    os.chdir(BASE_DIR)

    # Modules to run in sequence
    modules_to_run = [
        "01_download_market_data",
        "02_download_macro_data",
        "03_generate_operational_data",
        "04_data_preprocessing",
        "05_bayesian_network",
        "06_monte_carlo_simulation",
        "07_model_validation",
        "08_sensitivity_analysis",
    ]

    for module in modules_to_run:
        run_module(module)

    logger.info("=" * 70)
    logger.info("🎉 ALL STEPS COMPLETED SUCCESSFULLY! 🎉")
    logger.info("=" * 70)
    logger.info("📁 Your results are in:")
    logger.info("   - data/processed/ (processed datasets)")
    logger.info("   - results/figures/ (visualizations)")
    logger.info("   - results/tables/ (risk metrics)")


if __name__ == "__main__":
    main()
