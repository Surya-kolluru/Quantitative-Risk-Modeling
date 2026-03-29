# 📊 Publication-Grade Quantitative Risk Modeling Pipeline
**Bayesian Network & Monte Carlo Simulation Architecture**

![Python Version](https://img.shields.io/badge/python-3.9%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Build](https://img.shields.io/badge/build-passing-brightgreen)

This repository contains an end-to-end, mathematically rigorous quantitative risk estimation pipeline. It seamlessly extracts real historical macroscopic financial data, normalizes it across discrete mathematical distributions, evaluates the causal relationships via Directed Acyclic Graphs (Bayesian Networks), and deterministically simulates 100,000 empirical macroeconomic stress scenarios resulting in the portfolio's expected Value at Risk (VaR) and Conditional Value at Risk (CVaR).

## Architecture & Capabilities

1. **Automated Real Data Pipelines (`01`, `02`)**: Directly fetches exactly synced, 15-year historical trading indices (S&P 500, VIX, Bank Stocks) and macroscopic federal factors (GDP Growth, Unemployment Rate) from `yfinance` and the `FRED` API.
2. **Generative Operational Models (`03`)**: Constructs empirical internal risk loss factors utilizing standardized Log-Normal distributions.
3. **Mathematical Data Processing (`04`)**: Robust date and timezone harmonization parsing across varied macroscopic datasets.
4. **Bayesian Network Evaluation (`05`)**: Calculates conditional probability distributions (CPDs) across a defined structural DAG map utilizing Maximum Likelihood Estimation techniques.
5. **Monte Carlo Simulations (`06`)**: Leverages global random seed states (`RANDOM_SEED = 42`) strictly integrated via `config.py` to yield 100% reproducible statistical VaR equations.
6. **Rigorous DAG Verification (`07`)**: Executes K-Fold cross-validation against Bayesian Information Criterion (BIC) bounds to explicitly justify algorithmic correlation networks.
7. **Variance-Based Sensitivity Analysis (`08`)**: Produces Total and First-Order Sobol mathematical indices utilizing the `SALib` Saltelli sequencing extensions, isolating which factor quantitatively dictates the terminal tail-loss.
8. **Interactive Modeling Server (`09`)**: Spawns a fully responsive `Streamlit` computational dashboard allowing instant re-evaluation of hyper-variant Bayesian logic nodes.

---

## 🛠 Setup & Installation

The project strictly utilizes standard `pip` environments to guarantee total academic transparency and dependency integrity. 

```bash
# Clone the repository
git clone <your-repo-link>
cd <repo-directory>

# Initialize the Python Virtual Environment
python -m venv venv

# Activate Environment (Windows)
venv\Scripts\activate
# Activate Environment (Mac/Linux)
source venv/bin/activate

# Install strictly-pinned computational dependencies
pip install -r requirements.txt
```

### Authentication Environment
You must formulate an environmental proxy for API ingestion:
1. Replicate the provided `.env.example` into a core `.env` root file.
2. Store your active [FRED API Key](https://fred.stlouisfed.org/docs/api/api_key.html) inside without quotes.

---

## 🚀 Execution & Analytics

### Evaluating the Complete Pipeline 
You can run the full engine deterministically without mathematical collision errors via the master module orchestrator:
```bash
python run_all.py
```
This triggers all scripts sequentially across validation scopes, saving resulting structural figures into `results/figures/` and parameterization artifacts into `results/tables/`.

### Launching the Interactive Web UI
Evaluate mathematical volatility shifts natively via the interactive web server:
```bash
streamlit run 09_dashboard.py
```

### Static Analysis & Verification 
This repository conforms identically to PEP-8 deployment patterns.
```bash
# Execute mathematical unit checks and structural assertions
pytest tests/
# Analyze Static Types
mypy .
```

### 🐳 Deployment via Docker
For cloud architectures and independent verification reviews:
```bash
docker build -t quantitative-risk-engine .
docker run -p 8501:8501 quantitative-risk-engine
```
The architecture wraps elegantly to expose the Streamlit application continuously at `http://localhost:8501`.

---

*This codebase is maintained for academic and professional evaluation. Engineered dynamically using real macroeconomic time-series components.*
