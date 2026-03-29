import pytest
import numpy as np
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from importlib import import_module


def test_bayesian_model_functions_loaded():
    """Test if the script 05 functions load and network is acyclic."""
    mod = import_module("05_bayesian_network")
    assert hasattr(mod, "build_network_structure")
    model, edges = mod.build_network_structure()

    # Check DAG properties
    import networkx as nx

    assert nx.is_directed_acyclic_graph(model), "Bayesian Network contains cycles!"


def test_monte_carlo_var_cvar_math():
    """Test the VaR and CVaR mathematics."""
    mod = import_module("06_monte_carlo_simulation")

    # Generate some dummy losses explicitly uniform between 0 and 100
    dummy_losses = np.linspace(0, 100, 10001)  # 0 to 100 included

    # 95th Percentile VaR of uniform 0-100 is exactly 95
    var_95 = mod.calculate_var(dummy_losses, 0.95)
    assert np.isclose(var_95, 95.0), f"VaR_95 calculated erroneously as {var_95}"

    # Expected Shortfall (CVaR) average of tail (95 to 100) should be 97.5
    cvar_95 = mod.calculate_cvar(dummy_losses, var_95)
    assert np.isclose(cvar_95, 97.5)
