# final/tests/conftest.py
"""Shared fixtures for final package tests."""

import pytest


@pytest.fixture
def tiny_nqueens_n():
    """Tiny N-Queens board size for unit tests."""
    return 3


@pytest.fixture(autouse=True)
def clear_tau_cache_fixture():
    """Clear tau cache before each test for isolation."""
    from final.domains import clear_tau_cache
    clear_tau_cache()
    yield
    clear_tau_cache()


@pytest.fixture
def cpu_device():
    """CPU device string."""
    return "cpu"


@pytest.fixture
def fast_test_params():
    """Fast test parameters for quick execution."""
    return {"n_sweeps": 5, "n_particles": 2}


def pytest_configure(config):
    """Configure custom markers."""
    config.addinivalue_line(
        "markers", "slow: marks tests as slow (deselect with '-m \"not slow\"')"
    )
