"""Unit tests for subset_marginal contractivity tolerance handling."""

from __future__ import annotations

import torch


def test_contractivity_tolerance_boundary(monkeypatch):
    import final.evaluation.subset_marginal_runner as sm

    # Patch the expensive pieces so we can directly validate tolerance behavior.
    monkeypatch.setattr(sm, "_correlation_volume", lambda *_args, **_kwargs: 1.0)

    class DummyPre:
        # Attributes are accessed to build arguments even when functions are patched.
        dist_counts = None
        dist_exponents = None

    edge_weights = torch.empty(0)

    # Not contractive because it's within tolerance of 1.0
    monkeypatch.setattr(sm, "_weighted_dobrushin_norm_upper", lambda *_args, **_kwargs: 1.0 - 0.5e-6)
    cert = sm._select_lambda_and_bound_ingredients(  # type: ignore[attr-defined]
        n_vars=1,
        edge_weights=edge_weights,
        pre=DummyPre(),  # type: ignore[arg-type]  # Mock object
        lambda_candidates=(0.5,),
    )
    assert cert.local_bound_prefactor is None

    # Contractive when clearly below the boundary.
    monkeypatch.setattr(sm, "_weighted_dobrushin_norm_upper", lambda *_args, **_kwargs: 1.0 - 2e-6)
    cert = sm._select_lambda_and_bound_ingredients(  # type: ignore[attr-defined]
        n_vars=1,
        edge_weights=edge_weights,
        pre=DummyPre(),  # type: ignore[arg-type]  # Mock object
        lambda_candidates=(0.5,),
    )
    assert cert.local_bound_prefactor is not None
