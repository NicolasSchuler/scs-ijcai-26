"""Base class for constraint models with stochastic sampling support."""

import torch


class BaseConstraintModel:
    """Base class providing stochastic constraint sampling methods.

    Subclasses must set these attributes in __init__:
        device: torch.device
        total_constraints: int
        sampled_indices: torch.Tensor | None (initialize to None)
        scale_factor: float (initialize to 1.0)

    Subclasses must implement:
        free_energy(v: torch.Tensor) -> torch.Tensor
    """

    device: torch.device
    total_constraints: int
    sampled_indices: torch.Tensor | None
    scale_factor: float
    constraint_checks: int  # Counter for constraint evaluations

    def resample_instances(self, k: int, with_replacement: bool = False) -> None:
        """Sample k constraints for stochastic evaluation.

        Args:
            k: Number of constraints to sample
            with_replacement: If True, sample with replacement (matches paper's
                theoretical analysis). If False (default), sample without
                replacement (typically has better variance properties).
        """
        if self.total_constraints == 0:
            return

        k = min(k, self.total_constraints)

        if with_replacement:
            # Sample with replacement - matches paper's Bernstein analysis
            self.sampled_indices = torch.randint(
                0, self.total_constraints, (k,), device=self.device
            )
        else:
            # Sample without replacement - better variance (finite-population correction)
            perm = torch.randperm(self.total_constraints, device=self.device)[:k]
            self.sampled_indices = perm

        self.scale_factor = self.total_constraints / k
        if hasattr(self, "set_incident_sampled_indices"):
            self.set_incident_sampled_indices(None)

    def reset_sampling(self) -> None:
        """Reset to full constraint evaluation."""
        self.sampled_indices = None
        self.scale_factor = 1.0
        if hasattr(self, "set_incident_sampled_indices"):
            self.set_incident_sampled_indices(None)

    def reset_constraint_counter(self) -> None:
        """Reset the constraint check counter to zero."""
        self.constraint_checks = 0

    def get_constraint_checks(self) -> int:
        """Return the total number of constraint checks since last reset."""
        return getattr(self, "constraint_checks", 0)

    def _count_constraints(self, n_constraints: int) -> None:
        """Increment the constraint counter (call from free_energy)."""
        self.constraint_checks += n_constraints
