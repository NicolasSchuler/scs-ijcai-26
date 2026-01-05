"""Parallel Energy Minimization (PEM) sampler.

Implements Algorithm 1 of Oarga & Du (2025) for particle-based minimization of
composed energy landscapes. Similar to Parallel Tempering but leverages gradient
updates + resampling instead of temperature ladders.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from .logging_setup import get_logger

logger = get_logger(__name__)


def compute_energy_gradient(model, states: torch.Tensor) -> torch.Tensor:
    """Compute gradient of energy with respect to states.

    Uses automatic differentiation to compute ∂E/∂x for each state.

    Args:
        model: Energy model with free_energy(states) method
        states: State tensor of shape (batch, state_dim)

    Returns:
        Gradient tensor of same shape as states
    """
    states = states.clone().requires_grad_(True)

    # Compute energy
    energy = model.free_energy(states)

    # Sum energies across batch for gradient computation
    total_energy = energy.sum()

    # Compute gradient
    total_energy.backward()

    return states.grad

__all__ = [
    "ParallelEnergyMinimizationSampler",
    "ClassRBMWithClampedLabel",
    "initialize_parallel_energy_minimization",
    "solve_with_parallel_energy_minimization",
]


class ClassRBMWithClampedLabel:
    """
    Wrapper for ClassRBM that clamps the label during energy computation.

    This enables using PEM (Parallel Energy Minimization) with ClassRBM by
    providing a standard free_energy(v) interface that internally uses the
    clamped label.

    Example:
        >>> from src.class_rbm import ClassRBM
        >>> from src.parallel_energy_minimization import ClassRBMWithClampedLabel
        >>>
        >>> rbm = ClassRBM(n_visible_data=10, n_labels=2, n_hidden=5, device="cpu")
        >>> label = torch.tensor([[0.0, 1.0]])  # Clamp to "valid" class
        >>> wrapper = ClassRBMWithClampedLabel(rbm, clamped_label=label)
        >>>
        >>> # Now PEM can use wrapper.free_energy(v_data)
        >>> v_data = torch.randn(32, 10)
        >>> energy = wrapper.free_energy(v_data)  # (32,)

    Args:
        rbm: The ClassRBM instance to wrap
        clamped_label: One-hot label to clamp during energy computation (1, n_labels)
    """

    def __init__(self, rbm: "ClassRBM", clamped_label: torch.Tensor) -> None:  # noqa: F821
        self.rbm = rbm
        self.clamped_label = clamped_label
        # Expose n_visible as the data-only dimension for PEM
        self.n_visible = rbm.n_visible_data
        self.device = rbm.device

    def free_energy(self, v_data: torch.Tensor) -> torch.Tensor:
        """
        Compute free energy with clamped label.

        Args:
            v_data: Visible data (batch_size, n_visible_data)

        Returns:
            Free energy per sample (batch_size,)
        """
        batch_size = v_data.size(0)
        # Expand clamped label to match batch size
        label = self.clamped_label.expand(batch_size, -1)
        return self.rbm.free_energy(v_data, label)

    def __getattr__(self, name: str):
        """Forward attribute access to wrapped RBM.

        Guards against infinite recursion if 'rbm' is not yet set (e.g., during unpickling).
        """
        # Prevent infinite recursion if rbm is not set
        if name in ("rbm", "clamped_label", "n_visible", "device"):
            raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")
        return getattr(self.rbm, name)


def _as_tensor_list(values: Sequence[float]) -> torch.Tensor:
    if not values:
        return torch.tensor([])
    return torch.tensor(values, dtype=torch.float32)


def _resolve_noise_value(
    step: int,
    noise_schedule: float | Sequence[float] | torch.Tensor | Callable[[int], float] | None,
    base_noise: float,
) -> float:
    if noise_schedule is None:
        return float(base_noise)
    if isinstance(noise_schedule, torch.Tensor):
        if noise_schedule.numel() == 0:
            return float(base_noise)
        idx = min(step, noise_schedule.shape[0] - 1)
        return float(noise_schedule[idx].item())
    if isinstance(noise_schedule, Sequence):
        if len(noise_schedule) == 0:
            return float(base_noise)
        idx = min(step, len(noise_schedule) - 1)
        return float(noise_schedule[idx])
    if callable(noise_schedule):
        return float(noise_schedule(step))
    return float(noise_schedule)


@dataclass
class _ResampleDiagnostics:
    total_resamples: int = 0
    ess_history: list[float] | None = None
    resample_steps: list[int] | None = None
    noise_history: list[float] | None = None
    last_resample_indices: torch.Tensor | None = None
    last_weights: torch.Tensor | None = None
    last_counts: torch.Tensor | None = None

    def __post_init__(self) -> None:
        self.ess_history = []
        self.resample_steps = []
        self.noise_history = []

    def reset(self) -> None:
        self.total_resamples = 0
        self.ess_history = []
        self.resample_steps = []
        self.noise_history = []
        self.last_resample_indices = None
        self.last_weights = None
        self.last_counts = None


class ParallelEnergyMinimizationSampler:
    """Particle-based sampler implementing PEM gradient + resampling updates.

    Supports two step orderings:
    - "gradient_first" (default): Gradient → Resample → Noise (original implementation)
    - "resample_first" (paper): Resample → Noise → Gradient (Algorithm 1 from Oarga & Du 2025)

    The paper's "resample_first" order follows Sequential Monte Carlo (SMC) principles:
    1. Selection (resample): Concentrate particles on promising regions
    2. Mutation (noise + gradient): Let each particle independently explore

    This is better for multimodal problems like N-Queens where you want particles
    to independently explore different valid solution basins.
    """

    def __init__(
        self,
        *,
        lr: float = 0.1,
        resample_every: int | None = 1,
        noise_std: float = 0.0,
        resample_temperature: float = 1.0,
        device: str | torch.device = "cpu",
        ess_epsilon: float = 1e-12,
        step_order: str = "gradient_first",
    ) -> None:
        if lr < 0:
            raise ValueError(f"lr must be >= 0, got {lr}")
        if resample_every is not None and resample_every < 1:
            raise ValueError("resample_every must be >= 1 or None")
        if noise_std < 0:
            raise ValueError("noise_std must be >= 0")
        if resample_temperature <= 0:
            raise ValueError("resample_temperature must be > 0")
        if ess_epsilon <= 0:
            raise ValueError("ess_epsilon must be > 0")
        if step_order not in ("gradient_first", "resample_first"):
            raise ValueError(f"step_order must be 'gradient_first' or 'resample_first', got {step_order}")

        self.lr = float(lr)
        self.resample_every = resample_every
        self.base_noise_std = float(noise_std)
        self.resample_temperature = float(resample_temperature)
        self.device = torch.device(device) if isinstance(device, str) else device
        self.ess_epsilon = float(ess_epsilon)
        self.step_order = step_order

        self._diagnostics = _ResampleDiagnostics()
        self._last_particles: torch.Tensor | None = None
        self._last_energies: torch.Tensor | None = None

        logger.info(
            "ParallelEnergyMinimizationSampler initialized: lr=%.4f, resample_every=%s, noise_std=%.4f, step_order=%s",
            self.lr,
            "None" if resample_every is None else resample_every,
            self.base_noise_std,
            self.step_order,
        )

    def sample(
        self,
        model: nn.Module,
        initial_state: torch.Tensor,
        *,
        num_steps: int,
        noise_schedule: float | Sequence[float] | torch.Tensor | Callable[[int], float] | None = None,
        return_best: bool = False,
        clamped_visible: dict[int, float] | None = None,
        stochastic_sample_size: int | None = None,
    ) -> torch.Tensor:
        if num_steps < 1:
            raise ValueError(f"num_steps must be >= 1, got {num_steps}")
        if initial_state.dim() != 2:
            raise ValueError(
                "initial_state must be 2D tensor of shape (n_particles, n_visible), " f"got {initial_state.shape}"
            )

        # Fix: Transfer directly to model_device to avoid double device transfer
        model_device = getattr(model, "device", self.device)
        model_device = torch.device(model_device) if isinstance(model_device, str) else model_device
        states = initial_state.to(model_device).clone()
        n_particles, n_visible = states.shape

        # Precompute clamped indices/values for vectorized clamping (Performance Fix)
        clamped_indices: list[int] | None = None
        clamped_values: torch.Tensor | None = None
        if clamped_visible:
            clamped_indices = list(clamped_visible.keys())
            clamped_values = torch.tensor(
                list(clamped_visible.values()), device=model_device, dtype=states.dtype
            )

        # Check for stochastic constraint sampling support
        composed_blocks = getattr(model, "composed_blocks", None)
        if stochastic_sample_size is not None and composed_blocks is None:
            logger.warning(
                "stochastic_sample_size=%d specified but model has no composed_blocks; ignoring",
                stochastic_sample_size,
            )

        for step in range(num_steps):
            # Trigger stochastic constraint resampling if enabled
            if stochastic_sample_size is not None and composed_blocks is not None:
                composed_blocks.resample_instances(k=stochastic_sample_size)

            if self.step_order == "gradient_first":
                # Original implementation: Gradient → Resample → Noise
                states = self._gradient_first_step(
                    model, states, step, n_particles, noise_schedule, clamped_indices, clamped_values
                )
            else:
                # Paper's Algorithm 1: Resample → Noise → Gradient
                states = self._resample_first_step(
                    model, states, step, n_particles, noise_schedule, clamped_indices, clamped_values
                )

        self._last_particles = states.detach().clone()
        if return_best:
            with torch.inference_mode():
                # Always recompute energies for the final state to ensure consistency,
                # as _last_energies may be stale due to resampling or noise addition.
                energies = model.free_energy(states)
                best_idx = torch.argmin(energies)
                return states[best_idx].detach()
        return states.detach()

    def _should_resample(self, step: int) -> bool:
        if self.resample_every is None:
            return False
        return (step + 1) % self.resample_every == 0

    def _resample(
        self,
        states: torch.Tensor,
        energies: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        weights = torch.softmax(-energies / self.resample_temperature, dim=0)
        indices = torch.multinomial(weights, num_samples=states.shape[0], replacement=True)
        resampled_states = states[indices]
        resampled_energies = energies[indices]
        return resampled_states, resampled_energies, weights, indices

    def _gradient_first_step(
        self,
        model: nn.Module,
        states: torch.Tensor,
        step: int,
        n_particles: int,
        noise_schedule: float | Sequence[float] | torch.Tensor | Callable[[int], float] | None,
        clamped_indices: list[int] | None,
        clamped_values: torch.Tensor | None,
    ) -> torch.Tensor:
        """Original implementation: Gradient → Resample → Noise."""
        # 1. Gradient step (detach to prevent gradient accumulation across steps)
        grad = compute_energy_gradient(model, states)
        states = (states - self.lr * grad).detach()

        # Vectorized clamping (Performance Fix)
        if clamped_indices is not None and clamped_values is not None:
            states[:, clamped_indices] = clamped_values

        # 2. Compute energies (after gradient)
        with torch.inference_mode():
            energies = model.free_energy(states)
        self._last_energies = energies.detach().clone()

        # 3. Resample based on post-gradient energies
        if self._should_resample(step):
            states, energies, weights, indices = self._resample(states, energies)
            self._record_resample_diagnostics(step, n_particles, weights, indices)

            # 4. Add noise (after resampling)
            noise_std = _resolve_noise_value(step, noise_schedule, self.base_noise_std)
            if noise_std < 0:
                raise ValueError("noise schedule produced negative noise_std")
            if noise_std > 0:
                noise = torch.randn_like(states) * noise_std
                states = states + noise
                # Vectorized clamping after noise (Performance Fix)
                if clamped_indices is not None and clamped_values is not None:
                    states[:, clamped_indices] = clamped_values
                self._diagnostics.noise_history.append(noise_std)
            else:
                self._diagnostics.noise_history.append(0.0)
        else:
            self._diagnostics.last_resample_indices = None
            self._diagnostics.last_weights = None
            self._diagnostics.last_counts = None

        return states

    def _resample_first_step(
        self,
        model: nn.Module,
        states: torch.Tensor,
        step: int,
        n_particles: int,
        noise_schedule: float | Sequence[float] | torch.Tensor | Callable[[int], float] | None,
        clamped_indices: list[int] | None,
        clamped_values: torch.Tensor | None,
    ) -> torch.Tensor:
        """Paper's Algorithm 1 (Oarga & Du 2025): Resample → Noise → Gradient.

        This order follows Sequential Monte Carlo (SMC) principles:
        1. Selection (resample): Concentrate particles on promising regions FIRST
        2. Mutation (noise + gradient): Each duplicate independently explores

        Better for multimodal problems like N-Queens where you want particles
        to independently explore different valid solution basins.
        """
        # 1. Compute energies for current states (before any modification)
        with torch.inference_mode():
            energies = model.free_energy(states)
        self._last_energies = energies.detach().clone()

        # 2. Resample based on CURRENT energies (before gradient!)
        if self._should_resample(step):
            states, energies, weights, indices = self._resample(states, energies)
            self._record_resample_diagnostics(step, n_particles, weights, indices)

            # 3. Add noise BEFORE gradient (creates diversity from good positions)
            noise_std = _resolve_noise_value(step, noise_schedule, self.base_noise_std)
            if noise_std < 0:
                raise ValueError("noise schedule produced negative noise_std")
            if noise_std > 0:
                noise = torch.randn_like(states) * noise_std
                states = states + noise
                self._diagnostics.noise_history.append(noise_std)
            else:
                self._diagnostics.noise_history.append(0.0)
        else:
            self._diagnostics.last_resample_indices = None
            self._diagnostics.last_weights = None
            self._diagnostics.last_counts = None

        # 4. Gradient step LAST (each noised duplicate independently explores)
        # Detach to prevent gradient accumulation across steps
        grad = compute_energy_gradient(model, states)
        states = (states - self.lr * grad).detach()

        # Vectorized clamping (Performance Fix)
        if clamped_indices is not None and clamped_values is not None:
            states[:, clamped_indices] = clamped_values

        return states

    def _record_resample_diagnostics(
        self, step: int, n_particles: int, weights: torch.Tensor, indices: torch.Tensor
    ) -> None:
        """Record diagnostics for a resampling step.

        Note: Tensors are kept on their original device to avoid GPU→CPU sync stalls.
        CPU transfer is deferred to get_diagnostics() when the user requests them.
        """
        ess = 1.0 / (torch.sum(weights.pow(2)) + self.ess_epsilon)
        self._diagnostics.total_resamples += 1
        self._diagnostics.ess_history.append(float(ess.item()))
        self._diagnostics.resample_steps.append(step + 1)
        # Keep on device - defer CPU transfer to get_diagnostics() (Performance Fix)
        self._diagnostics.last_resample_indices = indices.detach()
        self._diagnostics.last_weights = weights.detach()
        counts = torch.bincount(indices, minlength=n_particles)
        self._diagnostics.last_counts = counts.detach()

    def _maybe_to_cpu(self, tensor: torch.Tensor | None) -> torch.Tensor | None:
        """Transfer tensor to CPU if not None, handling both GPU and CPU tensors."""
        if tensor is None:
            return None
        return tensor.cpu() if tensor.device.type != "cpu" else tensor

    def get_diagnostics(self) -> dict[str, Any]:
        # Transfer tensors to CPU here (deferred from _record_resample_diagnostics)
        return {
            "total_resamples": self._diagnostics.total_resamples,
            "ess_history": _as_tensor_list(self._diagnostics.ess_history or []),
            "resample_steps": list(self._diagnostics.resample_steps or []),
            "noise_history": list(self._diagnostics.noise_history or []),
            "last_resample_indices": self._maybe_to_cpu(self._diagnostics.last_resample_indices),
            "last_weights": self._maybe_to_cpu(self._diagnostics.last_weights),
            "last_counts": self._maybe_to_cpu(self._diagnostics.last_counts),
            "last_particles": self._maybe_to_cpu(self._last_particles),
            "last_energies": self._maybe_to_cpu(self._last_energies),
        }

    def reset_diagnostics(self) -> None:
        self._diagnostics.reset()
        self._last_particles = None
        self._last_energies = None

    def __repr__(self) -> str:  # pragma: no cover - repr is simple
        return (
            "ParallelEnergyMinimizationSampler("  # noqa: E501
            f"lr={self.lr:.4f}, resample_every={self.resample_every}, noise_std={self.base_noise_std:.4f}, "
            f"resample_temperature={self.resample_temperature:.2f}, step_order={self.step_order!r})"
        )


def initialize_parallel_energy_minimization(
    rbm: nn.Module,
    pem_config: "ParallelEnergyMinimizationConfig",  # type: ignore[name-defined]
) -> None:
    """Attach PEM sampler to RBM if enabled."""

    if not pem_config.enabled:
        if hasattr(rbm, "use_parallel_energy_minimization"):
            setattr(rbm, "use_parallel_energy_minimization", False)
        setattr(rbm, "_pem_sampler", None)
        logger.debug("%s: PEM disabled via config", rbm.__class__.__name__)
        return

    if not hasattr(rbm, "free_energy"):
        raise TypeError(f"{rbm.__class__.__name__} must implement free_energy for PEM sampling")

    v_test = torch.zeros(2, getattr(rbm, "n_visible", 1), device=getattr(rbm, "device", "cpu"))
    with torch.inference_mode():
        supports_temperature = True
        try:
            e_t1 = rbm.free_energy(v_test, temperature=1.0)
            e_t2 = rbm.free_energy(v_test, temperature=2.0)
        except TypeError:
            supports_temperature = False
            e_t1 = rbm.free_energy(v_test)
            e_t2 = e_t1

        if supports_temperature:
            if e_t1.shape != e_t2.shape or not torch.allclose(e_t1, e_t2, rtol=1e-4, atol=1e-4):
                raise RuntimeError(
                    f"{rbm.__class__.__name__}.free_energy must return raw energies independent of temperature for PEM"
                )

    sampler = ParallelEnergyMinimizationSampler(
        lr=pem_config.lr,
        resample_every=pem_config.resample_every,
        noise_std=pem_config.noise_std,
        resample_temperature=pem_config.resample_temperature,
        device=getattr(rbm, "device", "cpu"),
    )

    setattr(rbm, "_pem_sampler", sampler)
    setattr(rbm, "use_parallel_energy_minimization", True)
    logger.info("%s: Parallel Energy Minimization enabled", rbm.__class__.__name__)


def solve_with_parallel_energy_minimization(
    *,
    model: nn.Module,
    n_particles: int = 128,
    n_steps: int = 50,
    lr: float = 0.1,
    resample_every: int | None = 1,
    noise_std: float = 0.0,
    resample_temperature: float = 1.0,
    step_order: str = "resample_first",
    device: str | torch.device | None = None,
    initial_state: torch.Tensor | None = None,
    clamped_visible: dict[int, float] | None = None,
    # Stochastic constraint sampling
    stochastic_sample_size: int | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """High-level helper to run PEM on an RBM-like model.

    Args:
        model: RBM-like model with free_energy method
        n_particles: Number of particles to sample
        n_steps: Number of PEM iterations
        lr: Learning rate for gradient descent
        resample_every: Resample every N steps (None to disable)
        noise_std: Noise standard deviation for exploration
        resample_temperature: Temperature for importance weighting
        step_order: Step ordering - "resample_first" (paper's Algorithm 1) or
                   "gradient_first" (original implementation)
        device: Device to run on
        initial_state: Optional initial particle states
        clamped_visible: Optional dict of visible indices to clamp

    Returns:
        Tuple of (particles, diagnostics)
    """
    if device is None:
        device = getattr(model, "device", torch.device("cpu"))
    elif isinstance(device, str):
        device = torch.device(device)

    sampler = ParallelEnergyMinimizationSampler(
        lr=lr,
        resample_every=resample_every,
        noise_std=noise_std,
        resample_temperature=resample_temperature,
        step_order=step_order,
        device=device,
    )

    if initial_state is None:
        n_visible = getattr(model, "n_visible", None)
        if n_visible is None:
            raise AttributeError(
                f"{model.__class__.__name__} has no 'n_visible' attribute; "
                "provide initial_state explicitly or ensure model has n_visible"
            )
        initial_state = torch.rand(n_particles, n_visible, device=device)
    else:
        if initial_state.shape[0] != n_particles:
            raise ValueError(
                f"initial_state first dimension ({initial_state.shape[0]}) does not match n_particles ({n_particles})"
            )
        initial_state = initial_state.to(device)

    logger.info(
        "Running PEM sampling with n_particles=%d, n_steps=%d, lr=%.3f, resample_every=%s, step_order=%s",
        n_particles,
        n_steps,
        lr,
        resample_every,
        step_order,
    )

    particles = sampler.sample(
        model=model,
        initial_state=initial_state,
        num_steps=n_steps,
        clamped_visible=clamped_visible,
        return_best=False,
        stochastic_sample_size=stochastic_sample_size,
    )

    with torch.inference_mode():
        final_energies = model.free_energy(particles)

    diagnostics = sampler.get_diagnostics()
    diagnostics["final_energies"] = final_energies.detach().cpu()

    return particles, diagnostics
