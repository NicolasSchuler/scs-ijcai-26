"""
Constants for IJCAI-26 SCS Experiments.

This file is the SOURCE OF TRUTH for all experiment parameters.
All values are Phase 2L validated.
"""

# =============================================================================
# ADAPTIVE SCHEDULE PARAMETERS (Phase 2L Validated)
# =============================================================================
# Formula: exact_frac = max(FLOOR, min(cap, B * (beta_max / (C * tau))^E))
#          cap = CAP_MIN + (1 - CAP_MIN) * (1 - tau)
#          k(t) = 1 if t < (1 - exact_frac) else delta

C = 5.0              # Coefficient for beta_safe = C * tau
E = 2                # Exponent for ratio^E
B = 0.045            # Base coefficient
CAP_MIN = 0.28       # Minimum cap value
FLOOR = 0.20         # Minimum exact_frac (helps high-tau domains)
BETA_CLIP_FACTOR = 0.8  # beta_clip = factor * C * tau during stochastic phase

# =============================================================================
# ANNEALING PARAMETERS
# =============================================================================

BETA_START = 0.1     # Initial inverse temperature
N_SWEEPS = 300       # Number of Gibbs sampling sweeps
N_PARTICLES = 32     # Batch size for parallel chains

# =============================================================================
# TEST MATRIX CONFIGURATION
# =============================================================================
# NOTE: Tau values are COMPUTED from problem structure, not hardcoded.
# Use domains.get_tau(domain, n, **params) to get the computed value.

TEST_DOMAINS = {
    "nqueens": {"n": 15, "params": {}},
    "sat": {"n": 30, "params": {"alpha": 3.0}},
    "gc": {"n": 30, "params": {"q": 3, "p": 0.15}},
    "sudoku": {"n": 3, "params": {}},
}

BETA_MAX_PRIMARY = [2, 5, 10]
BETA_MAX_EXTENDED = [20, 50, 100]
N_SEEDS = 5

# =============================================================================
# INSTANCE GENERATION
# =============================================================================

INSTANCE_SEED = 42   # Fixed seed for instance generation (reproducibility)

# =============================================================================
# PERFORMANCE/OPTIMIZATION
# =============================================================================

USE_TORCH_COMPILE = True   # Enable torch.compile for PyTorch 2.0+
PENALTY_STRENGTH = 10.0    # Energy penalty for constraint violations
QUALITY_THRESHOLD = 1.05   # quality_ratio <= this to pass
