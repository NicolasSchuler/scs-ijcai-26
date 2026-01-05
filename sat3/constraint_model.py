"""Constraint model for 3-SAT experiments.

Encodes the 3-SAT constraint:
A clause (l₁ ∨ l₂ ∨ l₃) is violated when ALL three literals are false.
"""

from __future__ import annotations

import torch

from sat3.instance_generator import SATInstance
from shared.base_constraint_model import BaseConstraintModel


class DirectSATModel(BaseConstraintModel):
    """Direct constraint energy model for 3-SAT.

    Uses a simple energy function: E = penalty_strength * count(violated_clauses)

    A clause is violated when all 3 literals evaluate to false:
    - Literal (var, True) is false when assignment[var] = 0
    - Literal (var, False) is false when assignment[var] = 1
    """

    def __init__(
        self,
        instance: SATInstance,
        device: str | None = None,
        penalty_strength: float = 10.0,
    ):
        """Initialize direct constraint model.

        Args:
            instance: SAT instance with variables and clauses
            device: Computation device (auto-detect if None)
            penalty_strength: Energy penalty per violated clause
        """
        self.instance = instance
        self.n_vars = instance.n_vars
        self.n_visible = instance.n_vars  # Direct binary encoding
        if device is None:
            from shared.device_manager import get_default_device
            self.device = get_default_device()
        else:
            self.device = torch.device(device)
        self.penalty_strength = penalty_strength

        # Precompute clause structure for efficient evaluation
        # For each clause, store (var1, sign1, var2, sign2, var3, sign3)
        # where sign=1 for positive literal, sign=-1 for negative
        clause_data = []
        for clause in instance.clauses:
            (v1, p1), (v2, p2), (v3, p3) = clause
            # sign = 1 means literal is true when var=1
            # sign = -1 means literal is true when var=0 (negated)
            clause_data.append([
                v1, 1.0 if p1 else -1.0,
                v2, 1.0 if p2 else -1.0,
                v3, 1.0 if p3 else -1.0,
            ])

        if clause_data:
            self.clause_tensor = torch.tensor(clause_data, device=self.device)
            # Extract variable indices (as long for indexing)
            self.var1 = self.clause_tensor[:, 0].long()
            self.var2 = self.clause_tensor[:, 2].long()
            self.var3 = self.clause_tensor[:, 4].long()
            # Extract signs
            self.sign1 = self.clause_tensor[:, 1]
            self.sign2 = self.clause_tensor[:, 3]
            self.sign3 = self.clause_tensor[:, 5]
        else:
            # Handle empty instance
            self.var1 = torch.tensor([], dtype=torch.long, device=self.device)
            self.var2 = torch.tensor([], dtype=torch.long, device=self.device)
            self.var3 = torch.tensor([], dtype=torch.long, device=self.device)
            self.sign1 = torch.tensor([], device=self.device)
            self.sign2 = torch.tensor([], device=self.device)
            self.sign3 = torch.tensor([], device=self.device)

        self.total_constraints = len(instance.clauses)
        self.sampled_indices = None  # For stochastic sampling
        self.scale_factor = 1.0
        self.constraint_checks = 0
        self._sampled_indices_are_incident = False

        # Precompute variable-to-clause mapping for theory validation
        self._var_to_clauses: list[list[int]] = [[] for _ in range(self.n_vars)]
        for clause_idx, clause in enumerate(instance.clauses):
            for var, _ in clause:
                self._var_to_clauses[var].append(clause_idx)

        # Precompute per-variable incident clause indices for fast random-scan chains.
        # Store as one flat tensor + Python offsets to avoid per-call tensor allocations.
        incident_flat: list[int] = []
        incident_offsets: list[int] = [0]
        for constraints in self._var_to_clauses:
            incident_flat.extend(constraints)
            incident_offsets.append(len(incident_flat))

        self._incident_offsets = incident_offsets
        self._incident_flat = torch.tensor(incident_flat, dtype=torch.long, device=self.device)
        self._variable_degrees = torch.tensor(
            [incident_offsets[i + 1] - incident_offsets[i] for i in range(self.n_vars)],
            dtype=torch.long,
            device=self.device,
        )

        # Pre-allocated buffer for compute_local_energy() to avoid per-call allocations.
        # Will be lazily resized if batch_size changes.
        self._local_energy_buffer: torch.Tensor | None = None
        self._local_energy_buffer_batch_size: int = 0

        # Pre-allocated candidate tensor for binary variables (M4 fix)
        self._cand_tensor = torch.tensor([0.0, 1.0], device=self.device).view(1, 1, 2)

    def free_energy(self, v: torch.Tensor) -> torch.Tensor:
        """Compute energy as scaled count of violated clauses.

        A clause is violated when ALL three literals are false.

        Args:
            v: Binary assignment tensor (batch, n_vars), values in {0, 1}

        Returns:
            Energy tensor (batch,)
        """
        if self.total_constraints == 0:
            return torch.zeros(v.shape[0], device=self.device)

        if self.sampled_indices is not None:
            # Stochastic: evaluate sampled clauses only
            var1 = self.var1[self.sampled_indices]
            var2 = self.var2[self.sampled_indices]
            var3 = self.var3[self.sampled_indices]
            sign1 = self.sign1[self.sampled_indices]
            sign2 = self.sign2[self.sampled_indices]
            sign3 = self.sign3[self.sampled_indices]
        else:
            var1, var2, var3 = self.var1, self.var2, self.var3
            sign1, sign2, sign3 = self.sign1, self.sign2, self.sign3

        # Track constraint checks (one clause evaluation per sample).
        self._count_constraints(len(var1) * v.shape[0])

        # Ensure input is on the correct device
        v = v.to(self.device)

        # Get variable values for each clause
        # v: (batch, n_vars), var1: (n_clauses,)
        val1 = v[:, var1]  # (batch, n_clauses)
        val2 = v[:, var2]
        val3 = v[:, var3]

        # Compute literal values
        # For positive literal (sign=1): literal_true when val=1
        # For negative literal (sign=-1): literal_true when val=0
        # Literal value: (val * sign + (1 - sign) / 2) gives 1 if literal is true
        # Simpler: literal_true = (val == 1 and positive) or (val == 0 and negative)
        # = val if positive else (1 - val)
        # = val * sign + (1 - val) * (1 - sign) / 2... no, that's complex

        # Better approach:
        # lit_true = val if sign > 0 else (1 - val)
        # = val * (sign > 0).float() + (1 - val) * (sign < 0).float()

        # Actually simplest:
        # For sign=1 (positive): literal satisfied when val=1
        # For sign=-1 (negative): literal satisfied when val=0
        # literal_satisfied = (val == (sign > 0))
        # = (val == 1) if sign > 0 else (val == 0)
        # = val if sign > 0 else (1 - val)

        # Using tensor ops:
        # sign > 0 means positive, so literal_true = val
        # sign < 0 means negative, so literal_true = 1 - val
        # Combined: literal_true = val * positive_mask + (1 - val) * negative_mask
        # where positive_mask = (sign > 0).float(), negative_mask = (sign < 0).float()

        pos1 = (sign1 > 0).float().unsqueeze(0)  # (1, n_clauses)
        pos2 = (sign2 > 0).float().unsqueeze(0)
        pos3 = (sign3 > 0).float().unsqueeze(0)

        lit1 = val1 * pos1 + (1 - val1) * (1 - pos1)  # (batch, n_clauses)
        lit2 = val2 * pos2 + (1 - val2) * (1 - pos2)
        lit3 = val3 * pos3 + (1 - val3) * (1 - pos3)

        # Clause is satisfied if ANY literal is true (OR)
        # Clause is violated if ALL literals are false
        # violated = (lit1 == 0) AND (lit2 == 0) AND (lit3 == 0)
        # = (1 - lit1) * (1 - lit2) * (1 - lit3)
        violated = (1 - lit1) * (1 - lit2) * (1 - lit3)  # (batch, n_clauses)

        # Count violations
        n_violated = violated.sum(dim=1)  # (batch,)

        # Scale up for unbiased estimate
        energy = self.penalty_strength * n_violated * self.scale_factor

        return energy

    def compute_variable_degrees(self) -> torch.Tensor:
        """Compute Δ_i: number of constraints (clauses) incident to each variable.

        For 3-SAT, Δ_i = number of clauses containing variable i.

        Returns:
            Tensor of shape (n_vars,) with Δ_i for each variable
        """
        return self._variable_degrees

    def compute_constraint_overlap_matrix(self) -> torch.Tensor:
        """Compute B_ij: number of constraints involving both variables i and j.

        For 3-SAT, B_ij = number of clauses containing both variables i and j.

        Returns:
            Tensor of shape (n_vars, n_vars) with B_ij values
        """
        # Vectorized construction.
        # Each clause contributes +1 to B for its 3 choose 2 variable pairs.
        B = torch.zeros((self.n_vars, self.n_vars), dtype=torch.long, device=self.device)
        if not self.instance.clauses:
            return B

        # Extract variable indices (ignore polarity) into a (m, 3) tensor.
        vars_triplets = torch.tensor(
            [[int(var) for (var, _pos) in clause] for clause in self.instance.clauses],
            dtype=torch.long,
            device=self.device,
        )
        a, b, c = vars_triplets[:, 0], vars_triplets[:, 1], vars_triplets[:, 2]

        # Pairs per clause: (a,b), (a,c), (b,c) and symmetric.
        u = torch.cat([a, a, b, b, c, c], dim=0)
        v = torch.cat([b, c, a, c, a, b], dim=0)
        ones = torch.ones_like(u, dtype=torch.long)

        # Flattened scatter-add: B_flat[u*n + v] += 1
        n = int(self.n_vars)
        idx_flat = u * n + v
        B_flat = B.view(-1)
        B_flat.index_add_(0, idx_flat, ones)
        return B

    def get_incident_constraints(self, var_idx: int) -> torch.Tensor:
        """Get indices of constraints (clauses) incident to a specific variable.

        Args:
            var_idx: Index of the variable

        Returns:
            Tensor of clause indices containing this variable
        """
        start = self._incident_offsets[var_idx]
        end = self._incident_offsets[var_idx + 1]
        return self._incident_flat[start:end]

    def set_incident_sampled_indices(self, sampled_indices: torch.Tensor | None) -> None:
        """Mark that `sampled_indices` already contains only incident clauses."""
        self._sampled_indices_are_incident = sampled_indices is not None

    def _get_local_energy_buffer(self, batch_size: int) -> torch.Tensor:
        """Get or create a pre-allocated buffer for local energy computation."""
        if self._local_energy_buffer is None or self._local_energy_buffer_batch_size < batch_size:
            self._local_energy_buffer = torch.zeros(batch_size, 2, device=self.device)
            self._local_energy_buffer_batch_size = batch_size
        # Zero out and return the appropriate slice
        buf = self._local_energy_buffer[:batch_size]
        buf.zero_()
        return buf

    def compute_local_energy(
        self, v: torch.Tensor, var_idx: int
    ) -> torch.Tensor:
        """Compute local energy E_i(d; x_{-i}) for all candidate values d ∈ {0, 1}.

        This computes the energy contribution from clauses incident to
        var_idx, for each possible assignment (0 or 1) to that variable.

        Args:
            v: Current state tensor (batch, n_vars)
            var_idx: Index of the variable to compute local energy for

        Returns:
            Tensor of shape (batch, 2) with E_i(d; x_{-i}) for d ∈ {0, 1}
        """
        batch_size = int(v.shape[0])
        local_energies = self._get_local_energy_buffer(batch_size)

        # Get clauses incident to this variable
        incident_indices = self.get_incident_constraints(var_idx)

        if len(incident_indices) == 0:
            return local_energies

        # Apply sampling if active
        if self.sampled_indices is not None:
            if self._sampled_indices_are_incident:
                incident_indices = self.sampled_indices
            else:
                # Restrict to sampled clauses while preserving multiplicity
                # (important when sampling with replacement).
                mask = torch.isin(self.sampled_indices, incident_indices)
                incident_indices = self.sampled_indices[mask]
                if incident_indices.numel() == 0:
                    return local_energies

        # Get clause data for incident clauses
        var1 = self.var1[incident_indices]
        var2 = self.var2[incident_indices]
        var3 = self.var3[incident_indices]
        sign1 = self.sign1[incident_indices]
        sign2 = self.sign2[incident_indices]
        sign3 = self.sign3[incident_indices]

        # Track constraint checks: |incident| × |D_i| × batch_size.
        self._count_constraints(len(incident_indices) * 2 * batch_size)
        if v.device != self.device:
            v = v.to(self.device)

        # Evaluate both candidate assignments d∈{0,1} in one pass.
        cand = self._cand_tensor  # Pre-allocated in __init__ (M4 fix)

        val1 = v[:, var1].unsqueeze(-1).expand(-1, -1, 2)  # (batch, n_inc, 2)
        val2 = v[:, var2].unsqueeze(-1).expand(-1, -1, 2)
        val3 = v[:, var3].unsqueeze(-1).expand(-1, -1, 2)

        m1 = (var1 == int(var_idx)).view(1, -1, 1)
        m2 = (var2 == int(var_idx)).view(1, -1, 1)
        m3 = (var3 == int(var_idx)).view(1, -1, 1)
        val1 = torch.where(m1, cand, val1)
        val2 = torch.where(m2, cand, val2)
        val3 = torch.where(m3, cand, val3)

        pos1 = (sign1 > 0).float().view(1, -1, 1)
        pos2 = (sign2 > 0).float().view(1, -1, 1)
        pos3 = (sign3 > 0).float().view(1, -1, 1)

        lit1 = val1 * pos1 + (1 - val1) * (1 - pos1)
        lit2 = val2 * pos2 + (1 - val2) * (1 - pos2)
        lit3 = val3 * pos3 + (1 - val3) * (1 - pos3)

        violated = (1 - lit1) * (1 - lit2) * (1 - lit3)  # (batch, n_inc, 2)
        n_violated = violated.sum(dim=1)  # (batch, 2)
        local_energies = n_violated * float(self.scale_factor)
        return local_energies


def count_unsat_clauses(
    assignment: torch.Tensor,
    instance: SATInstance,
) -> torch.Tensor:
    """Count unsatisfied clauses for a batch of assignments.

    Args:
        assignment: Binary tensor (batch, n_vars), values in {0, 1}
        instance: SAT instance

    Returns:
        Tensor of shape (batch,) with unsat counts per assignment
    """
    if not instance.clauses:
        return torch.zeros(assignment.shape[0], device=assignment.device)

    batch_size = assignment.shape[0]
    device = assignment.device
    n_unsat = torch.zeros(batch_size, device=device)

    for clause in instance.clauses:
        # Check if clause is satisfied
        clause_sat = torch.zeros(batch_size, dtype=torch.bool, device=device)

        for var, is_positive in clause:
            val = assignment[:, var]
            if is_positive:
                lit_true = val > 0.5  # var = 1
            else:
                lit_true = val < 0.5  # var = 0

            clause_sat = clause_sat | lit_true  # OR of literals

        # Count unsatisfied
        n_unsat += (~clause_sat).float()

    return n_unsat


def is_satisfying(
    assignment: torch.Tensor,
    instance: SATInstance,
) -> torch.Tensor:
    """Check if assignments satisfy all clauses.

    Args:
        assignment: Binary tensor (batch, n_vars), values in {0, 1}
        instance: SAT instance

    Returns:
        Boolean tensor of shape (batch,)
    """
    n_unsat = count_unsat_clauses(assignment, instance)
    return n_unsat == 0
