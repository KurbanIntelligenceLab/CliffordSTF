"""Conservative H/C/O readout using the five-component STF edge representation."""
from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn

from cliffordstf.models.stf import compute_stf2_product, compute_stf3_product, contract_stf3_vec_to_stf2, stf2_inner


class PooledAngularEnergy(nn.Module):
    """Sum an atomic radial, dipolar and quadrupolar energy over a molecular graph.

    Supply a directed edge from each neighbor to its center, once per direction,
    with every neighbor inside 6 Å included. Positions are expressed in Å.
    The fitted molecular offset is applied once per graph.
    """

    def __init__(self, elements: tuple[int, ...] = (1, 6, 8), channels: int | None = None) -> None:
        super().__init__()
        species_count = len(elements)
        channels = 1 + 2 * species_count if channels is None else channels
        self.coefficients = nn.Parameter(torch.zeros(species_count, species_count, 8, channels, dtype=torch.float64))
        self.offset = nn.Parameter(torch.zeros((), dtype=torch.float64))
        self.register_buffer("centers", torch.linspace(0.5, 5.5, 8, dtype=torch.float32).double())
        # State rows in the fitted ridge model use hydrogen, carbon and oxygen, in order.
        self.register_buffer("elements", torch.tensor(elements))

    @classmethod
    def from_ridge(cls, fit: Mapping) -> PooledAngularEnergy:
        if fit.get("arm") != "p1_p2" or fit.get("features") != 504:
            raise ValueError("Expected a fitted 504-column conservative combined-angle energy.")
        head = cls()
        with torch.no_grad():
            head.coefficients.copy_(torch.as_tensor(fit["weight"], dtype=torch.float64).reshape_as(head.coefficients))
            head.offset.fill_(float(fit["bias"]))
        return head

    def _edge_basis(self, direction, distance, cutoff, neighbor, center, species, membership):
        quadrupole = compute_stf2_product(direction, direction)
        edge_moments = torch.cat([direction, quadrupole], dim=-1) * cutoff[:, None]
        n = len(self.elements)
        slots = center * n + species[neighbor]
        moments = direction.new_zeros((len(species) * n, 8)).index_add(0, slots, edge_moments).reshape(len(species), n, 8)
        gathered = moments[center]
        dipole_inner = (direction[:, None, :] * gathered[:, :, :3]).sum(-1)
        quadrupole_inner = 1.5 * stf2_inner(quadrupole[:, None, :], gathered[:, :, 3:]).squeeze(-1)
        self_term = cutoff[:, None] * membership[neighbor]
        angles = torch.stack([dipole_inner - self_term, quadrupole_inner - self_term], dim=-1)
        return torch.cat([torch.ones_like(distance)[:, None], angles.flatten(1)], dim=-1)

    def forward(
        self,
        z: torch.Tensor,
        pos: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor,
        num_graphs: int,
    ) -> torch.Tensor:
        membership = z[:, None] == self.elements
        if not membership.any(dim=1).all():
            raise ValueError("The molecular graph contains a species absent from this fitted angular basis.")
        species = membership.long().argmax(dim=1)
        neighbor, center = edge_index
        vector = pos[neighbor] - pos[center]
        distance = vector.norm(dim=-1)
        direction = vector / distance.clamp_min(1e-12)[:, None]
        cutoff = (0.5 + 0.5 * torch.cos(torch.pi * distance / 6)) * ((distance > 0) & (distance < 6))
        basis = self._edge_basis(direction, distance, cutoff, neighbor, center, species, membership)
        radial = torch.exp(-0.5 * ((distance[:, None] - self.centers) / 0.65).square()) * cutoff[:, None]
        edge_coefficients = self.coefficients[species[center], species[neighbor]]
        energy = torch.einsum("er,ea,era->e", radial, basis, edge_coefficients)
        return pos.new_zeros(num_graphs).index_add(0, batch[center], energy) + self.offset


class MixedPooledAngularEnergy(PooledAngularEnergy):
    """Conservative mixed-order readout with optional radial or rank-three extensions."""

    def __init__(self, elements: tuple[int, ...], arm: str, fraction: float | None = None) -> None:
        extended = arm in ("radial_quadrupole", "octupole")
        independent = extended or arm in ("independent", "lower_720")
        if independent and fraction is not None:
            raise ValueError("Independent coefficients require no mixing fraction.")
        if not independent and (fraction is None or not 0 <= fraction <= 1):
            raise ValueError("A shared angular correction requires a mixing fraction between zero and one.")
        block_count = 4 if extended else (3 if independent else 2)
        channels = 1 + block_count * len(elements)
        super().__init__(elements, channels)
        self.arm = arm
        self.fraction = fraction

    @classmethod
    def from_ridge(cls, fit: Mapping) -> MixedPooledAngularEnergy:
        elements = tuple(fit.get("elements", (1, 6, 8)))
        arm = fit["arm"]
        if arm not in ("independent", "lower_720", "mix_25", "mix_50", "mix_75", "radial_quadrupole", "octupole"):
            raise ValueError("Expected a fitted mixed or matched lower-order potential.")
        head = cls(elements, arm, fit.get("mix_fraction"))
        n = len(elements)
        if head.coefficients.numel() != fit["features"]:
            raise ValueError("Checkpoint coefficient count disagrees with its species and basis.")
        core_width = 1 + n
        extra_blocks = (head.coefficients.shape[-1] - core_width) // n
        widths = [core_width] + [n] * extra_blocks
        w = torch.as_tensor(fit["weight"], dtype=torch.float64)
        blocks = w.split([n*n*8*width for width in widths])
        with torch.no_grad():
            head.coefficients.copy_(torch.cat([b.reshape(n, n, 8, width) for b, width in zip(blocks, widths)], dim=-1))
            head.offset.fill_(float(fit["bias"]))
        return head

    def _edge_basis(self, direction, distance, cutoff, neighbor, center, species, membership):
        n = len(self.elements)
        radius_weight = (distance / 6)[:, None]
        if self.arm == "lower_720":
            highest = torch.ones_like(radius_weight)
        else:
            highest = compute_stf2_product(direction, direction)
        edge_parts = [direction, radius_weight * direction, highest]
        if self.arm == "octupole":
            edge_parts.append(compute_stf3_product(highest, direction))
        elif self.arm == "radial_quadrupole":
            edge_parts.append(radius_weight * highest)
        edge_terms = torch.cat(edge_parts, dim=-1) * cutoff[:, None]
        slots = center * n + species[neighbor]
        sums = direction.new_zeros((len(species) * n, edge_terms.shape[-1])).index_add(0, slots, edge_terms)
        moments = sums.reshape(len(species), n, edge_terms.shape[-1])[center]
        self_term = cutoff[:, None] * membership[neighbor]
        first = (direction[:, None] * moments[:, :, :3]).sum(-1) - self_term
        weighted = (direction[:, None] * moments[:, :, 3:6]).sum(-1) - self_term * radius_weight
        if self.arm == "lower_720":
            extra = moments[:, :, 6] - self_term
        else:
            extra = 1.5 * stf2_inner(highest[:, None], moments[:, :, 6:11]).squeeze(-1) - self_term
        if self.arm == "octupole":
            # Q(u) : (T . u) = T : STF(u ⊗ u ⊗ u) for any rank-three STF moment T.
            contracted = contract_stf3_vec_to_stf2(moments[:, :, 11:], direction[:, None])
            third = 2.5 * stf2_inner(highest[:, None], contracted).squeeze(-1) - self_term
            angular = (weighted, extra, third)
        elif self.arm == "radial_quadrupole":
            second = 1.5 * stf2_inner(highest[:, None], moments[:, :, 11:]).squeeze(-1)
            angular = (weighted, extra, second - self_term * radius_weight)
        elif self.fraction is None:
            angular = (weighted, extra)
        else:
            angular = ((1-self.fraction) * weighted + self.fraction * extra,)
        return torch.cat([torch.ones_like(radius_weight), first, *angular], dim=-1)
