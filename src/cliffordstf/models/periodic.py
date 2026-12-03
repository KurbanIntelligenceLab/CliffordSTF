"""Periodic image selection for batched structures, including skew cells."""
import numpy as np
import torch
from ase.neighborlist import primitive_neighbor_list


def _neighbor_images(pos, cell, pbc, cutoff):
    """Use a bounded pair matrix when each pair has at most one valid image."""
    if len(pos) <= 128 and np.linalg.matrix_rank(cell) == 3:
        inverse = np.linalg.inv(cell.astype(np.float64))
        # Any displacement inside the cutoff has fractional coordinates bounded
        # by cutoff times the lengths of the reciprocal basis vectors.
        if np.all(cutoff * np.linalg.norm(inverse[:, pbc], axis=0) < 0.5):
            coords = pos.astype(np.float64, copy=False)
            delta = coords[None, :, :] - coords[:, None, :]
            image = -np.rint(delta @ inverse) * pbc
            delta += image @ cell
            distance_sq = np.einsum("ijk,ijk->ij", delta, delta)
            np.fill_diagonal(distance_sq, np.inf)
            dst, src = np.nonzero(distance_sq < cutoff**2)
            return dst, src, image[dst, src], np.sqrt(distance_sq[dst, src])
    return primitive_neighbor_list("ijSd", pbc, cell, pos, cutoff, self_interaction=False)


def periodic_edges(data, cutoff, max_neighbors):
    """Return source/destination indices and Cartesian shifts added to dst-src."""
    pos = data.pos.detach().cpu().numpy()
    cells = data.cell.detach().reshape(-1, 3, 3).cpu().numpy()
    axes = data.pbc.detach().bool().reshape(-1, 3).cpu().numpy()
    if len(cells) != len(axes):
        raise ValueError("Expected one periodic mask per cell")
    ptr = getattr(data, "ptr", None)
    bounds = [0, len(pos)] if ptr is None else ptr.cpu().tolist()
    if len(bounds) != len(cells) + 1:
        raise ValueError("Expected one cell per structure")
    pairs, shifts = [], []
    for start, end, cell, pbc in zip(bounds[:-1], bounds[1:], cells, axes, strict=True):
        dst, src, image, distance = _neighbor_images(pos[start:end], cell, pbc, cutoff)
        order = np.lexsort((src, distance, dst))
        counts = np.bincount(dst, minlength=end-start)
        rank = np.arange(len(order)) - np.repeat(counts.cumsum()-counts, counts)
        keep = order[rank < max_neighbors]
        pairs.append(np.stack((src[keep]+start, dst[keep]+start)))
        shifts.append(-image[keep] @ cell)
    edges = torch.as_tensor(np.concatenate(pairs, axis=1), device=data.pos.device)
    return edges, torch.as_tensor(np.concatenate(shifts), dtype=torch.float64, device=data.pos.device)
