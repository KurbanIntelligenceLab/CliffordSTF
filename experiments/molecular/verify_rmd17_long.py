"""Independently rescore all saved models on the held-out rMD17 frames in eager mode."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Batch, Data

from rmd17_long_run import MOLECULES
from train_stability import make_model


@torch.inference_mode()
def verify_molecule(molecule):
    with np.load(f"{molecule}.npz") as dataset:
        ids = np.random.default_rng(345).permutation(len(dataset["energies"]))[:1536]
        z = torch.as_tensor(dataset["nuclear_charges"], dtype=torch.long)
        coordinates = dataset["coords"][ids[896:]]
        energy = dataset["energies"][ids[896:]].reshape(-1)
        force = dataset["forces"][ids[896:]]

    # Use different inference batches to check graph isolation and aggregation.
    batches = [
        Batch.from_data_list([Data(z=z, pos=torch.as_tensor(x, dtype=torch.float32)) for x in group]).cuda()
        for group in np.array_split(coordinates, 32)
    ]
    checked = {}
    for seed in (42, 43):
        folder = Path("results") / molecule / str(seed)
        for recipe in ("original", "atoms", "stage2"):
            record = json.loads((folder / f"{recipe}.json").read_text())
            for variant, suffix in (("raw", ""), ("refit", "-refit")):
                checkpoint = torch.load(folder / f"{recipe}{suffix}.pt", map_location="cpu", weights_only=True)
                np.testing.assert_array_equal(checkpoint["train_ids"].numpy(), ids[:896])
                np.testing.assert_array_equal(checkpoint["validation_ids"].numpy(), ids[896:1024])
                options = argparse.Namespace(**checkpoint["options"])
                assert (options.seed, options.molecule) == (seed, molecule)
                assert options.energy_readout_divisor == (1 if recipe == "original" else len(z))
                assert checkpoint["stage2_weight"] == (2 if recipe == "stage2" else 1)
                options.fused = False
                model = make_model(options).eval()
                model.load_state_dict(checkpoint["model"], strict=True)
                energies, forces = [], []
                for batch in batches:
                    e, f = model(batch)
                    energies.append(e.cpu().double().numpy().reshape(-1))
                    forces.append(f.cpu().double().numpy().reshape(-1, len(z), 3))
                energy_error = abs(np.concatenate(energies) * checkpoint["energy_scale"] + checkpoint["energy_mean"] - energy)
                force_error = abs(np.concatenate(forces) * checkpoint["force_scale"] - force)
                for split, indices in (("val", slice(128)), ("test", slice(128, None))):
                    actual = [energy_error[indices].mean(), force_error[indices].mean()]
                    expected = record[f"{variant}_{split}"]
                    np.testing.assert_allclose(actual, expected, rtol=0.0002, atol=0.0002)
                    checked[f"{seed}/{recipe}/{variant}/{split}"] = np.abs(np.subtract(actual, expected)).tolist()
                del model
    return checked


if __name__ == "__main__":
    torch.use_deterministic_algorithms(True)
    for name in MOLECULES:
        differences = verify_molecule(name)
        print(json.dumps({"molecule": name, "pairs_checked": len(differences),
                          "max_abs_difference": np.max(list(differences.values()), axis=0).tolist()}), flush=True)
