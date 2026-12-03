"""Check the evidence inventory and summarize the two matched-capacity comparisons."""

import hashlib
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1] / "results"


def main() -> None:
    manifest = json.loads((ROOT / "manifest.json").read_text())
    files = {str(p.relative_to(ROOT)): p for p in ROOT.rglob("*") if p.is_file()}
    del files["manifest.json"]
    if files.keys() != manifest.keys():
        raise ValueError(f"Inventory mismatch: {sorted(files.keys() ^ manifest.keys())}")
    for name, path in files.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest[name]:
            raise ValueError(f"File changed: {name}")

    scores = json.loads((ROOT / "conservative_readouts/scores.json").read_text())
    control, rank_two, direction_wins, octupole_wins = [], [], 0, 0
    for sets in scores.values():
        primary = {(r["arm"], r["seed"]): r for r in sets["primary"]}
        for seed in range(1, 5):
            a, b = primary["lower_720", seed], primary["independent", seed]
            control.append(a["force_mae"])
            rank_two.append(b["force_mae"])
            direction_wins += b["cosine"] > a["cosine"]
        expanded = sets["expanded"]
        octupole_wins += mean(r["force_mae"] for r in expanded if r["arm"] == "octupole") < mean(
            r["force_mae"] for r in expanded if r["arm"] == "radial_quadrupole"
        )
    print(f"Verified {len(files)} files. Force MAE: {mean(control):.3f} to {mean(rank_two):.3f}")
    print(f"MAE reduction: {100 * (1 - mean(rank_two) / mean(control)):.1f}%")
    print(f"Force cosine improved in {direction_wins}/{len(control)} pairs.")
    print(f"Rank three had lower mean force MAE in {octupole_wins}/{len(scores)} molecules.")


if __name__ == "__main__":
    main()
