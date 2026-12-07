"""Check evidence hashes, native-unit rMD17 summaries and matched-capacity comparisons."""

import hashlib
import json
import math
from pathlib import Path
from statistics import mean, pstdev, stdev

ROOT = Path(__file__).resolve().parents[1] / "results"


def check_value(actual: float, expected: float, label: str, tolerance: float = 1e-10) -> None:
    if not math.isclose(actual, expected, rel_tol=0, abs_tol=tolerance):
        raise ValueError(f"{label}: {actual} != {expected}")


def verify_rmd17() -> None:
    source = json.loads((ROOT / "benchmarks/source_results.json").read_text())["sheets"]
    header, *body = source["MD17"]
    rows = [dict(zip(header, row)) for row in body]
    molecules = sorted({row["target"] for row in rows})
    expected_pairs = {(m, seed) for m in molecules for seed in range(1, 5)}
    if (len(molecules) != 10 or len(rows) != 40
            or {(r["target"], r["seed"]) for r in rows} != expected_pairs
            or {r["model"] for r in rows} != {"clifford_stf_full"}):
        raise ValueError("Expected ten molecules and four distinct full-STF seeds each")
    accuracy = json.loads((ROOT / "benchmarks/cliffordstf_accuracy.json").read_text())[
        "cliffordstf_rmd17"
    ]
    headline = json.loads((ROOT / "benchmarks/rmd17_headline.json").read_text())
    units = {"E": "kcal/mol", "F": "kcal/mol/angstrom"}
    if accuracy["units"] != units or headline["units"] != {**units, "C": "dimensionless"}:
        raise ValueError("rMD17 summaries must use native kcal-based units")
    aggregate, = headline["rmd17_all_seed_aggregates"]
    for metric, field in [("E", "test_energy_mae"), ("F", "test_force_mae")]:
        means, deviations = [], []
        for molecule in molecules:
            values = [r[field] for r in rows if r["target"] == molecule]
            means.append(mean(values))
            deviations.append(pstdev(values))
            check_value(accuracy[f"{metric}_mol"][molecule], means[-1], molecule + metric)
            check_value(accuracy[f"{metric}_mol_std"][molecule], deviations[-1], molecule + metric)
        check_value(accuracy[f"{metric}_agg"], mean(means), metric + " aggregate")
        check_value(accuracy[f"{metric}_std"], mean(deviations), metric + " mean population SD")
        check_value(aggregate[metric], mean(means), metric + " headline", 0.00005)
    check_value(aggregate["C"], mean(r["test_force_cos"] for r in rows), "Cosine", 0.00005)

    header, *body = source["MD17_Ablation"]
    ablation = [dict(zip(header, row)) for row in body]
    summary = json.loads((ROOT / "benchmarks/ablation_rmd17.json").read_text())
    full = next(r for r in summary if r["name"] == "Full")
    for metric, field in [("e", "test_energy_mae"), ("f", "test_force_mae"),
                          ("c", "test_force_cos")]:
        values = []
        for seed in range(1, 7):
            selected = [r for r in ablation if r["variant"] == "stf_full" and r["seed"] == seed]
            if len(selected) != 4 or {r["target"] for r in selected} != {
                "aspirin", "benzene", "ethanol", "salicylic"
            }:
                raise ValueError("Expected four ablation molecules per seed")
            values.append(mean(r[field] for r in selected))
        # The historical three-decimal summary contains both rounded and truncated cells.
        check_value(full[metric][0], mean(values), "Full ablation " + metric, 0.001)
        check_value(full[metric][1], stdev(values), "Full ablation SD " + metric, 0.001)

    stability = json.loads((ROOT / "benchmarks/cross_track_stability.json").read_text())
    if stability["units"]["energy_mae"] != "kcal/mol":
        raise ValueError("Cross-track energy MAE must use kcal/mol")
    lookup = {(r["variant"], r["target"], r["seed"]): r for r in ablation}
    for variant, record in stability["variants"].items():
        for run in record["runs"]:
            raw = lookup[variant, run["molecule"], run["seed"]]
            check_value(run["energy_mae"], raw["test_energy_mae"], variant + " energy")
    print("Verified native-unit rMD17 headline, accuracy, full-ablation and cross-track summaries.")


def main() -> None:
    manifest = json.loads((ROOT / "manifest.json").read_text())
    files = {str(p.relative_to(ROOT)): p for p in ROOT.rglob("*") if p.is_file()}
    del files["manifest.json"]
    if files.keys() != manifest.keys():
        raise ValueError(f"Inventory mismatch: {sorted(files.keys() ^ manifest.keys())}")
    for name, path in files.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest[name]:
            raise ValueError(f"File changed: {name}")

    verify_rmd17()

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
