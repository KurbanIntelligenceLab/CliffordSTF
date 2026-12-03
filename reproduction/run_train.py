"""Invoke the cliffordstf trainer in-process (cli.py has no __main__ guard)
with the radius_graph->torch_cluster patch applied before any model import,
and baselines plugged in. Usage:
    python run_train.py <dot.override=val> [<dot.override=val> ...]
"""
import sys

# radius_graph patch: torch_geometric.nn(.pool).radius_graph may route to
# pyg-lib (no wheel for this torch build). Point it at torch_cluster.
try:
    from torch_cluster import radius_graph as _tc_rg
    import torch_geometric.nn.pool as _pool
    _pool.radius_graph = _tc_rg
    import torch_geometric.nn as _nn
    _nn.radius_graph = _tc_rg
except Exception as e:
    print("radius_graph patch skipped:", e)

# Break the baselines -> cliffordstf.models -> wrapper -> training -> models
# circular import by fully initializing the training package first.
import cliffordstf.training.lightning_trainer  # noqa: F401
from cliffordstf.cli import main

if __name__ == "__main__":
    rc = main(sys.argv[1:])
    print("TRAIN_RC", rc)
    sys.exit(rc or 0)
