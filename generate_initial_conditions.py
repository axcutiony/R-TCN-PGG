from __future__ import annotations

from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd


N0 = 3100
BA_M = 2
BASE_SEED = 42
INITIAL_COOPERATION_RATIOS = tuple(np.arange(0.1, 1.0, 0.1))

PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_ROOT / "data" / "initial_3100"


def graph_to_adjacency(graph: nx.Graph, n0: int) -> np.ndarray:
    """Convert a graph to a binary adjacency matrix ordered by node ID."""
    adjacency = nx.to_numpy_array(
        graph,
        nodelist=range(n0),
        dtype=np.int8,
    )
    np.fill_diagonal(adjacency, 0)
    return adjacency


def save_adjacency_matrix(adjacency: np.ndarray, output_path: Path) -> None:
    """Save the adjacency matrix in the format used by the simulation scripts."""
    node_ids = np.arange(adjacency.shape[0], dtype=int).astype(object)
    table = np.vstack([node_ids, adjacency.astype(object)])
    pd.DataFrame(table).to_csv(
        output_path,
        index=False,
        header=False,
        encoding="utf-8",
    )


def save_initial_strategies(
    n0: int,
    cooperation_ratio: float,
    output_path: Path,
    seed: int,
) -> None:
    """Generate and save a reproducible binary initial-strategy assignment."""
    rng = np.random.default_rng(seed)
    strategies = np.zeros(n0, dtype=int)
    n_cooperators = int(round(cooperation_ratio * n0))

    if n_cooperators > 0:
        cooperators = rng.choice(n0, size=n_cooperators, replace=False)
        strategies[cooperators] = 1

    pd.DataFrame(
        {
            "node": np.arange(n0, dtype=int),
            "strategy": strategies,
        }
    ).to_csv(output_path, index=False, encoding="utf-8")


def run() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    graph = nx.barabasi_albert_graph(
        n=N0,
        m=BA_M,
        seed=BASE_SEED + 1,
    )
    adjacency = graph_to_adjacency(graph, N0)

    save_adjacency_matrix(
        adjacency,
        OUTPUT_DIR / f"BA_adjacency_matrix_n0_{N0}.csv",
    )

    for cooperation_ratio in INITIAL_COOPERATION_RATIOS:
        strategy_seed = BASE_SEED + 1000 + int(round(cooperation_ratio * 1000))
        save_initial_strategies(
            N0,
            float(cooperation_ratio),
            OUTPUT_DIR
            / f"BA_node_strategies_rho0_{cooperation_ratio:.1f}.csv",
            strategy_seed,
        )

    print(f"Initial-condition files saved to: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    run()
