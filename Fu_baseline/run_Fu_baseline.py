"""Run the Fu baseline experiments."""

from __future__ import annotations

import os
from pathlib import Path

from Fu_baseline import monte_carlo_fu_rbps_pgg


SIMULATION_ARGS = dict(
    num_runs=50,
    n_jobs=min(16, os.cpu_count() or 1),
    seed=42,
    T=3000,
    rewire_prob=1.0,
    p_order=0.5,
    r=3.5,
    c=1.0,
    kappa=0.5,
    mu=0.1,
    beta=0.8,
    alpha=0.2,
    path_block_size=64,
    path_bfs_batch_size=256,
    validate_structure_every=0,
    record_degree_distribution=True,
    degree_snapshot_ts=[0, 1000, 2000, 3000],
)

NETWORK_TYPE = "BA"
INITIAL_STRATEGY_RHO0 = 0.5

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
DATA_DIR = REPO_ROOT / "data"
INITIAL_DIR = DATA_DIR / "initial_3100"

ADJACENCY_PATH = INITIAL_DIR / f"{NETWORK_TYPE}_adjacency_matrix_n0_3100.csv"
STRATEGY_PATH = (
    INITIAL_DIR
    / f"{NETWORK_TYPE}_node_strategies_rho0_{INITIAL_STRATEGY_RHO0:.1f}.csv"
)
OUTPUT_DIR = REPO_ROOT / "results" / "Fu_baseline" / NETWORK_TYPE


def _check_input_files() -> None:
    missing = [
        str(path)
        for path in (ADJACENCY_PATH, STRATEGY_PATH)
        if not path.is_file()
    ]
    if missing:
        details = "\n".join(f"  - {path}" for path in missing)
        raise FileNotFoundError(
            "Missing initial data files under data/initial_3100/:\n"
            f"{details}"
        )


def run() -> None:
    _check_input_files()
    result = monte_carlo_fu_rbps_pgg(
        **SIMULATION_ARGS,
        adj_path=str(ADJACENCY_PATH),
        strat_path=str(STRATEGY_PATH),
        out_dir=str(OUTPUT_DIR),
    )

    print("Fu baseline completed.")
    print(f"Final mean cooperation rate: {result['final_average']:.10f}")
    print(
        "Successful/attempted rewirings: "
        f"{result['successful_rewirings']}/{result['attempted_rewirings']} "
        f"({result['rewiring_success_rate']:.6f})"
    )
    print(f"Macro output: {result['model_details_dir']}")
    if result["degree_distribution_dir"] is not None:
        print(f"Degree-distribution output: {result['degree_distribution_dir']}")


if __name__ == "__main__":
    run()
