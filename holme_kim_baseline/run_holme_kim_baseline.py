# -*- coding: utf-8 -*-
"""Run the fixed-parameter Holme-Kim baseline experiments."""

from pathlib import Path

from holme_kim_baseline import monte_carlo_holme_kim_baseline


SIMULATION_ARGS = dict(
    num_runs=50,
    n_jobs=8,
    seed=42,
    T=3000,
    lam=1.0,
    m=2,
    eta=1.0,
    r=3.5,
    c=1.0,
    kappa=0.5,
    mu=0.1,
    beta=0.8,
    alpha=0.2,
    gamma=1.0,
    record_degree_distribution=True,
    degree_snapshot_ts=[0, 1000, 2000, 3000],
)

NETWORK_TYPE = "BA"
INITIAL_STRATEGY_RHO0 = 0.5

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
DATA_DIR = REPO_ROOT / "data"
INITIAL_DIR = DATA_DIR / "initial"

ADJACENCY_PATH = INITIAL_DIR / f"{NETWORK_TYPE}_adjacency_matrix_n0_100.csv"
STRATEGY_PATH = (
    INITIAL_DIR
    / f"{NETWORK_TYPE}_node_strategies_rho0_{INITIAL_STRATEGY_RHO0:.1f}.csv"
)
OUTPUT_DIR = REPO_ROOT / "results" / "holme_kim_baseline" / NETWORK_TYPE


def main() -> None:
    """Run the Holme-Kim baseline with the fixed experiment settings."""
    missing_files = [
        str(path)
        for path in (ADJACENCY_PATH, STRATEGY_PATH)
        if not path.is_file()
    ]
    if missing_files:
        missing_text = "\n".join(f"  - {path}" for path in missing_files)
        raise FileNotFoundError(
            "Missing initial data files. Expected repository inputs under "
            "data/initial/:\n"
            f"{missing_text}"
        )

    result = monte_carlo_holme_kim_baseline(
        **SIMULATION_ARGS,
        adj_path=str(ADJACENCY_PATH),
        strat_path=str(STRATEGY_PATH),
        out_dir=str(OUTPUT_DIR),
    )

    print("Holme-Kim baseline completed.")
    print(f"eta = {SIMULATION_ARGS['eta']}")
    print(f"Final mean cooperation rate = {result['final_average']:.10f}")
    print(f"Macro output: {result['model_details_dir']}")
    if result["degree_distribution_dir"] is not None:
        print(f"Degree-distribution output: {result['degree_distribution_dir']}")


if __name__ == "__main__":
    main()
