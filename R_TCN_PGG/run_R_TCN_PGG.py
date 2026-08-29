from __future__ import annotations

from itertools import product
from pathlib import Path
from typing import Any

from R_TCN_PGG import run_param_sweep


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
DATA_DIR = REPO_ROOT / "data"
BASE_DATA_DIR = str(DATA_DIR / "initial")
RESULTS_DIR = REPO_ROOT / "results"


# Common simulation parameters
COMMON_ARGS = dict(
    num_runs=50,
    n_jobs=20,
    seed=42,
    T=3000,
    lam=1.0,
    m=2,
    gamma=1.0,
    eta=1.0,
    r=3.5,
    c=1.0,
    kappa=0.5,
    mu=0.1,
    alpha=0.2,
    beta=0.8,
    record_micro=False,
    micro_snapshot_ts=[0, 500, 1000],
    micro_target_run=0,
    record_degree_distribution=True,
    degree_snapshot_ts=[0, 1000, 2000, 3000],
    record_theory_coop=False,
)


# Initial networks and strategies
NETWORK_TYPES_TO_RUN = ["BA"]
RHO0_FIXED = 0.5


# Parameters to scan
SCAN_PARAM_1 = "gamma"
SCAN_PARAM_2 = "eta"

# "manual" runs only the listed pairs; "grid" uses the Cartesian product.
PAIR_SCAN_MODE = "manual"

MANUAL_PARAM_PAIRS = [
    (1, 1),
    (1, 0),
    (0, 1),
    (0, 0),
]

PARAM_1_VALUES = [0, 0.5, 1.0]
PARAM_2_VALUES = [0, 0.5, 1.0]


SUPPORTED_SCAN_PARAMS = {
    "T",
    "lam",
    "m",
    "r",
    "c",
    "kappa",
    "mu",
    "alpha",
    "beta",
    "gamma",
    "eta",
    "rho0",
}

INTEGER_PARAMS = {"T", "m"}


def validate_scan_config() -> None:
    """Validate parameter names and the selected sweep mode."""
    if SCAN_PARAM_1 == SCAN_PARAM_2:
        raise ValueError("SCAN_PARAM_1 and SCAN_PARAM_2 must be different.")

    for name in (SCAN_PARAM_1, SCAN_PARAM_2):
        if name not in SUPPORTED_SCAN_PARAMS:
            raise ValueError(
                f"Unsupported scan parameter: {name}. "
                f"Allowed parameters: {sorted(SUPPORTED_SCAN_PARAMS)}"
            )

    if PAIR_SCAN_MODE not in {"manual", "grid"}:
        raise ValueError('PAIR_SCAN_MODE must be either "manual" or "grid".')

    if PAIR_SCAN_MODE == "manual" and not MANUAL_PARAM_PAIRS:
        raise ValueError("MANUAL_PARAM_PAIRS cannot be empty in manual mode.")

    if PAIR_SCAN_MODE == "grid" and (not PARAM_1_VALUES or not PARAM_2_VALUES):
        raise ValueError(
            "PARAM_1_VALUES and PARAM_2_VALUES cannot be empty in grid mode."
        )


def build_param_pairs() -> list[tuple[Any, Any]]:
    """Build the parameter pairs used in the sweep."""
    if PAIR_SCAN_MODE == "manual":
        pairs = list(MANUAL_PARAM_PAIRS)
    else:
        pairs = list(product(PARAM_1_VALUES, PARAM_2_VALUES))

    for pair in pairs:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError(
                f"Invalid parameter pair {pair}; each pair must contain two values."
            )

    return [(pair[0], pair[1]) for pair in pairs]


def normalize_param_value(param_name: str, value: Any) -> Any:
    """Convert integer-valued model parameters to int."""
    if param_name in INTEGER_PARAMS:
        value_float = float(value)
        if not value_float.is_integer():
            raise ValueError(
                f"Parameter {param_name} must be an integer; received {value}."
            )
        return int(value_float)
    return value


def inject_param_pair(pair: tuple[Any, Any]) -> dict:
    """Map a two-value scan pair to model keyword arguments."""
    value_1, value_2 = pair
    injected = {}

    if SCAN_PARAM_1 != "rho0":
        injected[SCAN_PARAM_1] = normalize_param_value(SCAN_PARAM_1, value_1)

    if SCAN_PARAM_2 != "rho0":
        injected[SCAN_PARAM_2] = normalize_param_value(SCAN_PARAM_2, value_2)

    return injected


def build_network_configs(
    network_types: list[str],
    rho0_fixed: float,
) -> list[dict]:
    """Build initial-network and strategy-file templates."""
    if SCAN_PARAM_1 == "rho0":
        strat_template = "{net}_node_strategies_rho0_{value[0]:.1f}.csv"
    elif SCAN_PARAM_2 == "rho0":
        strat_template = "{net}_node_strategies_rho0_{value[1]:.1f}.csv"
    else:
        strat_template = (
            f"{{net}}_node_strategies_rho0_{rho0_fixed:.1f}.csv"
        )

    return [
        {
            "name": net,
            "adj_template": "{net}_adjacency_matrix_n0_100.csv",
            "strat_template": strat_template,
        }
        for net in network_types
    ]


validate_scan_config()

PARAM_PAIRS = build_param_pairs()
PARAM_PAIR_NAME = f"{SCAN_PARAM_1}_{SCAN_PARAM_2}"

PAIR_LABEL_FORMAT = (
    f"{SCAN_PARAM_1}={{value[0]:g}}_"
    f"{SCAN_PARAM_2}={{value[1]:g}}"
)

NETWORKS = build_network_configs(
    NETWORK_TYPES_TO_RUN,
    RHO0_FIXED,
)

CONFIG_PARAM_PAIR = dict(
    param_name=PARAM_PAIR_NAME,
    param_values=PARAM_PAIRS,
    base_data_dir=BASE_DATA_DIR,
    root_out=str(RESULTS_DIR / "{param}_output_change"),
    label_format=PAIR_LABEL_FORMAT,
    per_value_kwargs_injector=inject_param_pair,
    networks=NETWORKS,
)


def main() -> None:
    """Run the configured R-TCN-PGG parameter-pair sweep."""
    print("=" * 72)
    print("R-TCN-PGG parameter-pair sweep")
    print(f"Parameter 1 : {SCAN_PARAM_1}")
    print(f"Parameter 2 : {SCAN_PARAM_2}")
    print(f"Mode        : {PAIR_SCAN_MODE}")
    print(f"Pairs       : {PARAM_PAIRS}")
    print(f"Networks    : {NETWORK_TYPES_TO_RUN}")
    print(f"Output root : {RESULTS_DIR / (PARAM_PAIR_NAME + '_output_change')}")
    print("=" * 72)

    run_param_sweep(
        fixed_sim_args=COMMON_ARGS,
        also_excel=True,
        **CONFIG_PARAM_PAIR,
    )


if __name__ == "__main__":
    main()
