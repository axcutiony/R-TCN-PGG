# -*- coding: utf-8 -*-
"""Run parameter-pair sweeps for the R-TCN-PGG rewiring comparator.

Edit the configuration below, then run::

    python run_R_TCN_PGG_fixed_size_rewiring.py

Use ``--help`` for optional path and execution overrides. Default scientific
parameters, output names, and snapshot times match the supplied simulation.
"""
from __future__ import annotations

import argparse
from itertools import product
from multiprocessing import freeze_support
from pathlib import Path
from typing import Any

from R_TCN_PGG_fixed_size_rewiring import run_param_sweep


# Resolve default paths relative to this file, not the shell's working directory.
PROJECT_ROOT = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Simulation and Monte Carlo settings (original defaults retained)
# ---------------------------------------------------------------------------
COMMON_ARGS = dict(
    num_runs=50,
    n_jobs=20,
    seed=42,
    T=3000,
    lam=1.0,
    m=2,
    gamma=1.0,
    eta=1.0,
    theta=0.5,
    # Base paths are exact and incremental. These settings concern G_pgg only.
    path_length_mode="sampled",
    path_sample_size=512,
    # Numerical accuracy controls only; no model probability is changed.
    path_relative_tolerance=0.01,
    path_validation_interval=1000,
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

# ---------------------------------------------------------------------------
# Input networks and parameter-pair sweep
# ---------------------------------------------------------------------------
NETWORK_TYPES_TO_RUN = ["BA"]
RHO0_FIXED = 0.5
BASE_DATA_DIR = PROJECT_ROOT / "initial"
ROOT_OUT = PROJECT_ROOT / "{param}_output_change_dual"
ALSO_EXCEL = True

SCAN_PARAM_1 = "gamma"
SCAN_PARAM_2 = "eta"
PAIR_SCAN_MODE = "manual"  # "manual" uses pairs; "grid" takes a Cartesian product.
MANUAL_PARAM_PAIRS = [(1, 1)]
PARAM_1_VALUES = [1.0]
PARAM_2_VALUES = [1.0]

SUPPORTED_SCAN_PARAMS = {
    "T", "lam", "m", "r", "c", "kappa", "mu", "alpha", "beta",
    "gamma", "eta", "theta", "rho0",
}
INTEGER_PARAMS = {"T", "m"}


def validate_scan_config() -> None:
    """Validate the configured scan axes and pair-selection mode."""
    if SCAN_PARAM_1 == SCAN_PARAM_2:
        raise ValueError("SCAN_PARAM_1 and SCAN_PARAM_2 must be different.")
    for name in (SCAN_PARAM_1, SCAN_PARAM_2):
        if name not in SUPPORTED_SCAN_PARAMS:
            raise ValueError(
                f"Unsupported scan parameter: {name}. "
                f"Allowed parameters: {sorted(SUPPORTED_SCAN_PARAMS)}"
            )
    if PAIR_SCAN_MODE not in {"manual", "grid"}:
        raise ValueError('PAIR_SCAN_MODE must be "manual" or "grid".')
    if PAIR_SCAN_MODE == "manual" and not MANUAL_PARAM_PAIRS:
        raise ValueError("MANUAL_PARAM_PAIRS must not be empty in manual mode.")
    if PAIR_SCAN_MODE == "grid" and (not PARAM_1_VALUES or not PARAM_2_VALUES):
        raise ValueError("Both parameter-value lists are required in grid mode.")


def build_param_pairs() -> list[tuple[Any, Any]]:
    """Build explicit parameter pairs without changing their order."""
    if PAIR_SCAN_MODE == "manual":
        pairs = list(MANUAL_PARAM_PAIRS)
    else:
        pairs = list(product(PARAM_1_VALUES, PARAM_2_VALUES))
    for pair in pairs:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError(f"Each parameter pair must contain two values: {pair}")
    return [(pair[0], pair[1]) for pair in pairs]


def normalize_param_value(param_name: str, value: Any) -> Any:
    """Reject fractional values for integer-valued scan parameters."""
    if param_name in INTEGER_PARAMS:
        value_float = float(value)
        if not value_float.is_integer():
            raise ValueError(f"{param_name} must be an integer; got {value}.")
        return int(value_float)
    return value


def inject_param_pair(pair: tuple[Any, Any]) -> dict:
    """Apply scanned values; rho0 selects an input strategy file instead."""
    value_1, value_2 = pair
    injected = {}
    if SCAN_PARAM_1 != "rho0":
        injected[SCAN_PARAM_1] = normalize_param_value(SCAN_PARAM_1, value_1)
    if SCAN_PARAM_2 != "rho0":
        injected[SCAN_PARAM_2] = normalize_param_value(SCAN_PARAM_2, value_2)
    return injected


def build_network_configs(network_types: list[str], rho0_fixed: float) -> list[dict]:
    """Resolve the strategy filename pattern for the selected initial density."""
    if SCAN_PARAM_1 == "rho0":
        strat_tpl = "{net}_node_strategies_rho0_{value[0]:.1f}.csv"
    elif SCAN_PARAM_2 == "rho0":
        strat_tpl = "{net}_node_strategies_rho0_{value[1]:.1f}.csv"
    else:
        strat_tpl = f"{{net}}_node_strategies_rho0_{rho0_fixed:.1f}.csv"
    return [
        {
            "name": net,
            "adj_template": "{net}_adjacency_matrix_n0_100.csv",
            "strat_template": strat_tpl,
        }
        for net in network_types
    ]


def _nonnegative_int(value: str) -> int:
    result = int(value)
    if result < 0:
        raise argparse.ArgumentTypeError("Expected a nonnegative integer.")
    return result


def _positive_int(value: str) -> int:
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer.")
    return result


def _check_input_files(networks: list[dict], pairs: list[tuple], data_dir: Path) -> None:
    """Report all missing inputs before creating output directories or workers."""
    missing = set()
    for network in networks:
        for pair in pairs:
            for key in ("adj_template", "strat_template"):
                relative = network[key].format(net=network["name"], value=pair)
                path = data_dir / relative
                if not path.is_file():
                    missing.add(str(path))
    if missing:
        raise FileNotFoundError(
            "Required input CSV files are missing:\n  "
            + "\n  ".join(sorted(missing))
            + "\nPlace the original study inputs in initial/ or use --data-dir. "
              "See initial/README.md."
        )


def main(argv: list[str] | None = None) -> None:
    """Parse execution overrides and run the configured sweep."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=BASE_DATA_DIR,
                        help="Directory containing the initial input CSV files.")
    parser.add_argument("--output-dir", type=Path, default=ROOT_OUT,
                        help="Output root; an optional {param} placeholder is supported.")
    parser.add_argument("--num-runs", type=_positive_int,
                        help="Override the number of independent Monte Carlo runs.")
    parser.add_argument("--n-jobs", type=_positive_int,
                        help="Override the number of worker processes.")
    parser.add_argument("--steps", type=_nonnegative_int,
                        help="Override T (unless T is itself a scanned parameter).")
    parser.add_argument("--seed", type=_nonnegative_int,
                        help="Override the master random seed.")
    parser.add_argument("--no-excel", action="store_true",
                        help="Write CSV summaries without Excel workbooks.")
    args = parser.parse_args(argv)

    validate_scan_config()
    pairs = build_param_pairs()
    param_name = f"{SCAN_PARAM_1}_{SCAN_PARAM_2}"
    label_format = f"{SCAN_PARAM_1}={{value[0]:g}}_{SCAN_PARAM_2}={{value[1]:g}}"
    networks = build_network_configs(NETWORK_TYPES_TO_RUN, RHO0_FIXED)
    fixed_args = dict(COMMON_ARGS)
    for field, value in (
        ("num_runs", args.num_runs), ("n_jobs", args.n_jobs),
        ("T", args.steps), ("seed", args.seed),
    ):
        if value is not None:
            fixed_args[field] = value

    data_dir = args.data_dir.expanduser().resolve()
    output_dir = str(args.output_dir.expanduser().resolve())
    _check_input_files(networks, pairs, data_dir)

    print("=" * 72)
    print("R-TCN-PGG: snapshot-wise fixed-size rewiring parameter sweep")
    print(f"Parameters  : {SCAN_PARAM_1}, {SCAN_PARAM_2}")
    print(f"Mode / pairs: {PAIR_SCAN_MODE} / {pairs}")
    print(f"Networks    : {NETWORK_TYPES_TO_RUN}")
    print(f"MC          : {fixed_args['num_runs']} runs; "
          f"seed_i = {fixed_args['seed']} + 7919*i")
    print(f"Output root : {output_dir.format(param=param_name)}")
    print("=" * 72)
    run_param_sweep(
        fixed_sim_args=fixed_args,
        also_excel=ALSO_EXCEL and not args.no_excel,
        param_name=param_name,
        param_values=pairs,
        base_data_dir=str(data_dir),
        root_out=output_dir,
        label_format=label_format,
        per_value_kwargs_injector=inject_param_pair,
        networks=networks,
    )


if __name__ == "__main__":
    freeze_support()
    main()
