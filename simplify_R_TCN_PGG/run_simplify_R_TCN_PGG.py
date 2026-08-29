# -*- coding: utf-8 -*-
"""Run the local gamma-eta parameter scan used for the phase-diagram analysis."""
from __future__ import annotations

from pathlib import Path

from simplify_R_TCN_PGG import run_grid_scan_with_structured_outputs


# Input files
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
DATA_DIR = REPO_ROOT / "data"
RESULTS_DIR = REPO_ROOT / "results"

DATA_ROOT_ADJ = str(DATA_DIR / "initial")
DATA_ROOT_STRAT = str(DATA_DIR / "initial")
ADJ_FILE_TMPL = "{net}_adjacency_matrix_n0_100.csv"
STRAT_FILE_TMPL = "{net}_node_strategies_rho0_0.5.csv"

NETS = ["BA"]


PARAM_X = {
    "name": "eta",
    "values": [
        0.0493, 0.0515, 0.0536, 0.0557, 0.0578,
        0.0599, 0.0621, 0.0642, 0.0663, 0.0684,
        0.0705,
        0.0726, 0.0747, 0.0768, 0.0789, 0.0810,
        0.0832, 0.0853, 0.0874, 0.0895, 0.0916,
    ],
}

PARAM_Y = {
    "name": "gamma",
    "values": [
        0.5316, 0.5511, 0.5705, 0.5900, 0.6094,
        0.6289, 0.6484, 0.6678, 0.6873, 0.7067,
        0.7262,
        0.7457, 0.7651, 0.7846, 0.8040, 0.8235,
        0.8430, 0.8624, 0.8819, 0.9013, 0.9209,
    ],
}

# Output directory
OUT_ROOT_TMPL = str(RESULTS_DIR / "{px}_{py}_local")
PROJECT_NAME_TMPL = "{net}_{px}_{py}"


# Monte Carlo settings
NUM_RUNS = 50
N_JOBS = 20
SEED = 42
FINAL_WINDOW = 100


# Statistical settings
CI_LEVEL = 0.95
SIGNIFICANCE_ALPHA = 0.05
SIGNIFICANCE_TEST = "paired"  # "paired" or "welch"
REFERENCE_PARAM_PAIR = None
WRITE_ALL_PAIRWISE_TESTS = False


# Model parameters
BASE_CFG = dict(
    T=3000,
    lam=1,
    m=2,
    r=3.5,
    c=1.0,
    kappa=0.5,
    mu=0.1,
    beta=0.8,
    alpha=0.2,
    gamma=1.0,
    eta=1.0,
)


def main() -> None:
    run_grid_scan_with_structured_outputs(
        param_x=PARAM_X,
        param_y=PARAM_Y,
        base_cfg=BASE_CFG,
        data_root_adj=DATA_ROOT_ADJ,
        data_root_strat=DATA_ROOT_STRAT,
        adj_file_tmpl=ADJ_FILE_TMPL,
        strat_file_tmpl=STRAT_FILE_TMPL,
        nets=NETS,
        out_root_tmpl=OUT_ROOT_TMPL,
        project_name_tmpl=PROJECT_NAME_TMPL,
        num_runs=NUM_RUNS,
        n_jobs=N_JOBS,
        seed=SEED,
        final_window=FINAL_WINDOW,
        ci_level=CI_LEVEL,
        significance_alpha=SIGNIFICANCE_ALPHA,
        significance_test=SIGNIFICANCE_TEST,
        reference_param_pair=REFERENCE_PARAM_PAIR,
        write_all_pairwise_tests=WRITE_ALL_PAIRWISE_TESTS,
    )


if __name__ == "__main__":
    main()
