"""Statistical analysis of cooperation rates across seven network models."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data" / "coop"
OUTPUT_DIR = PROJECT_ROOT / "results" / "cooperation_significance_analysis"
OUTPUT_EXCEL = OUTPUT_DIR / "cooperation_significance_analysis.xlsx"

N_MODELS = 7
N_RUNS = 50
STEADY_STATE_STEPS = 100
ALPHA = 0.05
CONFIDENCE_LEVEL = 0.95

# Permutation settings used in the manuscript.
N_PERMUTATIONS = 100_000
RANDOM_SEED = 20260823
PAIRWISE_BATCH_SIZE = 5_000
OMNIBUS_BATCH_SIZE = 1_000
INTERACTION_BATCH_SIZE = 2_000

MODEL_FILES = {
    i: DATA_DIR / f"Model{i}_cooperation_ratio.csv"
    for i in range(1, N_MODELS + 1)
}

OUTCOMES = {
    "Y1": "Full-trajectory average cooperation rate",
    "Y2": f"Steady-state cooperation rate (last {STEADY_STATE_STEPS} steps)",
}


def load_model_file(model_index: int) -> dict[str, np.ndarray]:
    path = MODEL_FILES[model_index]
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing input file: {path}\n"
            f"Expected Model{model_index}_cooperation_ratio.csv under data/coop/."
        )

    df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]

    expected_columns = N_RUNS + 2
    if df.shape[1] != expected_columns:
        raise ValueError(
            f"{path.name} must contain {expected_columns} columns; "
            f"found {df.shape[1]}.\n"
            "Expected format: t, run0, run1, ..., run49, average."
        )

    t_col = df.columns[0]
    run_cols = [f"run{i}" for i in range(N_RUNS)]
    missing = [c for c in run_cols if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name} is missing run columns: {missing}")

    selected = df[[t_col] + run_cols].copy()
    selected.columns = ["t"] + run_cols

    for col in selected.columns:
        selected[col] = pd.to_numeric(selected[col], errors="coerce")

    bad = selected.isna().sum()
    bad = bad[bad > 0]
    if not bad.empty:
        raise ValueError(f"{path.name} contains missing or non-numeric values: {bad.to_dict()}")

    selected = selected.sort_values("t").reset_index(drop=True)
    if len(selected) < STEADY_STATE_STEPS:
        raise ValueError(
            f"{path.name} has {len(selected)} time points, fewer than the "
            f"required final window of {STEADY_STATE_STEPS}."
        )

    t = selected["t"].to_numpy(dtype=float)
    if np.any(np.diff(t) <= 0):
        raise ValueError(f"{path.name}: t must be strictly increasing with no duplicates.")

    runs = selected[run_cols].to_numpy(dtype=float)

    # Y1: mean cooperation rate over the full trajectory.
    y1 = np.mean(runs, axis=0)
    # Y2: mean cooperation rate over the final analysis window.
    y2 = np.mean(runs[-STEADY_STATE_STEPS:, :], axis=0)

    return {"t": t, "runs": runs, "Y1": y1, "Y2": y2}


def load_all_models() -> dict[int, dict[str, np.ndarray]]:
    data = {}
    for model_index in range(1, N_MODELS + 1):
        data[model_index] = load_model_file(model_index)
        print(f"Loaded: {MODEL_FILES[model_index].name} -> Model {model_index}")
    return data


def holm_adjust(p_values: np.ndarray) -> np.ndarray:
    p = np.asarray(p_values, dtype=float)
    m = p.size
    order = np.argsort(p)
    sorted_p = p[order]
    adjusted_sorted = np.empty(m, dtype=float)

    running_max = 0.0
    for rank, raw_p in enumerate(sorted_p):
        candidate = min(1.0, (m - rank) * raw_p)
        running_max = max(running_max, candidate)
        adjusted_sorted[rank] = running_max

    adjusted = np.empty(m, dtype=float)
    adjusted[order] = adjusted_sorted
    return adjusted


def t_ci_half_width(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    n = values.size
    if n < 2:
        return 0.0
    sd = float(np.std(values, ddof=1))
    if np.isclose(sd, 0.0):
        return 0.0
    critical = float(stats.t.ppf((1.0 + CONFIDENCE_LEVEL) / 2.0, df=n - 1))
    return critical * sd / np.sqrt(n)


def plus_one_p(extreme_count: int, n_permutations: int) -> float:
    return float((extreme_count + 1.0) / (n_permutations + 1.0))


def make_descriptive_statistics(model_data: dict[int, dict[str, np.ndarray]]) -> pd.DataFrame:
    rows = []
    for model_index in range(1, N_MODELS + 1):
        y1 = model_data[model_index]["Y1"]
        y2 = model_data[model_index]["Y2"]
        rows.append({
            "model": f"Model {model_index}",
            "Y1_mean": float(np.mean(y1)),
            "Y1_95CI_half_width": t_ci_half_width(y1),
            "Y1_SD": float(np.std(y1, ddof=1)),
            "Y2_mean": float(np.mean(y2)),
            "Y2_95CI_half_width": t_ci_half_width(y2),
            "Y2_SD": float(np.std(y2, ddof=1)),
        })
    return pd.DataFrame(rows)


def classical_f_statistic(groups: list[np.ndarray]) -> float:
    groups = [np.asarray(g, dtype=float) for g in groups]
    sizes = np.array([g.size for g in groups], dtype=float)
    means = np.array([np.mean(g) for g in groups], dtype=float)
    pooled = np.concatenate(groups)
    grand_mean = float(np.mean(pooled))

    ss_between = float(np.sum(sizes * (means - grand_mean) ** 2))
    ss_within = float(sum(np.sum((g - np.mean(g)) ** 2) for g in groups))
    df_between = len(groups) - 1
    df_within = pooled.size - len(groups)

    if np.isclose(ss_within, 0.0):
        return np.inf if ss_between > 0 else 0.0
    return (ss_between / df_between) / (ss_within / df_within)


def omnibus_permutation_anova(
    groups: list[np.ndarray],
    n_permutations: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    """Permutation ANOVA using the classical F statistic."""
    groups = [np.asarray(g, dtype=float) for g in groups]
    observed_f = classical_f_statistic(groups)

    sizes = [g.size for g in groups]
    sizes_array = np.asarray(sizes, dtype=float)
    pooled = np.concatenate(groups)
    n_total = pooled.size
    k = len(groups)
    grand_mean = float(np.mean(pooled))
    total_sum_squares = float(np.sum(pooled ** 2))
    boundaries = np.cumsum([0] + sizes)

    extreme = 0
    completed = 0
    while completed < n_permutations:
        batch = min(OMNIBUS_BATCH_SIZE, n_permutations - completed)
        random_keys = rng.random((batch, n_total))
        order = np.argsort(random_keys, axis=1)
        permuted = pooled[order]

        group_sums = np.empty((batch, k), dtype=float)
        group_means = np.empty((batch, k), dtype=float)
        for g_idx in range(k):
            start, end = boundaries[g_idx], boundaries[g_idx + 1]
            group_sums[:, g_idx] = np.sum(permuted[:, start:end], axis=1)
            group_means[:, g_idx] = group_sums[:, g_idx] / sizes[g_idx]

        ss_between = np.sum(
            sizes_array[None, :] * (group_means - grand_mean) ** 2,
            axis=1,
        )
        ss_within = total_sum_squares - np.sum(
            (group_sums ** 2) / sizes_array[None, :], axis=1
        )

        df_between = k - 1
        df_within = n_total - k
        with np.errstate(divide="ignore", invalid="ignore"):
            f_perm = (ss_between / df_between) / (ss_within / df_within)

        tolerance = max(1e-15, abs(observed_f) * 1e-12)
        extreme += int(np.sum(f_perm >= observed_f - tolerance))
        completed += batch

    return float(observed_f), plus_one_p(extreme, n_permutations)


def run_omnibus_tests(model_data: dict[int, dict[str, np.ndarray]]) -> pd.DataFrame:
    rows = []
    raw_p_values = []

    for outcome_index, outcome in enumerate(("Y1", "Y2")):
        groups = [model_data[i][outcome] for i in range(1, N_MODELS + 1)]
        rng = np.random.default_rng(RANDOM_SEED + 10_000 + outcome_index)
        f_stat, p_raw = omnibus_permutation_anova(
            groups, N_PERMUTATIONS, rng
        )
        rows.append({
            "outcome": outcome,
            "outcome_definition": OUTCOMES[outcome],
            "F_statistic": f_stat,
            "P_raw": p_raw,
        })
        raw_p_values.append(p_raw)

    p_holm = holm_adjust(np.asarray(raw_p_values))
    for row, adjusted_p in zip(rows, p_holm):
        row["P_holm"] = float(adjusted_p)
        row["significant"] = bool(adjusted_p < ALPHA)
        row["conclusion"] = (
            "Seven models differ significantly overall."
            if adjusted_p < ALPHA
            else "No significant overall difference among the seven models."
        )
    return pd.DataFrame(rows)


def interaction_summary(
    model_data: dict[int, dict[str, np.ndarray]], outcome: str
) -> dict[str, float]:
    """
    M1=R1T1, M2=R1T0, M3=R0T1, M4=R0T0
    I = (M1-M3) - (M2-M4) = M1-M2-M3+M4
    """
    means = {i: float(np.mean(model_data[i][outcome])) for i in range(1, 5)}
    m1, m2, m3, m4 = means[1], means[2], means[3], means[4]
    return {
        "reputation_effect_without_TC": m2 - m4,
        "reputation_effect_with_TC": m1 - m3,
        "TC_effect_without_reputation": m3 - m4,
        "TC_effect_with_reputation": m1 - m2,
        "interaction_contrast": m1 - m2 - m3 + m4,
    }


def freedman_lane_interaction_test(
    m1: np.ndarray,
    m2: np.ndarray,
    m3: np.ndarray,
    m4: np.ndarray,
    n_permutations: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    """Two-sided Freedman-Lane residual permutation test for the interaction."""
    groups = [np.asarray(x, dtype=float) for x in (m1, m2, m3, m4)]
    sizes = [g.size for g in groups]
    y = np.concatenate(groups)

    reputation = np.concatenate([
        np.ones(sizes[0]), np.ones(sizes[1]),
        np.zeros(sizes[2]), np.zeros(sizes[3])
    ])
    triadic = np.concatenate([
        np.ones(sizes[0]), np.zeros(sizes[1]),
        np.ones(sizes[2]), np.zeros(sizes[3])
    ])

    x_reduced = np.column_stack([np.ones(y.size), reputation, triadic])
    beta_reduced, *_ = np.linalg.lstsq(x_reduced, y, rcond=None)
    fitted = x_reduced @ beta_reduced
    residuals = y - fitted

    weights = np.concatenate([
        np.full(sizes[0],  1.0 / sizes[0]),
        np.full(sizes[1], -1.0 / sizes[1]),
        np.full(sizes[2], -1.0 / sizes[2]),
        np.full(sizes[3],  1.0 / sizes[3]),
    ])

    observed = float(np.dot(weights, y))
    fitted_contrast = float(np.dot(weights, fitted))

    extreme = 0
    completed = 0
    n_total = y.size
    while completed < n_permutations:
        batch = min(INTERACTION_BATCH_SIZE, n_permutations - completed)
        random_keys = rng.random((batch, n_total))
        order = np.argsort(random_keys, axis=1)
        permuted_residuals = residuals[order]
        permutation_statistics = fitted_contrast + permuted_residuals @ weights

        tolerance = max(1e-15, abs(observed) * 1e-12)
        extreme += int(np.sum(
            np.abs(permutation_statistics) >= abs(observed) - tolerance
        ))
        completed += batch

    return observed, plus_one_p(extreme, n_permutations)


def run_interaction_tests(model_data: dict[int, dict[str, np.ndarray]]) -> pd.DataFrame:
    rows = []
    raw_p_values = []

    for outcome_index, outcome in enumerate(("Y1", "Y2")):
        summary = interaction_summary(model_data, outcome)
        rng = np.random.default_rng(RANDOM_SEED + 20_000 + outcome_index)
        observed, p_raw = freedman_lane_interaction_test(
            model_data[1][outcome],
            model_data[2][outcome],
            model_data[3][outcome],
            model_data[4][outcome],
            N_PERMUTATIONS,
            rng,
        )

        if not np.isclose(
            observed, summary["interaction_contrast"], rtol=1e-10, atol=1e-12
        ):
            raise RuntimeError(f"Inconsistent interaction contrast for {outcome}.")

        direction = (
            "positive / super-additive" if observed > 0
            else "negative / sub-additive" if observed < 0
            else "zero"
        )
        rows.append({
            "outcome": outcome,
            "outcome_definition": OUTCOMES[outcome],
            **summary,
            "interaction_direction": direction,
            "P_raw": p_raw,
        })
        raw_p_values.append(p_raw)

    p_holm = holm_adjust(np.asarray(raw_p_values))
    for row, adjusted_p in zip(rows, p_holm):
        row["P_holm"] = float(adjusted_p)
        row["significant"] = bool(adjusted_p < ALPHA)
        interaction = float(row["interaction_contrast"])
        if adjusted_p < ALPHA and interaction > 0:
            conclusion = "Significant positive interaction on the additive cooperation-rate scale."
        elif adjusted_p < ALPHA and interaction < 0:
            conclusion = "Significant negative (sub-additive) interaction on the raw cooperation-rate scale."
        else:
            conclusion = "No statistically significant reputation × triadic-closure interaction."
        row["conclusion"] = conclusion

    return pd.DataFrame(rows)


def independent_mean_difference_permutation_test(
    control: np.ndarray,
    comparator: np.ndarray,
    n_permutations: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    """One-sided permutation test for mean(Model 1) > mean(comparator)."""
    control = np.asarray(control, dtype=float)
    comparator = np.asarray(comparator, dtype=float)
    observed = float(np.mean(control) - np.mean(comparator))

    pooled = np.concatenate([control, comparator])
    n_control = control.size
    n_comparator = comparator.size
    total_sum = float(np.sum(pooled))

    extreme = 0
    completed = 0
    while completed < n_permutations:
        batch = min(PAIRWISE_BATCH_SIZE, n_permutations - completed)
        random_keys = rng.random((batch, pooled.size))
        selected_indices = np.argpartition(
            random_keys, kth=n_control - 1, axis=1
        )[:, :n_control]
        selected_sums = np.sum(pooled[selected_indices], axis=1)
        perm_control_mean = selected_sums / n_control
        perm_comparator_mean = (total_sum - selected_sums) / n_comparator
        perm_statistics = perm_control_mean - perm_comparator_mean

        tolerance = max(1e-15, abs(observed) * 1e-12)
        extreme += int(np.sum(perm_statistics >= observed - tolerance))
        completed += batch

    return observed, plus_one_p(extreme, n_permutations)


def run_pairwise_tests(model_data: dict[int, dict[str, np.ndarray]]) -> pd.DataFrame:
    """Run planned Model 1 comparisons with Holm correction within each outcome."""
    raw_results = {"Y1": [], "Y2": []}

    for outcome_index, outcome in enumerate(("Y1", "Y2")):
        control = model_data[1][outcome]
        for comparator_index in range(2, N_MODELS + 1):
            rng = np.random.default_rng(
                RANDOM_SEED + 30_000 + outcome_index * 100 + comparator_index
            )
            delta, p_raw = independent_mean_difference_permutation_test(
                control,
                model_data[comparator_index][outcome],
                N_PERMUTATIONS,
                rng,
            )
            raw_results[outcome].append((comparator_index, delta, p_raw))

    adjusted = {}
    for outcome in ("Y1", "Y2"):
        entries = raw_results[outcome]
        p_raw_array = np.asarray([e[2] for e in entries], dtype=float)
        p_holm_array = holm_adjust(p_raw_array)
        adjusted[outcome] = {}
        for entry, p_holm in zip(entries, p_holm_array):
            comparator_index, delta, p_raw = entry
            adjusted[outcome][comparator_index] = (
                float(delta), float(p_raw), float(p_holm)
            )

    rows = []
    for comparator_index in range(2, N_MODELS + 1):
        delta_y1, p_raw_y1, p_holm_y1 = adjusted["Y1"][comparator_index]
        delta_y2, p_raw_y2, p_holm_y2 = adjusted["Y2"][comparator_index]
        rows.append({
            "comparison": f"Model 1 vs Model {comparator_index}",
            "comparator": f"Model {comparator_index}",
            "Delta_Y1": delta_y1,
            "P_raw_Y1": p_raw_y1,
            "P_holm_Y1": p_holm_y1,
            "Delta_Y2": delta_y2,
            "P_raw_Y2": p_raw_y2,
            "P_holm_Y2": p_holm_y2,
        })

    return pd.DataFrame(rows)


def save_results(
    descriptive: pd.DataFrame,
    omnibus: pd.DataFrame,
    interaction: pd.DataFrame,
    pairwise: pd.DataFrame,
) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    omnibus_output = omnibus[[
        "outcome",
        "F_statistic",
        "P_holm",
        "significant",
        "conclusion",
    ]].copy()

    interaction_output = interaction[[
        "outcome",
        "reputation_effect_without_TC",
        "reputation_effect_with_TC",
        "TC_effect_without_reputation",
        "TC_effect_with_reputation",
        "interaction_contrast",
        "interaction_direction",
        "P_holm",
        "significant",
        "conclusion",
    ]].copy()

    pairwise_output = pairwise[[
        "comparison",
        "Delta_Y1",
        "P_holm_Y1",
        "Delta_Y2",
        "P_holm_Y2",
    ]].copy()

    try:
        with pd.ExcelWriter(OUTPUT_EXCEL, engine="openpyxl") as writer:
            descriptive.to_excel(writer, sheet_name="descriptive_statistics", index=False)
            omnibus_output.to_excel(writer, sheet_name="omnibus_tests", index=False)
            interaction_output.to_excel(writer, sheet_name="interaction_tests", index=False)
            pairwise_output.to_excel(writer, sheet_name="pairwise_tests", index=False)
    except ImportError as exc:
        raise ImportError(
            "Saving Excel output requires openpyxl. Install it with: pip install openpyxl"
        ) from exc


def format_p(p: float) -> str:
    return "<0.0001" if p < 0.0001 else f"{p:.4f}"


def print_compact_results(
    descriptive: pd.DataFrame,
    omnibus: pd.DataFrame,
    interaction: pd.DataFrame,
    pairwise: pd.DataFrame,
) -> None:
    print("\n===== Table 4: descriptive statistics =====")
    print(descriptive.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n===== Seven-model omnibus tests =====")
    for _, row in omnibus.iterrows():
        print(
            f"{row['outcome']}: F={row['F_statistic']:.4f}, "
            f"P_holm={format_p(float(row['P_holm']))}"
        )

    print("\n===== Reputation × triadic-closure interaction =====")
    for _, row in interaction.iterrows():
        print(
            f"{row['outcome']}: interaction={row['interaction_contrast']:.4f}, "
            f"P_holm={format_p(float(row['P_holm']))}, "
            f"{row['interaction_direction']}"
        )
        print(
            f"  reputation effect: without TC={row['reputation_effect_without_TC']:.4f}, "
            f"with TC={row['reputation_effect_with_TC']:.4f}"
        )
        print(
            f"  triadic-closure effect: without reputation={row['TC_effect_without_reputation']:.4f}, "
            f"with reputation={row['TC_effect_with_reputation']:.4f}"
        )

    print("\n===== Table 5: Model 1 planned pairwise comparisons =====")
    print(
        pairwise[["comparison", "Delta_Y1", "P_holm_Y1", "Delta_Y2", "P_holm_Y2"]]
        .to_string(index=False, float_format=lambda x: f"{x:.6g}")
    )
    print(f"\nSaved to: {OUTPUT_EXCEL}")


def run() -> None:
    model_data = load_all_models()

    descriptive = make_descriptive_statistics(model_data)
    omnibus = run_omnibus_tests(model_data)
    interaction = run_interaction_tests(model_data)
    pairwise = run_pairwise_tests(model_data)

    save_results(descriptive, omnibus, interaction, pairwise)
    print_compact_results(descriptive, omnibus, interaction, pairwise)


if __name__ == "__main__":
    run()
