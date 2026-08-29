# -*- coding: utf-8 -*-
"""Simulation and parameter-scan utilities for the reputation-driven triadic-closure PGG model.

The module provides optimized single-run simulations, Monte Carlo summaries,
and two-parameter grid scans with structured CSV outputs.
"""

from __future__ import annotations

import math
import os
import time
from statistics import NormalDist
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple
from collections import deque
from functools import lru_cache

import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed

try:
    from scipy import stats as _scipy_stats
except Exception:
    _scipy_stats = None


# =========================
# Input loading
# =========================

def _read_adjacency_safely(adj_path: str) -> pd.DataFrame:
    """Read an adjacency matrix and return a symmetric, binary, loop-free matrix."""
    try:
        adj_df = pd.read_csv(adj_path, header=0)
        adj_df.columns = [int(c) for c in adj_df.columns]
        if adj_df.shape[0] != adj_df.shape[1]:
            raise ValueError("Adjacency matrix is not square; retrying with index_col=0.")
        adj_df.index = adj_df.columns
    except Exception:
        adj_df = pd.read_csv(adj_path, index_col=0)
        adj_df.index = adj_df.index.astype(int)
        adj_df.columns = adj_df.columns.astype(int)
        adj_df = adj_df.loc[adj_df.index, adj_df.index]

    vals = adj_df.values.copy()
    np.fill_diagonal(vals, 0)
    vals = ((vals + vals.T) > 0).astype(np.uint8)
    return pd.DataFrame(vals, index=adj_df.index, columns=adj_df.columns)


@lru_cache(maxsize=None)
def _load_initial_inputs_cached(adj_path: str, strat_path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Tuple[int, ...]]:
    """Load and cache the initial network and strategy state for repeated simulations."""
    adj_df = _read_adjacency_safely(adj_path)

    labels = adj_df.index.to_numpy(dtype=int)
    order = np.argsort(labels)
    labels_sorted = labels[order]
    adj = adj_df.values[np.ix_(order, order)].astype(np.uint8, copy=False)

    # Store each undirected edge once using the upper triangle.
    u, v = np.where(np.triu(adj, k=1) > 0)
    edges_u0 = u.astype(np.int32, copy=False)
    edges_v0 = v.astype(np.int32, copy=False)

    n0 = int(adj.shape[0])
    neigh: List[List[int]] = [[] for _ in range(n0)]
    for a, b in zip(edges_u0.tolist(), edges_v0.tolist()):
        neigh[a].append(b)
        neigh[b].append(a)
    deg0 = np.fromiter((len(neigh[i]) for i in range(n0)), dtype=np.int32, count=n0)

    strat_df = pd.read_csv(strat_path)
    if not {"node", "strategy"}.issubset(strat_df.columns):
        raise ValueError(f"Strategy file must contain 'node' and 'strategy' columns: {strat_path}")
    strat_map = dict(zip(strat_df["node"].astype(int).tolist(), strat_df["strategy"].astype(int).tolist()))

    strat0 = np.zeros(n0, dtype=np.float64)
    for pos, lab in enumerate(labels_sorted.tolist()):
        strat0[pos] = float(strat_map.get(int(lab), 0))

    neighbors0: Tuple[int, ...] = tuple()  # placeholder for typing
    neighbors0 = tuple(tuple(row) for row in neigh)
    return edges_u0, edges_v0, deg0, strat0, neighbors0


# =========================
# Sampling utilities
# =========================

def _reputation_bound(alpha: float, beta: float) -> float:
    """Return the reputation bound alpha / (1 - beta)."""
    if alpha <= 0:
        return 0.0
    return float(alpha / (1.0 - beta))


def _softmax_choice_from_candidates(candidates: np.ndarray, reputation: np.ndarray, gamma: float, rng: np.random.Generator) -> int:
    """Sample one candidate with probability proportional to exp(gamma * reputation)."""
    if candidates.size == 1:
        return int(candidates[0])
    if gamma <= 0:
        return int(rng.choice(candidates))

    xs = reputation[candidates]
    m = float(xs.max())
    w = np.exp(gamma * (xs - m))
    sw = float(w.sum())
    if (not np.isfinite(sw)) or sw <= 0.0:
        return int(rng.choice(candidates))
    p = w / sw
    return int(rng.choice(candidates, p=p))


# =========================
# Public-goods-game payoff
# =========================

def public_goods_game_edges(
    n: int,
    e: int,
    edges_u: np.ndarray,
    edges_v: np.ndarray,
    deg: np.ndarray,
    strategies: np.ndarray,
    r: float,
    c: float,
) -> np.ndarray:
    """Compute one-round PGG payoffs for all nodes using the undirected edge list.

    U(i) = sum_{k in {i} U N(i)} share(k) - c * (deg(i) + 1) * s(i),
    where share(k) = r * c * n_C(k) / (deg(k) + 1).
    """
    if n <= 0:
        return np.zeros(0, dtype=np.float64)

    s = strategies[:n]  # float64, 0/1
    gsize = deg[:n].astype(np.float64) + 1.0

    if e <= 0:
        num_coop = s
        share = (r * c) * num_coop / gsize
        payoff = share - c * gsize * s
        return payoff

    u = edges_u[:e]
    v = edges_v[:e]

    neigh_coop = np.zeros(n, dtype=np.float64)
    np.add.at(neigh_coop, u, s[v])
    np.add.at(neigh_coop, v, s[u])

    num_coop = s + neigh_coop
    share = (r * c) * num_coop / gsize

    neigh_share = np.zeros(n, dtype=np.float64)
    np.add.at(neigh_share, u, share[v])
    np.add.at(neigh_share, v, share[u])

    payoff = share + neigh_share - c * gsize * s
    return payoff


# =========================
# Fermi strategy update
# =========================

def fermi_update_independent_fast(
    n: int,
    strategies: np.ndarray,
    payoffs: np.ndarray,
    neighbors: List[List[int]],
    kappa: float,
    mu: float,
    rng: np.random.Generator,
    out: np.ndarray,
) -> None:
    """Apply a synchronous Fermi strategy update to independently selected nodes."""
    out[:n] = strategies[:n]
    if n <= 0:
        return
    if mu <= 0:
        return

    # Draw the set of nodes that update in this round.
    upd = np.flatnonzero(rng.random(n) < mu)
    if upd.size == 0:
        return

    j = np.empty(upd.size, dtype=np.int32)
    valid = np.ones(upd.size, dtype=bool)
    for k, i in enumerate(upd.tolist()):
        neigh = neighbors[i]
        if not neigh:
            valid[k] = False
            continue
        j[k] = neigh[int(rng.integers(0, len(neigh)))]

    if not valid.all():
        upd = upd[valid]
        j = j[valid]
        if upd.size == 0:
            return

    x = (payoffs[upd] - payoffs[j]) / float(kappa)
    x = np.clip(x, -50.0, 50.0)
    p = 1.0 / (1.0 + np.exp(x))
    adopt = rng.random(upd.size) < p
    if np.any(adopt):
        out[upd[adopt]] = strategies[j[adopt]]


# =========================
# Network growth
# =========================

def add_one_node_circle_growth_fast(
    n: int,
    e: int,
    edges_u: np.ndarray,
    edges_v: np.ndarray,
    deg: np.ndarray,
    neighbors: List[List[int]],
    reputation: np.ndarray,
    m: int,
    gamma: float,
    eta: float,
    rng: np.random.Generator,
) -> Tuple[int, int]:
    """Add one node and up to m edges using reputation-biased mixed attachment.

    The first edge uses global reputation-biased attachment. Each subsequent
    edge uses triadic closure with probability eta and global attachment with
    probability 1 - eta. If no local candidate exists, global attachment is used.
    """
    new_node = n
    if m <= 0 or n <= 0:
        return new_node, e

    connected = np.zeros(n, dtype=bool)

    candidates_all = np.arange(n, dtype=np.int32)
    j = _softmax_choice_from_candidates(candidates_all, reputation, gamma, rng)

    # add edge (new_node, j)
    edges_u[e] = new_node
    edges_v[e] = j
    e += 1
    neighbors[new_node].append(int(j))
    neighbors[j].append(int(new_node))
    deg[new_node] += 1
    deg[j] += 1

    connected[j] = True
    last = int(j)
    num_conn = 1

    attempts = 0
    max_attempts = max(10, 2 * (n + 1))
    while num_conn < m and attempts < max_attempts:
        attempts += 1

        # Global candidates are old nodes not yet connected to the entrant.
        remain = np.flatnonzero(~connected).astype(np.int32, copy=False)
        if remain.size == 0:
            break

        neigh_last = neighbors[last]
        # Local candidates are eligible old neighbors of the previous attachment target.
        local_candidates = [v for v in neigh_last if (v < n and (not connected[v]))]

        choose_local = bool(local_candidates) and (rng.random() < float(eta))
        if choose_local:
            local_arr = np.asarray(local_candidates, dtype=np.int32)
            j2 = _softmax_choice_from_candidates(local_arr, reputation, gamma, rng)
        else:
            j2 = _softmax_choice_from_candidates(remain, reputation, gamma, rng)

        j2 = int(j2)
        if j2 < 0 or j2 >= n:
            continue
        if connected[j2]:
            continue

        edges_u[e] = new_node
        edges_v[e] = j2
        e += 1
        neighbors[new_node].append(j2)
        neighbors[j2].append(new_node)
        deg[new_node] += 1
        deg[j2] += 1

        connected[j2] = True
        last = j2
        num_conn += 1

    return new_node, e


# =========================
# Simulation configuration
# =========================

@dataclass(frozen=True)
class SimConfig:
    T: int
    lam: float
    m: int
    r: float
    c: float
    kappa: float
    beta: float
    mu: float
    alpha: float
    gamma: float
    eta: float
    adj_path: str
    strat_path: str
    seed: Optional[int] = None


def _validate_cfg(cfg: SimConfig) -> None:
    if not (0.0 <= cfg.lam <= 1.0):
        raise ValueError(f"lam must be in [0, 1]; received {cfg.lam}")
    if cfg.gamma < 0:
        raise ValueError(f"gamma must be >= 0; received {cfg.gamma}")
    if not (0.0 <= cfg.eta <= 1.0):
        raise ValueError(f"eta must be in [0, 1]; received {cfg.eta}")
    if not (0.0 <= cfg.beta < 1.0):
        raise ValueError(f"beta must be in [0, 1); received {cfg.beta}")
    if cfg.alpha < 0:
        raise ValueError(f"alpha must be >= 0; received {cfg.alpha}")
    if cfg.kappa <= 0:
        raise ValueError(f"kappa must be > 0; received {cfg.kappa}")
    if not (0.0 < cfg.mu <= 1.0):
        raise ValueError(f"mu must be in (0, 1]; received {cfg.mu}")
    if cfg.T < 0:
        raise ValueError("T must be a non-negative integer")


# =========================
# Single-run simulation
# =========================

def _simulate_core(
    cfg: SimConfig,
    *,
    final_window: Optional[int] = None,
    return_series: bool = False,
) -> Dict[str, Any]:
    """Run one simulation while preserving the original update and recording order."""
    _validate_cfg(cfg)

    edges_u0, edges_v0, deg0, strat0, neighbors0 = _load_initial_inputs_cached(cfg.adj_path, cfg.strat_path)
    n0 = int(strat0.size)
    e0 = int(edges_u0.size)

    max_nodes = n0 + int(cfg.T) + 1
    max_edges = e0 + int(cfg.m) * int(cfg.T) + 10

    # RNG
    rng = np.random.default_rng(int(cfg.seed)) if (cfg.seed is not None) else np.random.default_rng()

    strategies = np.zeros(max_nodes, dtype=np.float64)
    strategies[:n0] = strat0

    strategies_next = np.zeros_like(strategies)

    deg = np.zeros(max_nodes, dtype=np.int32)
    deg[:n0] = deg0

    reputation = np.zeros(max_nodes, dtype=np.float64)
    A = _reputation_bound(cfg.alpha, cfg.beta)
    low, high = -A, A
    rep0 = rng.normal(0.0, 1.0, size=n0)
    rep0 = np.clip(rep0, low, high)
    reputation[:n0] = rep0

    edges_u = np.empty(max_edges, dtype=np.int32)
    edges_v = np.empty(max_edges, dtype=np.int32)
    edges_u[:e0] = edges_u0
    edges_v[:e0] = edges_v0

    neighbors: List[List[int]] = [list(row) for row in neighbors0] + [[] for _ in range(max_nodes - n0)]

    n = n0
    e = e0

    if final_window is not None and final_window <= 0:
        raise ValueError("final_window must be a positive integer")

    if final_window is not None:
        coop_q: deque[float] = deque(maxlen=int(final_window))
        rep_q: deque[float] = deque(maxlen=int(final_window))
    else:
        coop_q = deque()
        rep_q = deque()

    series = {"t": [], "coop_ratio": [], "avg_reputation": []}

    t = 0
    while True:
        if t >= 1 and rng.random() < float(cfg.lam):
            rho_before_growth = float(strategies[:n].mean()) if n > 0 else 0.0

            new_node, e = add_one_node_circle_growth_fast(
                n=n,
                e=e,
                edges_u=edges_u,
                edges_v=edges_v,
                deg=deg,
                neighbors=neighbors,
                reputation=reputation,
                m=int(cfg.m),
                gamma=float(cfg.gamma),
                eta=float(cfg.eta),
                rng=rng,
            )
            strategies[new_node] = 1.0 if (rng.random() < rho_before_growth) else 0.0
            reputation[new_node] = float(np.clip(rng.normal(0.0, 1.0), low, high))

            n += 1

        coop = float(strategies[:n].mean()) if n > 0 else float("nan")
        rep = float(reputation[:n].mean()) if n > 0 else float("nan")

        if return_series:
            series["t"].append(int(t))
            series["coop_ratio"].append(coop)
            series["avg_reputation"].append(rep)
        else:
            coop_q.append(coop)
            rep_q.append(rep)

        if t >= int(cfg.T):
            break

        pay = public_goods_game_edges(n, e, edges_u, edges_v, deg, strategies, cfg.r, cfg.c)
        fermi_update_independent_fast(n, strategies, pay, neighbors, cfg.kappa, cfg.mu, rng, strategies_next)

        reputation[:n] = float(cfg.beta) * reputation[:n] + float(cfg.alpha) * (2.0 * strategies_next[:n] - 1.0)

        strategies[:n] = strategies_next[:n]
        t += 1

    if return_series:
        return {"series": series, "meta": {"T": int(cfg.T), "N_end": int(n)}}

    return {
        "coop_ratio_final_window": float(np.mean(coop_q)) if len(coop_q) else float("nan"),
        "avg_reputation_final_window": float(np.mean(rep_q)) if len(rep_q) else float("nan"),
        "steps_executed": int(cfg.T),
        "N_end": int(n),
    }


def simulate_evolution_timeseries(cfg: SimConfig) -> Dict[str, Any]:
    """Run one simulation and return cooperation and mean-reputation time series."""
    return _simulate_core(cfg, return_series=True)


def simulate_evolution_summary(cfg: SimConfig, final_window: int = 100) -> Dict[str, float]:
    """Run one simulation and summarize the final-window cooperation and reputation."""
    out = _simulate_core(cfg, final_window=final_window, return_series=False)
    return {
        "coop_ratio_final_window": float(out["coop_ratio_final_window"]),
        "avg_reputation_final_window": float(out["avg_reputation_final_window"]),
        "steps_executed": int(out["steps_executed"]),
        "N_end": int(out["N_end"]),
    }


# =========================
# Monte Carlo statistics
# =========================

def _finite_array(values: Sequence[float] | np.ndarray) -> np.ndarray:
    """Return a one-dimensional finite floating-point array."""
    arr = np.asarray(values, dtype=float).reshape(-1)
    return arr[np.isfinite(arr)]


def _t_critical(ci_level: float, df: int) -> float:
    """Return the two-sided t critical value, with a normal approximation if SciPy is unavailable."""
    if not (0.0 < ci_level < 1.0):
        raise ValueError(f"ci_level must be in (0, 1); received {ci_level}")
    if df <= 0:
        return float("nan")

    alpha = 1.0 - float(ci_level)
    q = 1.0 - alpha / 2.0
    if _scipy_stats is not None:
        return float(_scipy_stats.t.ppf(q, df=df))
    return float(NormalDist().inv_cdf(q))


def summarize_samples(
    values: Sequence[float] | np.ndarray,
    *,
    prefix: str,
    ci_level: float = 0.95,
) -> Dict[str, float]:
    """Compute mean, sample standard deviation, SEM, and confidence-interval statistics."""
    x = _finite_array(values)
    n = int(x.size)
    out: Dict[str, float] = {f"{prefix}_n_valid": float(n)}

    if n == 0:
        out.update(
            {
                f"{prefix}_mean": float("nan"),
                f"{prefix}_std": float("nan"),
                f"{prefix}_sem": float("nan"),
                f"{prefix}_ci_level": float(ci_level),
                f"{prefix}_ci95_low": float("nan"),
                f"{prefix}_ci95_high": float("nan"),
                f"{prefix}_ci95_half_width": float("nan"),
                f"{prefix}_errorbar95": float("nan"),
            }
        )
        return out

    mean = float(np.mean(x))
    if n <= 1:
        std = sem = half = low = high = float("nan")
    else:
        std = float(np.std(x, ddof=1))
        sem = float(std / math.sqrt(n))
        crit = _t_critical(ci_level, df=n - 1)
        half = float(crit * sem) if np.isfinite(crit) else float("nan")
        low = float(mean - half) if np.isfinite(half) else float("nan")
        high = float(mean + half) if np.isfinite(half) else float("nan")

    out.update(
        {
            f"{prefix}_mean": mean,
            f"{prefix}_std": std,
            f"{prefix}_sem": sem,
            f"{prefix}_ci_level": float(ci_level),
            f"{prefix}_ci95_low": low,
            f"{prefix}_ci95_high": high,
            f"{prefix}_ci95_half_width": half,
            f"{prefix}_errorbar95": half,
        }
    )
    return out


def _p_value_from_t(t_stat: float, df: float, alternative: str = "two-sided") -> float:
    """Compute a p-value from a t statistic, using a normal approximation if needed."""
    if not np.isfinite(t_stat) or not np.isfinite(df) or df <= 0:
        return float("nan")

    alternative = alternative.lower()
    if alternative not in {"two-sided", "greater", "less"}:
        raise ValueError("alternative must be 'two-sided', 'greater', or 'less'")

    if _scipy_stats is not None:
        if alternative == "two-sided":
            return float(2.0 * _scipy_stats.t.sf(abs(t_stat), df=df))
        if alternative == "greater":
            return float(_scipy_stats.t.sf(t_stat, df=df))
        return float(_scipy_stats.t.cdf(t_stat, df=df))

    nd = NormalDist()
    if alternative == "two-sided":
        return float(2.0 * (1.0 - nd.cdf(abs(t_stat))))
    if alternative == "greater":
        return float(1.0 - nd.cdf(t_stat))
    return float(nd.cdf(t_stat))


def welch_t_test(
    sample_a: Sequence[float] | np.ndarray,
    sample_b: Sequence[float] | np.ndarray,
    *,
    alpha: float = 0.05,
    alternative: str = "two-sided",
) -> Dict[str, float]:
    """Perform a Welch two-sample t test and report the mean difference and effect size."""
    x = _finite_array(sample_a)
    y = _finite_array(sample_b)
    n1, n2 = int(x.size), int(y.size)
    out: Dict[str, float] = {
        "test": "welch_t_test",
        "alpha": float(alpha),
        "n_a": float(n1),
        "n_b": float(n2),
        "mean_a": float(np.mean(x)) if n1 else float("nan"),
        "mean_b": float(np.mean(y)) if n2 else float("nan"),
        "mean_diff": float("nan"),
        "t_stat": float("nan"),
        "df": float("nan"),
        "p_value": float("nan"),
        "significant": 0.0,
        "cohen_d": float("nan"),
    }
    if n1 <= 1 or n2 <= 1:
        return out

    mean1, mean2 = float(np.mean(x)), float(np.mean(y))
    var1, var2 = float(np.var(x, ddof=1)), float(np.var(y, ddof=1))
    out["mean_diff"] = mean1 - mean2

    denom2 = var1 / n1 + var2 / n2
    if denom2 <= 0.0:
        t_stat = 0.0 if math.isclose(mean1, mean2) else math.copysign(float("inf"), mean1 - mean2)
        df = float(n1 + n2 - 2)
        p_value = 1.0 if t_stat == 0.0 else 0.0
    else:
        t_stat = float((mean1 - mean2) / math.sqrt(denom2))
        numerator = denom2 * denom2
        denominator = (var1 * var1) / (n1 * n1 * (n1 - 1)) + (var2 * var2) / (n2 * n2 * (n2 - 1))
        df = float(numerator / denominator) if denominator > 0.0 else float(n1 + n2 - 2)
        p_value = _p_value_from_t(t_stat, df, alternative=alternative)

    pooled_denom = (n1 - 1) * var1 + (n2 - 1) * var2
    pooled_df = n1 + n2 - 2
    if pooled_df > 0 and pooled_denom > 0:
        pooled_sd = math.sqrt(pooled_denom / pooled_df)
        cohen_d = float((mean1 - mean2) / pooled_sd) if pooled_sd > 0 else float("nan")
    else:
        cohen_d = float("nan")

    out.update(
        {
            "t_stat": t_stat,
            "df": df,
            "p_value": p_value,
            "significant": float(np.isfinite(p_value) and p_value < alpha),
            "cohen_d": cohen_d,
        }
    )
    return out


def paired_t_test(
    sample_a: Sequence[float] | np.ndarray,
    sample_b: Sequence[float] | np.ndarray,
    *,
    alpha: float = 0.05,
    alternative: str = "two-sided",
) -> Dict[str, float]:
    """Perform a paired t test for Monte Carlo results matched by run index and seed."""
    x0 = np.asarray(sample_a, dtype=float).reshape(-1)
    y0 = np.asarray(sample_b, dtype=float).reshape(-1)
    n_common = int(min(x0.size, y0.size))
    if n_common > 0:
        x0 = x0[:n_common]
        y0 = y0[:n_common]
        mask = np.isfinite(x0) & np.isfinite(y0)
        x = x0[mask]
        y = y0[mask]
    else:
        x = np.asarray([], dtype=float)
        y = np.asarray([], dtype=float)

    n = int(x.size)
    mean_a = float(np.mean(x)) if n else float("nan")
    mean_b = float(np.mean(y)) if n else float("nan")
    out: Dict[str, float] = {
        "test": "paired_t_test",
        "alpha": float(alpha),
        "n_a": float(n),
        "n_b": float(n),
        "n_common": float(n),
        "mean_a": mean_a,
        "mean_b": mean_b,
        "mean_diff": float("nan"),
        "t_stat": float("nan"),
        "df": float("nan"),
        "p_value": float("nan"),
        "significant": 0.0,
        "cohen_d": float("nan"),
    }
    if n <= 1:
        return out

    diff = x - y
    mean_diff = float(np.mean(diff))
    sd_diff = float(np.std(diff, ddof=1))
    df = float(n - 1)

    if sd_diff <= 0.0:
        t_stat = 0.0 if math.isclose(mean_diff, 0.0) else math.copysign(float("inf"), mean_diff)
        p_value = 1.0 if t_stat == 0.0 else 0.0
        cohen_d = float("nan")
    else:
        sem_diff = sd_diff / math.sqrt(n)
        t_stat = float(mean_diff / sem_diff)
        p_value = _p_value_from_t(t_stat, df, alternative=alternative)
        cohen_d = float(mean_diff / sd_diff)

    out.update(
        {
            "mean_diff": mean_diff,
            "t_stat": t_stat,
            "df": df,
            "p_value": p_value,
            "significant": float(np.isfinite(p_value) and p_value < alpha),
            "cohen_d": cohen_d,
        }
    )
    return out


# =========================
# Monte Carlo execution
# =========================

def monte_carlo_summary(
    *,
    num_runs: int,
    cfg: SimConfig,
    final_window: int = 100,
    seed: Optional[int] = None,
    n_jobs: int = 1,
    executor: Optional[ProcessPoolExecutor] = None,
    ci_level: float = 0.95,
    return_run_results: bool = False,
) -> Dict[str, Any]:
    """Run independent Monte Carlo replicates and return summary and optional run-level results."""
    if num_runs <= 0:
        raise ValueError("num_runs must be a positive integer")

    task_cfgs: List[SimConfig] = []
    run_seeds: List[Optional[int]] = []
    for run in range(num_runs):
        run_seed = None
        if seed is not None:
            run_seed = int(seed) + 7919 * run
        elif cfg.seed is not None:
            run_seed = int(cfg.seed) + 7919 * run
        run_seeds.append(run_seed)
        task_cfgs.append(SimConfig(**{**cfg.__dict__, "seed": run_seed}))

    if executor is not None:
        results: List[Optional[Dict[str, float]]] = [None] * num_runs
        futures = {executor.submit(simulate_evolution_summary, c, final_window): i for i, c in enumerate(task_cfgs)}
        for fut in as_completed(futures):
            idx = futures[fut]
            results[idx] = fut.result()
    elif n_jobs and n_jobs > 1:
        results = [None] * num_runs
        with ProcessPoolExecutor(max_workers=int(n_jobs)) as ex:
            futures = {ex.submit(simulate_evolution_summary, c, final_window): i for i, c in enumerate(task_cfgs)}
            for fut in as_completed(futures):
                idx = futures[fut]
                results[idx] = fut.result()
    else:
        results = [simulate_evolution_summary(c, final_window) for c in task_cfgs]

    filled_results: List[Dict[str, float]] = [r for r in results if r is not None]
    if len(filled_results) != num_runs:
        raise RuntimeError(f"Unexpected Monte Carlo result count: expected {num_runs}, got {len(filled_results)}")

    coop_vals = np.array([r["coop_ratio_final_window"] for r in filled_results], dtype=float)
    rep_vals = np.array([r["avg_reputation_final_window"] for r in filled_results], dtype=float)
    steps_vals = np.array([r["steps_executed"] for r in filled_results], dtype=float)
    nend_vals = np.array([r["N_end"] for r in filled_results], dtype=float)

    out: Dict[str, Any] = {}
    out.update(summarize_samples(coop_vals, prefix="coop_ratio_final_window", ci_level=ci_level))
    out.update(summarize_samples(rep_vals, prefix="avg_reputation_final_window", ci_level=ci_level))
    out.update(
        {
            "avg_steps_executed": float(np.nanmean(steps_vals)),
            "avg_N_end": float(np.nanmean(nend_vals)),
            "num_runs": float(num_runs),
            "final_window": float(final_window),
            "ci_level": float(ci_level),
        }
    )

    if return_run_results:
        run_rows: List[Dict[str, float]] = []
        for run, (run_seed, r) in enumerate(zip(run_seeds, filled_results)):
            run_rows.append(
                {
                    "run_index": int(run),
                    "run_seed": int(run_seed) if run_seed is not None else float("nan"),
                    "coop_ratio_final_window": float(r["coop_ratio_final_window"]),
                    "avg_reputation_final_window": float(r["avg_reputation_final_window"]),
                    "steps_executed": int(r["steps_executed"]),
                    "N_end": int(r["N_end"]),
                }
            )
        out["run_results"] = run_rows

    return out


# =========================
# Grid-scan output helpers
# =========================

STAT_SUFFIXES = [
    "mean",
    "std",
    "sem",
    "ci95_low",
    "ci95_high",
    "ci95_half_width",
    "errorbar95",
    "n_valid",
]


def _fmt_grid_value(v: Any) -> str:
    """Format a parameter value for table labels and file names."""
    if isinstance(v, (int, np.integer)):
        return f"{int(v):d}"
    if isinstance(v, (float, np.floating)):
        s = f"{float(v):.4f}".rstrip("0").rstrip(".")
        return s if s else "0"
    return str(v)


def _empty_heatmap(index_values: Sequence[Any], column_values: Sequence[Any]) -> pd.DataFrame:
    return pd.DataFrame(
        index=[_fmt_grid_value(v) for v in index_values],
        columns=[_fmt_grid_value(v) for v in column_values],
        dtype=float,
    )


def _value_equal(a: Any, b: Any, *, atol: float = 1e-12) -> bool:
    try:
        return bool(np.isclose(float(a), float(b), rtol=0.0, atol=atol))
    except Exception:
        return a == b


def _find_matching_value(values: Sequence[Any], target: Any) -> Optional[Any]:
    for v in values:
        if _value_equal(v, target):
            return v
    return None


def _resolve_reference_pair(
    *,
    px: str,
    py: str,
    X: Sequence[Any],
    Y: Sequence[Any],
    base_cfg: Dict[str, Any],
    reference_param_pair: Optional[Any],
) -> Tuple[Any, Any]:
    """Resolve the reference parameter pair used for significance comparisons."""
    if reference_param_pair is None:
        rx0 = base_cfg.get(px, X[0])
        ry0 = base_cfg.get(py, Y[0])
    elif isinstance(reference_param_pair, dict):
        rx0 = reference_param_pair[px]
        ry0 = reference_param_pair[py]
    else:
        rx0, ry0 = reference_param_pair

    rx = _find_matching_value(X, rx0)
    ry = _find_matching_value(Y, ry0)
    if rx is None or ry is None:
        if reference_param_pair is None:
            return X[0], Y[0]
        raise ValueError(
            f"reference_param_pair={reference_param_pair} is not in the scan grid; "
            f"current {px} values={X}, {py} values={Y}"
        )
    return rx, ry


def _p_stars(p: float) -> str:
    if not np.isfinite(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def _bh_q_values(p_values: Sequence[float]) -> np.ndarray:
    """Apply the Benjamini-Hochberg false-discovery-rate correction."""
    p = np.asarray(p_values, dtype=float)
    q = np.full_like(p, np.nan, dtype=float)
    valid = np.isfinite(p)
    if not np.any(valid):
        return q

    pv = p[valid]
    order = np.argsort(pv)
    ranked = pv[order]
    m = ranked.size
    raw_q = ranked * m / np.arange(1, m + 1)
    adj_q = np.minimum.accumulate(raw_q[::-1])[::-1]
    adj_q = np.clip(adj_q, 0.0, 1.0)
    q_valid = np.empty_like(adj_q)
    q_valid[order] = adj_q
    q[valid] = q_valid
    return q


def _run_significance_test(
    sample_a: Sequence[float],
    sample_b: Sequence[float],
    *,
    significance_test: str,
    significance_alpha: float,
) -> Dict[str, float]:
    test_name = significance_test.lower().strip()
    if test_name == "paired":
        return paired_t_test(sample_a, sample_b, alpha=significance_alpha)
    if test_name == "welch":
        return welch_t_test(sample_a, sample_b, alpha=significance_alpha)
    raise ValueError("significance_test must be 'paired' or 'welch'")


def _build_metric_significance_vs_reference(
    *,
    samples_by_key: Dict[Tuple[str, str, str], Dict[str, Any]],
    net: str,
    px: str,
    py: str,
    ref_x: Any,
    ref_y: Any,
    metric_key: str,
    metric_col: str,
    significance_test: str,
    significance_alpha: float,
) -> pd.DataFrame:
    """Build significance-test results for one metric relative to a reference parameter pair."""
    ref_key = (net, _fmt_grid_value(ref_x), _fmt_grid_value(ref_y))
    if ref_key not in samples_by_key:
        raise KeyError(f"Reference parameter combination {ref_key} is unavailable for significance testing")

    ref = samples_by_key[ref_key]
    rows: List[Dict[str, Any]] = []
    for key, cur in samples_by_key.items():
        cur_net, _, _ = key
        if cur_net != net:
            continue

        test = _run_significance_test(
            cur[metric_col],
            ref[metric_col],
            significance_test=significance_test,
            significance_alpha=significance_alpha,
        )
        rows.append(
            {
                "net": net,
                px: cur["vx"],
                py: cur["vy"],
                "reference_" + px: ref_x,
                "reference_" + py: ref_y,
                "metric": metric_key,
                "test": test.get("test"),
                "alpha": float(significance_alpha),
                "mean_current": float(np.nanmean(cur[metric_col])),
                "mean_reference": float(np.nanmean(ref[metric_col])),
                "mean_diff_current_minus_reference": float(test.get("mean_diff", float("nan"))),
                "t_stat": float(test.get("t_stat", float("nan"))),
                "df": float(test.get("df", float("nan"))),
                "p_value": float(test.get("p_value", float("nan"))),
                "significant_uncorrected": int(bool(test.get("significant", 0.0))),
                "cohen_d": float(test.get("cohen_d", float("nan"))),
                "n_current": int(test.get("n_a", len(cur[metric_col]))),
                "n_reference": int(test.get("n_b", len(ref[metric_col]))),
            }
        )

    sig_df = pd.DataFrame(rows)
    if sig_df.empty:
        return sig_df

    sig_df["q_value_bh"] = _bh_q_values(sig_df["p_value"].to_numpy(dtype=float))
    sig_df["significant_bh_fdr"] = (
        sig_df["q_value_bh"].notna() & (sig_df["q_value_bh"] < float(significance_alpha))
    ).astype(int)
    sig_df["p_stars"] = sig_df["p_value"].map(_p_stars)
    return sig_df.sort_values([px, py]).reset_index(drop=True)


def _build_metric_all_pairwise_tests(
    *,
    samples_by_key: Dict[Tuple[str, str, str], Dict[str, Any]],
    net: str,
    px: str,
    py: str,
    metric_key: str,
    metric_col: str,
    significance_test: str,
    significance_alpha: float,
) -> pd.DataFrame:
    """Build optional all-pairwise significance-test results for one metric."""
    import itertools

    keys = [k for k in samples_by_key if k[0] == net]
    rows: List[Dict[str, Any]] = []
    for key_a, key_b in itertools.combinations(keys, 2):
        a = samples_by_key[key_a]
        b = samples_by_key[key_b]
        test = _run_significance_test(
            a[metric_col],
            b[metric_col],
            significance_test=significance_test,
            significance_alpha=significance_alpha,
        )
        rows.append(
            {
                "net": net,
                "metric": metric_key,
                f"a_{px}": a["vx"],
                f"a_{py}": a["vy"],
                f"b_{px}": b["vx"],
                f"b_{py}": b["vy"],
                "test": test.get("test"),
                "alpha": float(significance_alpha),
                "mean_a": float(np.nanmean(a[metric_col])),
                "mean_b": float(np.nanmean(b[metric_col])),
                "mean_diff_a_minus_b": float(test.get("mean_diff", float("nan"))),
                "t_stat": float(test.get("t_stat", float("nan"))),
                "df": float(test.get("df", float("nan"))),
                "p_value": float(test.get("p_value", float("nan"))),
                "significant_uncorrected": int(bool(test.get("significant", 0.0))),
                "cohen_d": float(test.get("cohen_d", float("nan"))),
                "n_a": int(test.get("n_a", len(a[metric_col]))),
                "n_b": int(test.get("n_b", len(b[metric_col]))),
            }
        )

    pair_df = pd.DataFrame(rows)
    if pair_df.empty:
        return pair_df

    pair_df["q_value_bh"] = _bh_q_values(pair_df["p_value"].to_numpy(dtype=float))
    pair_df["significant_bh_fdr"] = (
        pair_df["q_value_bh"].notna() & (pair_df["q_value_bh"] < float(significance_alpha))
    ).astype(int)
    pair_df["p_stars"] = pair_df["p_value"].map(_p_stars)
    return pair_df.reset_index(drop=True)


def _write_significance_heatmaps_for_metric(
    *,
    sig_df: pd.DataFrame,
    statistic_dir: str,
    px: str,
    py: str,
    X: Sequence[Any],
    Y: Sequence[Any],
    metric_key: str,
    final_window: int,
    significance_alpha: float,
) -> None:
    """Write p-value, q-value, significance, and mean-difference heatmaps."""
    if sig_df.empty:
        return

    p_map = _empty_heatmap(X, Y)
    q_map = _empty_heatmap(X, Y)
    sig_map = _empty_heatmap(X, Y)
    diff_map = _empty_heatmap(X, Y)
    for _, row in sig_df.iterrows():
        ix = _fmt_grid_value(row[px])
        iy = _fmt_grid_value(row[py])
        p_map.loc[ix, iy] = row["p_value"]
        q_map.loc[ix, iy] = row["q_value_bh"]
        sig_map.loc[ix, iy] = row["significant_bh_fdr"]
        diff_map.loc[ix, iy] = row["mean_diff_current_minus_reference"]

    p_map.to_csv(
        os.path.join(statistic_dir, f"heatmap_{metric_key}_final{final_window}_p_vs_reference.csv"),
        index=True,
        index_label=px,
    )
    q_map.to_csv(
        os.path.join(statistic_dir, f"heatmap_{metric_key}_final{final_window}_q_bh_vs_reference.csv"),
        index=True,
        index_label=px,
    )
    sig_map.to_csv(
        os.path.join(statistic_dir, f"heatmap_{metric_key}_final{final_window}_sig_bh_alpha{significance_alpha:g}.csv"),
        index=True,
        index_label=px,
    )
    diff_map.to_csv(
        os.path.join(statistic_dir, f"heatmap_{metric_key}_final{final_window}_mean_diff_vs_reference.csv"),
        index=True,
        index_label=px,
    )


def _metric_output_dirs(base_dir: str, metric_key: str) -> Dict[str, str]:
    """Create and return the details and statistic directories for one metric."""
    metric_root = os.path.join(base_dir, metric_key)
    details_dir = os.path.join(metric_root, "details")
    statistic_dir = os.path.join(metric_root, "statistic")
    os.makedirs(details_dir, exist_ok=True)
    os.makedirs(statistic_dir, exist_ok=True)
    return {"root": metric_root, "details": details_dir, "statistic": statistic_dir}


def _write_output_readme(
    *,
    output_dir: str,
    final_window: int,
    px: str,
    py: str,
    num_runs: int,
) -> None:
    text = f"""Output directory structure

This directory stores results for two metrics.

1. avg_reputation/details
   - run0_avg_reputation_final{final_window}.csv ... run{num_runs - 1}_avg_reputation_final{final_window}.csv
   - One heatmap per independent run; rows correspond to {px} and columns to {py}.
   - all_runs_avg_reputation_details_final{final_window}.csv contains run-level results in long format.

2. avg_reputation/statistic
   - Heatmaps for mean, standard deviation, SEM, confidence intervals, and valid sample counts.
   - grid_values_avg_reputation_statistic_final{final_window}.csv contains summary statistics in long format.
   - significance_avg_reputation_vs_reference_final{final_window}.csv contains tests against the reference parameter pair.

3. coop_ratio/details
   - run0_coop_ratio_final{final_window}.csv ... run{num_runs - 1}_coop_ratio_final{final_window}.csv
   - One heatmap per independent run; rows correspond to {px} and columns to {py}.
   - all_runs_coop_ratio_details_final{final_window}.csv contains run-level results in long format.

4. coop_ratio/statistic
   - Heatmaps for mean, standard deviation, SEM, confidence intervals, and valid sample counts.
   - grid_values_coop_ratio_statistic_final{final_window}.csv contains summary statistics in long format.
   - significance_coop_ratio_vs_reference_final{final_window}.csv contains tests against the reference parameter pair.

errorbar95 is identical to ci95_half_width and can be used directly as a 95% CI error-bar half-width.
"""
    with open(os.path.join(output_dir, "README_output_structure.txt"), "w", encoding="utf-8") as f:
        f.write(text)


def run_grid_scan_with_structured_outputs(
    *,
    param_x: Dict[str, Sequence[Any]],
    param_y: Dict[str, Sequence[Any]],
    base_cfg: Dict[str, Any],
    data_root_adj: str = "data/initial",
    data_root_strat: str = "data/initial",
    adj_file_tmpl: str = "{net}_adjacency_matrix_n0_100.csv",
    strat_file_tmpl: str = "{net}_node_strategies_rho0_0.5.csv",
    nets: Sequence[str] = ("BA",),
    out_root_tmpl: str = "{px}_{py}",
    project_name_tmpl: str = "{net}_{px}_{py}",
    num_runs: int = 50,
    n_jobs: int = 1,
    seed: Optional[int] = 42,
    final_window: int = 100,
    ci_level: float = 0.95,
    significance_alpha: float = 0.05,
    significance_test: str = "paired",
    reference_param_pair: Optional[Any] = None,
    write_all_pairwise_tests: bool = False,
) -> List[str]:
    """Run a two-parameter scan and save run-level and summary CSV outputs.

    Results are organized by metric under ``details`` and ``statistic``
    subdirectories for each network and parameter scan.
    """
    px, py = str(param_x["name"]), str(param_y["name"])
    X, Y = list(param_x["values"]), list(param_y["values"])
    if not X or not Y:
        raise ValueError("param_x and param_y must contain non-empty value lists")
    if num_runs <= 0:
        raise ValueError("num_runs must be a positive integer")

    ref_x, ref_y = _resolve_reference_pair(
        px=px,
        py=py,
        X=X,
        Y=Y,
        base_cfg=base_cfg,
        reference_param_pair=reference_param_pair,
    )

    metric_specs = {
        "avg_reputation": {
            "run_col": "avg_reputation_final_window",
            "summary_prefix": "avg_reputation_final_window",
        },
        "coop_ratio": {
            "run_col": "coop_ratio_final_window",
            "summary_prefix": "coop_ratio_final_window",
        },
    }

    total_pairs = int(len(X) * len(Y))
    t_all0 = time.time()
    print(
        f"[START] nets={list(nets)}  scan=({px}×{py})  |X|={len(X)} |Y|={len(Y)}  "
        f"pairs_per_net={total_pairs}  NUM_RUNS={num_runs} N_JOBS={n_jobs} "
        f"FINAL_WINDOW={final_window} CI_LEVEL={ci_level}  SIG_TEST={significance_test} "
        f"REF=({px}={_fmt_grid_value(ref_x)}, {py}={_fmt_grid_value(ref_y)})",
        flush=True,
    )

    output_dirs: List[str] = []

    # Reuse one process pool across the full grid scan when parallel execution is enabled.
    executor = None
    if n_jobs and n_jobs > 1:
        executor = ProcessPoolExecutor(max_workers=int(n_jobs))

    try:
        for net in nets:
            t_net0 = time.time()
            done = 0
            print(f"[NET-START] net={net}  pairs={total_pairs}", flush=True)

            out_root = out_root_tmpl.format(px=px, py=py)
            project = project_name_tmpl.format(net=net, px=px, py=py)
            base_out = os.path.join(out_root, project)
            scan_out = os.path.join(base_out, f"T_{base_cfg['T']}_last_{final_window}_avg")
            os.makedirs(scan_out, exist_ok=True)
            output_dirs.append(scan_out)

            metric_dirs = {metric_key: _metric_output_dirs(scan_out, metric_key) for metric_key in metric_specs}
            _write_output_readme(output_dir=scan_out, final_window=final_window, px=px, py=py, num_runs=num_runs)

            adj_path = os.path.join(data_root_adj, adj_file_tmpl.format(net=net))
            strat_path = os.path.join(data_root_strat, strat_file_tmpl.format(net=net))

            stat_heatmaps: Dict[str, Dict[str, pd.DataFrame]] = {
                metric_key: {suffix: _empty_heatmap(X, Y) for suffix in STAT_SUFFIXES}
                for metric_key in metric_specs
            }
            run_heatmaps: Dict[str, List[pd.DataFrame]] = {
                metric_key: [_empty_heatmap(X, Y) for _ in range(num_runs)]
                for metric_key in metric_specs
            }
            detail_rows: Dict[str, List[Dict[str, Any]]] = {metric_key: [] for metric_key in metric_specs}
            statistic_rows: Dict[str, List[Dict[str, Any]]] = {metric_key: [] for metric_key in metric_specs}
            samples_by_key: Dict[Tuple[str, str, str], Dict[str, Any]] = {}

            for vx in X:
                for vy in Y:
                    t_pair0 = time.time()

                    cfg_dict = dict(base_cfg)
                    cfg_dict[px] = vx
                    cfg_dict[py] = vy

                    cfg = SimConfig(
                        **cfg_dict,
                        adj_path=adj_path,
                        strat_path=strat_path,
                        seed=None,
                    )

                    summary = monte_carlo_summary(
                        num_runs=int(num_runs),
                        cfg=cfg,
                        final_window=int(final_window),
                        seed=seed,
                        n_jobs=int(n_jobs) if executor is None else 1,
                        executor=executor,
                        ci_level=float(ci_level),
                        return_run_results=True,
                    )

                    ix, iy = _fmt_grid_value(vx), _fmt_grid_value(vy)
                    run_results = list(summary.get("run_results", []))
                    if len(run_results) != int(num_runs):
                        raise RuntimeError(
                            f"Unexpected run_results count: expected {num_runs}, got {len(run_results)}; "
                            f"parameter pair {px}={vx}, {py}={vy}"
                        )

                    samples_by_key[(net, ix, iy)] = {"vx": vx, "vy": vy}
                    for metric_key, spec in metric_specs.items():
                        run_col = spec["run_col"]
                        summary_prefix = spec["summary_prefix"]

                        samples = np.asarray([rr[run_col] for rr in run_results], dtype=float)
                        samples_by_key[(net, ix, iy)][run_col] = samples

                        for rr in run_results:
                            run_idx = int(rr["run_index"])
                            run_heatmaps[metric_key][run_idx].loc[ix, iy] = float(rr[run_col])
                            detail_rows[metric_key].append(
                                {
                                    "net": net,
                                    px: vx,
                                    py: vy,
                                    "run_index": run_idx,
                                    "run_seed": rr["run_seed"],
                                    run_col: float(rr[run_col]),
                                    "steps_executed": int(rr["steps_executed"]),
                                    "N_end": int(rr["N_end"]),
                                    "T": cfg.T,
                                    "lam": cfg.lam,
                                    "m": cfg.m,
                                    "r": cfg.r,
                                    "c": cfg.c,
                                    "kappa": cfg.kappa,
                                    "beta": cfg.beta,
                                    "mu": cfg.mu,
                                    "alpha": cfg.alpha,
                                    "gamma": cfg.gamma,
                                    "eta": cfg.eta,
                                    "final_window": final_window,
                                    "num_runs": num_runs,
                                    "seed_base": seed,
                                    "n_jobs": n_jobs,
                                }
                            )

                        stats_for_metric: Dict[str, float] = {}
                        for suffix in STAT_SUFFIXES:
                            val = float(summary[f"{summary_prefix}_{suffix}"])
                            stats_for_metric[suffix] = val
                            stat_heatmaps[metric_key][suffix].loc[ix, iy] = val

                        statistic_rows[metric_key].append(
                            {
                                "net": net,
                                px: vx,
                                py: vy,
                                "mean": stats_for_metric["mean"],
                                "std": stats_for_metric["std"],
                                "sem": stats_for_metric["sem"],
                                "ci95_low": stats_for_metric["ci95_low"],
                                "ci95_high": stats_for_metric["ci95_high"],
                                "ci95_half_width": stats_for_metric["ci95_half_width"],
                                "errorbar95": stats_for_metric["errorbar95"],
                                "n_valid": stats_for_metric["n_valid"],
                                "avg_steps_executed": float(summary.get("avg_steps_executed", float("nan"))),
                                "avg_N_end": float(summary.get("avg_N_end", float("nan"))),
                                "T": cfg.T,
                                "lam": cfg.lam,
                                "m": cfg.m,
                                "r": cfg.r,
                                "c": cfg.c,
                                "kappa": cfg.kappa,
                                "beta": cfg.beta,
                                "mu": cfg.mu,
                                "alpha": cfg.alpha,
                                "gamma": cfg.gamma,
                                "eta": cfg.eta,
                                "final_window": final_window,
                                "num_runs": num_runs,
                                "seed_base": seed,
                                "n_jobs": n_jobs,
                                "ci_level": ci_level,
                            }
                        )

                    done += 1
                    dt_pair = time.time() - t_pair0
                    pct = 100.0 * done / float(total_pairs) if total_pairs else 100.0
                    coop_mean = float(summary["coop_ratio_final_window_mean"])
                    coop_std = float(summary["coop_ratio_final_window_std"])
                    coop_ci = float(summary["coop_ratio_final_window_ci95_half_width"])
                    rep_mean = float(summary["avg_reputation_final_window_mean"])
                    rep_std = float(summary["avg_reputation_final_window_std"])
                    rep_ci = float(summary["avg_reputation_final_window_ci95_half_width"])
                    print(
                        f"[DONE] net={net}  {done}/{total_pairs} ({pct:6.2f}%)  "
                        f"{px}={ix}  {py}={iy}  "
                        f"coop={coop_mean:.6g}±{coop_ci:.3g}(95%CI), std={coop_std:.3g}; "
                        f"rep={rep_mean:.6g}±{rep_ci:.3g}(95%CI), std={rep_std:.3g}; "
                        f"elapsed={dt_pair:.2f}s",
                        flush=True,
                    )

            for metric_key in metric_specs:
                details_dir = metric_dirs[metric_key]["details"]
                for run_idx, hm in enumerate(run_heatmaps[metric_key]):
                    hm.to_csv(
                        os.path.join(details_dir, f"run{run_idx}_{metric_key}_final{final_window}.csv"),
                        index=True,
                        index_label=px,
                    )
                pd.DataFrame(detail_rows[metric_key]).to_csv(
                    os.path.join(details_dir, f"all_runs_{metric_key}_details_final{final_window}.csv"),
                    index=False,
                )

            for metric_key, spec in metric_specs.items():
                statistic_dir = metric_dirs[metric_key]["statistic"]
                for suffix, hm in stat_heatmaps[metric_key].items():
                    hm.to_csv(
                        os.path.join(statistic_dir, f"heatmap_{metric_key}_final{final_window}_{suffix}.csv"),
                        index=True,
                        index_label=px,
                    )

                stat_heatmaps[metric_key]["mean"].to_csv(
                    os.path.join(statistic_dir, f"heatmap_{metric_key}_final{final_window}.csv"),
                    index=True,
                    index_label=px,
                )

                pd.DataFrame(statistic_rows[metric_key]).to_csv(
                    os.path.join(statistic_dir, f"grid_values_{metric_key}_statistic_final{final_window}.csv"),
                    index=False,
                )

                sig_df = _build_metric_significance_vs_reference(
                    samples_by_key=samples_by_key,
                    net=net,
                    px=px,
                    py=py,
                    ref_x=ref_x,
                    ref_y=ref_y,
                    metric_key=metric_key,
                    metric_col=spec["run_col"],
                    significance_test=significance_test,
                    significance_alpha=float(significance_alpha),
                )
                sig_df.to_csv(
                    os.path.join(statistic_dir, f"significance_{metric_key}_vs_reference_final{final_window}.csv"),
                    index=False,
                )
                _write_significance_heatmaps_for_metric(
                    sig_df=sig_df,
                    statistic_dir=statistic_dir,
                    px=px,
                    py=py,
                    X=X,
                    Y=Y,
                    metric_key=metric_key,
                    final_window=int(final_window),
                    significance_alpha=float(significance_alpha),
                )

                if write_all_pairwise_tests:
                    pairwise_df = _build_metric_all_pairwise_tests(
                        samples_by_key=samples_by_key,
                        net=net,
                        px=px,
                        py=py,
                        metric_key=metric_key,
                        metric_col=spec["run_col"],
                        significance_test=significance_test,
                        significance_alpha=float(significance_alpha),
                    )
                    pairwise_df.to_csv(
                        os.path.join(statistic_dir, f"significance_{metric_key}_all_pairwise_final{final_window}.csv"),
                        index=False,
                    )

            dt_net = time.time() - t_net0
            print(
                f"[NET-END] net={net}  elapsed={dt_net:.2f}s  output_dir={scan_out}  "
                f"saved: avg_reputation/details, avg_reputation/statistic, "
                f"coop_ratio/details, coop_ratio/statistic",
                flush=True,
            )

    finally:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=False)

    dt_all = time.time() - t_all0
    print(f"[ALL-DONE] elapsed={dt_all:.2f}s", flush=True)
    return output_dirs
