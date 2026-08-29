# -*- coding: utf-8 -*-
"""Core simulation functions for the Bitcoin-Alpha experiments.

Two network scenarios are evaluated from the same empirical seed network:

1. B_A_R_TCN_PGG: node-entry batches and each entrant's number of new-to-old
   links are taken from Bitcoin-Alpha, while new-to-old targets are generated
   by the fitted reputation-weighted triadic-closure model. Observed same-batch
   new-to-new edges are retained as exogenous batch relations.
2. B_A_based_PGG: the empirical undirected network is replayed according to the
   first-observation time of each edge.

Nodes with the same entry timestamp are treated as one simultaneous batch. In
B_A_R_TCN_PGG, all entrants receive strategies and entry reputations first, all
new-to-old target choices are then made from the pre-batch old-node network,
and only after every entrant has completed its choices are the generated edges
added. This prevents an arbitrary within-batch node ordering from affecting the
model.
"""
from __future__ import annotations

import gzip
from bisect import bisect_left
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

def resolve_data_path(path: Optional[str | Path] = None) -> Path:
    """Resolve the Bitcoin-Alpha data file from an explicit or repository-relative path."""
    project_root = Path(__file__).resolve().parent
    if path is not None:
        candidate = Path(path).expanduser()
        if not candidate.is_absolute():
            candidate = (project_root / candidate).resolve()
        if candidate.exists():
            return candidate
        raise FileNotFoundError(f"The specified data file does not exist: {candidate}")

    candidates = [
        project_root / "data" / "soc-sign-bitcoinalpha.csv.gz",
        project_root / "data" / "soc-sign-bitcoinalpha.csv",
        project_root / "data" / "soc-sign-bitcoinalpha.txt.gz",
        project_root / "data" / "soc-sign-bitcoinalpha.txt",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "Bitcoin-Alpha data were not found. Place the dataset in the repository's data/ directory."
    )

@dataclass(frozen=True)
class EmpiricalBatch:
    t: int
    timestamp: int
    old_n: int
    new_nodes: np.ndarray
    m_old: np.ndarray
    same_batch_edges: np.ndarray
    empirical_full_edges: np.ndarray

@dataclass(frozen=True)
class PreparedRealData:
    raw_rows: int
    n_nodes: int
    original_ids: np.ndarray
    entry_times: np.ndarray
    seed_n: int
    seed_cut_timestamp: int
    seed_edges: np.ndarray
    seed_reputation: np.ndarray
    entry_reputation: np.ndarray
    batches: Tuple[EmpiricalBatch, ...]
    max_edges_capacity: int
    total_unique_undirected_edges: int
    total_scheme_a_new_old_edges: int
    total_scheme_a_new_new_edges: int
    total_full_post_seed_edges: int

@dataclass(frozen=True)
class CoevolutionConfig:
    num_runs: int = 50
    n_jobs: int = 1
    seed: int = 42
    initial_strategy_seed: int = 42
    initial_coop_ratio: float = 0.5
    r: float = 3.5
    c: float = 1.0
    kappa: float = 0.5
    mu: float = 0.1
    beta: float = 0.8
    alpha: float = 0.2
    gamma: float = 0.7262
    theta: float = 0.07046

def _open_maybe_gzip(path: Path):
    if path.suffix.lower() == '.gz':
        return gzip.open(path, 'rt', encoding='utf-8-sig')
    return open(path, 'rt', encoding='utf-8-sig')

def load_bitcoinalpha(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    with _open_maybe_gzip(path) as fh:
        df = pd.read_csv(fh, header=None, names=['source', 'target', 'rating', 'time'], usecols=[0, 1, 2, 3])
    if df.empty:
        raise ValueError('Bitcoin-Alpha dataset is empty.')
    for col in ['source', 'target', 'rating', 'time']:
        df[col] = pd.to_numeric(df[col], errors='raise')
    df = df.astype({'source': np.int64, 'target': np.int64, 'rating': np.float64, 'time': np.int64})
    if (df['rating'] < -10).any() or (df['rating'] > 10).any():
        raise ValueError('Ratings outside the expected [-10, 10] range were found.')
    return df.sort_values('time', kind='mergesort').reset_index(drop=True)

def _as_edge_array(edges: Sequence[Tuple[int, int]]) -> np.ndarray:
    if not edges:
        return np.empty((0, 2), dtype=np.int32)
    return np.asarray(edges, dtype=np.int32).reshape(-1, 2)

def prepare_real_data(df: pd.DataFrame, n0: int=100) -> PreparedRealData:
    """Prepare the seed network, simultaneous entry batches, and empirical entry reputations."""
    if n0 <= 1:
        raise ValueError('n0 must be greater than 1.')
    src_orig = df['source'].to_numpy(np.int64)
    tgt_orig = df['target'].to_numpy(np.int64)
    ratings = df['rating'].to_numpy(np.float64)
    times = df['time'].to_numpy(np.int64)
    entry_time_by_orig: Dict[int, int] = {}
    for s, v, tm in zip(src_orig.tolist(), tgt_orig.tolist(), times.tolist()):
        if s not in entry_time_by_orig or tm < entry_time_by_orig[s]:
            entry_time_by_orig[s] = int(tm)
        if v not in entry_time_by_orig or tm < entry_time_by_orig[v]:
            entry_time_by_orig[v] = int(tm)
    ordered_nodes = sorted(entry_time_by_orig, key=lambda x: (entry_time_by_orig[x], int(x)))
    n_nodes = len(ordered_nodes)
    if n0 >= n_nodes:
        raise ValueError(f'n0={n0} must be smaller than the total number of nodes {n_nodes}.')
    original_ids = np.asarray(ordered_nodes, dtype=np.int64)
    orig_to_int = {int(x): i for i, x in enumerate(ordered_nodes)}
    entry_times = np.asarray([entry_time_by_orig[int(x)] for x in ordered_nodes], dtype=np.int64)
    unique_entry_times, batch_starts, batch_counts = np.unique(entry_times, return_index=True, return_counts=True)
    cumulative = np.cumsum(batch_counts)
    seed_batch_pos = int(np.searchsorted(cumulative, n0, side='left'))
    seed_n_actual = int(cumulative[seed_batch_pos])
    seed_cut_timestamp = int(unique_entry_times[seed_batch_pos])
    if seed_n_actual != n0:
        raise ValueError(f'N0={n0} falls inside a simultaneous-entry batch; retaining the full batch gives seed size {seed_n_actual}. Check the dataset version to preserve the N0=100 setting.')
    src = np.fromiter((orig_to_int[int(x)] for x in src_orig.tolist()), dtype=np.int32, count=len(src_orig))
    tgt = np.fromiter((orig_to_int[int(x)] for x in tgt_orig.tolist()), dtype=np.int32, count=len(tgt_orig))
    edge_first: Dict[Tuple[int, int], int] = {}
    for u, v, tm in zip(src.tolist(), tgt.tolist(), times.tolist()):
        if u == v:
            continue
        a, b = (u, v) if u < v else (v, u)
        old = edge_first.get((a, b))
        if old is None or tm < old:
            edge_first[a, b] = int(tm)
    incoming_sum = np.zeros(n_nodes, dtype=np.float64)
    incoming_count = np.zeros(n_nodes, dtype=np.int32)
    seed_sum = np.zeros(n_nodes, dtype=np.float64)
    seed_count = np.zeros(n_nodes, dtype=np.int32)
    for v, w, tm in zip(tgt.tolist(), ratings.tolist(), times.tolist()):
        if tm <= int(entry_times[v]):
            incoming_sum[v] += float(w)
            incoming_count[v] += 1
        if tm <= seed_cut_timestamp and v < n0:
            seed_sum[v] += float(w)
            seed_count[v] += 1
    entry_reputation = np.zeros(n_nodes, dtype=np.float64)
    mask = incoming_count > 0
    entry_reputation[mask] = incoming_sum[mask] / incoming_count[mask] / 10.0
    np.clip(entry_reputation, -1.0, 1.0, out=entry_reputation)
    seed_reputation = np.zeros(n0, dtype=np.float64)
    seed_mask = seed_count[:n0] > 0
    seed_reputation[seed_mask] = seed_sum[:n0][seed_mask] / seed_count[:n0][seed_mask] / 10.0
    np.clip(seed_reputation, -1.0, 1.0, out=seed_reputation)
    seed_edges_list: List[Tuple[int, int]] = []
    for (a, b), tm in edge_first.items():
        if tm <= seed_cut_timestamp and a < n0 and (b < n0):
            seed_edges_list.append((a, b))
    seed_edges = _as_edge_array(sorted(seed_edges_list))
    post_times = [int(x) for x in unique_entry_times[seed_batch_pos + 1:].tolist()]
    if not post_times:
        raise ValueError('No post-seed node-entry batches were found.')
    full_edges_by_batch: List[List[Tuple[int, int]]] = [[] for _ in range(len(post_times))]
    for (a, b), tm in edge_first.items():
        if tm <= seed_cut_timestamp:
            continue
        idx = bisect_left(post_times, int(tm))
        if idx < len(post_times):
            full_edges_by_batch[idx].append((a, b))
    batches: List[EmpiricalBatch] = []
    total_new_old = 0
    total_new_new = 0
    for local_idx, batch_pos in enumerate(range(seed_batch_pos + 1, len(unique_entry_times))):
        tm = int(unique_entry_times[batch_pos])
        start = int(batch_starts[batch_pos])
        count = int(batch_counts[batch_pos])
        new_nodes = np.arange(start, start + count, dtype=np.int32)
        old_n = start
        m_old = np.zeros(count, dtype=np.int32)
        same_batch_edges: List[Tuple[int, int]] = []
        for (a, b), first_tm in edge_first.items():
            if first_tm != tm:
                continue
            a_new = int(entry_times[a]) == tm
            b_new = int(entry_times[b]) == tm
            if a_new and b_new:
                same_batch_edges.append((a, b))
            elif a_new and b < old_n:
                m_old[a - start] += 1
            elif b_new and a < old_n:
                m_old[b - start] += 1
        total_new_old += int(m_old.sum())
        total_new_new += len(same_batch_edges)
        batches.append(EmpiricalBatch(t=local_idx + 1, timestamp=tm, old_n=old_n, new_nodes=new_nodes, m_old=m_old, same_batch_edges=_as_edge_array(sorted(set(same_batch_edges))), empirical_full_edges=_as_edge_array(sorted(set(full_edges_by_batch[local_idx])))))
    full_post_seed_count = sum((len(x) for x in full_edges_by_batch))
    model_edge_upper = len(seed_edges) + total_new_old + total_new_new
    full_edge_upper = len(seed_edges) + full_post_seed_count
    max_edges_capacity = int(max(model_edge_upper, full_edge_upper) + 64)
    return PreparedRealData(raw_rows=int(len(df)), n_nodes=n_nodes, original_ids=original_ids, entry_times=entry_times, seed_n=n0, seed_cut_timestamp=seed_cut_timestamp, seed_edges=seed_edges, seed_reputation=seed_reputation, entry_reputation=entry_reputation, batches=tuple(batches), max_edges_capacity=max_edges_capacity, total_unique_undirected_edges=len(edge_first), total_scheme_a_new_old_edges=total_new_old, total_scheme_a_new_new_edges=total_new_new, total_full_post_seed_edges=full_post_seed_count)

def public_goods_game_edges(n: int, e: int, edges_u: np.ndarray, edges_v: np.ndarray, deg: np.ndarray, strategies: np.ndarray, r: float, c: float) -> np.ndarray:
    if n <= 0:
        return np.zeros(0, dtype=np.float64)
    s = strategies[:n]
    group_size = deg[:n].astype(np.float64) + 1.0
    if e <= 0:
        num_coop = s
        share = r * c * num_coop / group_size
        return share - c * group_size * s
    u = edges_u[:e]
    v = edges_v[:e]
    neighbor_coop = np.zeros(n, dtype=np.float64)
    np.add.at(neighbor_coop, u, s[v])
    np.add.at(neighbor_coop, v, s[u])
    num_coop = s + neighbor_coop
    share = r * c * num_coop / group_size
    neighbor_share = np.zeros(n, dtype=np.float64)
    np.add.at(neighbor_share, u, share[v])
    np.add.at(neighbor_share, v, share[u])
    return share + neighbor_share - c * group_size * s

def fermi_update_independent_fast(n: int, strategies: np.ndarray, payoffs: np.ndarray, neighbors: List[List[int]], kappa: float, mu: float, rng: np.random.Generator, out: np.ndarray) -> None:
    out[:n] = strategies[:n]
    if n <= 0 or mu <= 0.0:
        return
    update_nodes = np.flatnonzero(rng.random(n) < mu)
    if update_nodes.size == 0:
        return
    sampled_neighbors = np.empty(update_nodes.size, dtype=np.int32)
    valid = np.ones(update_nodes.size, dtype=bool)
    for pos, i in enumerate(update_nodes.tolist()):
        neigh = neighbors[i]
        if not neigh:
            valid[pos] = False
        else:
            sampled_neighbors[pos] = neigh[int(rng.integers(0, len(neigh)))]
    if not valid.all():
        update_nodes = update_nodes[valid]
        sampled_neighbors = sampled_neighbors[valid]
        if update_nodes.size == 0:
            return
    x = (payoffs[update_nodes] - payoffs[sampled_neighbors]) / float(kappa)
    x = np.clip(x, -50.0, 50.0)
    adoption_probability = 1.0 / (1.0 + np.exp(x))
    adopt = rng.random(update_nodes.size) < adoption_probability
    if np.any(adopt):
        out[update_nodes[adopt]] = strategies[sampled_neighbors[adopt]]

def _validate_config(cfg: CoevolutionConfig) -> None:
    if cfg.num_runs <= 0:
        raise ValueError('num_runs must be a positive integer.')
    if cfg.n_jobs <= 0:
        raise ValueError('n_jobs must be a positive integer.')
    if not 0.0 <= cfg.initial_coop_ratio <= 1.0:
        raise ValueError('initial_coop_ratio must be in [0, 1].')
    if cfg.gamma < 0.0:
        raise ValueError('gamma must be non-negative.')
    if not 0.0 <= cfg.theta <= 1.0:
        raise ValueError('theta must be in [0, 1].')
    if cfg.kappa <= 0.0:
        raise ValueError('kappa must be greater than 0.')
    if not 0.0 < cfg.mu <= 1.0:
        raise ValueError('mu must be in (0, 1].')
    if not 0.0 <= cfg.beta < 1.0:
        raise ValueError('beta must be in [0, 1).')
    if cfg.alpha < 0.0:
        raise ValueError('alpha must be non-negative.')

def _fixed_initial_strategies(n0: int, rho0: float, seed: int) -> np.ndarray:
    strategies = np.zeros(n0, dtype=np.float64)
    n_coop = int(round(rho0 * n0))
    rng = np.random.default_rng(int(seed))
    if n_coop > 0:
        idx = rng.choice(n0, size=n_coop, replace=False)
        strategies[idx] = 1.0
    return strategies

def _weighted_choice(candidates: np.ndarray, reputation: np.ndarray, gamma: float, rng: np.random.Generator) -> int:
    if candidates.size == 0:
        raise ValueError('The candidate node set is empty.')
    if candidates.size == 1:
        return int(candidates[0])
    if gamma <= 0.0:
        return int(rng.choice(candidates))
    x = reputation[candidates]
    xmax = float(np.max(x))
    weights = np.exp(gamma * (x - xmax))
    total = float(weights.sum())
    if not np.isfinite(total) or total <= 0.0:
        return int(rng.choice(candidates))
    return int(rng.choice(candidates, p=weights / total))

def _add_edge(u: int, v: int, e: int, edges_u: np.ndarray, edges_v: np.ndarray, deg: np.ndarray, neighbors: List[List[int]], edge_set: Set[Tuple[int, int]]) -> int:
    if u == v:
        return e
    a, b = (u, v) if u < v else (v, u)
    if (a, b) in edge_set:
        return e
    if e >= edges_u.size:
        raise RuntimeError('Edge-array capacity is insufficient; check max_edges_capacity.')
    edge_set.add((a, b))
    edges_u[e] = a
    edges_v[e] = b
    neighbors[a].append(b)
    neighbors[b].append(a)
    deg[a] += 1
    deg[b] += 1
    return e + 1

def _generate_model_targets(old_n: int, m: int, neighbors: List[List[int]], reputation: np.ndarray, gamma: float, theta: float, rng: np.random.Generator) -> List[int]:
    if m <= 0 or old_n <= 0:
        return []
    m = min(int(m), int(old_n))
    selected = np.zeros(old_n, dtype=bool)
    all_old = np.arange(old_n, dtype=np.int32)
    first = _weighted_choice(all_old, reputation, gamma, rng)
    targets = [first]
    selected[first] = True
    last = first
    while len(targets) < m:
        remaining = np.flatnonzero(~selected).astype(np.int32, copy=False)
        if remaining.size == 0:
            break
        local = np.asarray([x for x in neighbors[last] if x < old_n and (not selected[x])], dtype=np.int32)
        if local.size > 0 and rng.random() < theta:
            candidates = local
        else:
            candidates = remaining
        chosen = _weighted_choice(candidates, reputation, gamma, rng)
        selected[chosen] = True
        targets.append(chosen)
        last = chosen
    return targets

def _strategy_and_reputation_step(n: int, e: int, edges_u: np.ndarray, edges_v: np.ndarray, deg: np.ndarray, neighbors: List[List[int]], strategies: np.ndarray, strategies_next: np.ndarray, reputation: np.ndarray, cfg: CoevolutionConfig, rng_update: np.random.Generator) -> None:
    payoffs = public_goods_game_edges(n=n, e=e, edges_u=edges_u, edges_v=edges_v, deg=deg, strategies=strategies, r=cfg.r, c=cfg.c)
    fermi_update_independent_fast(n=n, strategies=strategies, payoffs=payoffs, neighbors=neighbors, kappa=cfg.kappa, mu=cfg.mu, rng=rng_update, out=strategies_next)
    reputation[:n] = cfg.beta * reputation[:n] + cfg.alpha * (2.0 * strategies_next[:n] - 1.0)
    strategies[:n] = strategies_next[:n]

def simulate_one_run(prepared: PreparedRealData, cfg: CoevolutionConfig, scenario: str, run_index: int) -> np.ndarray:
    """Run one coevolution trajectory and return the cooperation rate for t=0,...,T."""
    if scenario not in {'b_a_r_tcn_pgg', 'b_a_based_pgg'}:
        raise ValueError(f'Unknown scenario: {scenario}')
    seed_sequence = np.random.SeedSequence([int(cfg.seed), int(run_index)])
    seq_network, seq_strategy, seq_update = seed_sequence.spawn(3)
    rng_network = np.random.default_rng(seq_network)
    rng_strategy = np.random.default_rng(seq_strategy)
    rng_update = np.random.default_rng(seq_update)
    total_n = prepared.n_nodes
    max_e = prepared.max_edges_capacity
    strategies = np.zeros(total_n, dtype=np.float64)
    strategies_next = np.zeros(total_n, dtype=np.float64)
    reputation = np.zeros(total_n, dtype=np.float64)
    deg = np.zeros(total_n, dtype=np.int32)
    neighbors: List[List[int]] = [[] for _ in range(total_n)]
    edges_u = np.empty(max_e, dtype=np.int32)
    edges_v = np.empty(max_e, dtype=np.int32)
    edge_set: Set[Tuple[int, int]] = set()
    strategies[:prepared.seed_n] = _fixed_initial_strategies(prepared.seed_n, cfg.initial_coop_ratio, cfg.initial_strategy_seed)
    reputation_bound = cfg.alpha / (1.0 - cfg.beta) if cfg.alpha > 0.0 else 0.0
    reputation[:prepared.seed_n] = np.clip(prepared.seed_reputation, -reputation_bound, reputation_bound)
    e = 0
    for u, v in prepared.seed_edges.tolist():
        e = _add_edge(int(u), int(v), e, edges_u, edges_v, deg, neighbors, edge_set)
    n = prepared.seed_n
    T = len(prepared.batches)
    coop = np.empty(T + 1, dtype=np.float64)
    coop[0] = float(strategies[:n].mean())
    if T > 0:
        _strategy_and_reputation_step(n, e, edges_u, edges_v, deg, neighbors, strategies, strategies_next, reputation, cfg, rng_update)
    for batch_pos, batch in enumerate(prepared.batches):
        expected_old_n = batch.old_n
        if n != expected_old_n:
            raise RuntimeError(f'Batch-state mismatch: current n={n}, expected old_n={expected_old_n}.')
        rho_before_growth = float(strategies[:n].mean()) if n > 0 else 0.0
        for new_node in batch.new_nodes.tolist():
            strategies[new_node] = 1.0 if rng_strategy.random() < rho_before_growth else 0.0
            reputation[new_node] = float(np.clip(prepared.entry_reputation[new_node], -reputation_bound, reputation_bound))
        new_n = n + len(batch.new_nodes)
        if scenario == 'b_a_r_tcn_pgg':
            generated: List[Tuple[int, int]] = []
            for local_pos, new_node in enumerate(batch.new_nodes.tolist()):
                targets = _generate_model_targets(old_n=n, m=int(batch.m_old[local_pos]), neighbors=neighbors, reputation=reputation, gamma=cfg.gamma, theta=cfg.theta, rng=rng_network)
                generated.extend(((int(new_node), int(x)) for x in targets))
            for u, v in generated:
                e = _add_edge(u, v, e, edges_u, edges_v, deg, neighbors, edge_set)
            for u, v in batch.same_batch_edges.tolist():
                e = _add_edge(int(u), int(v), e, edges_u, edges_v, deg, neighbors, edge_set)
        else:
            for u, v in batch.empirical_full_edges.tolist():
                e = _add_edge(int(u), int(v), e, edges_u, edges_v, deg, neighbors, edge_set)
        n = new_n
        t = batch_pos + 1
        coop[t] = float(strategies[:n].mean())
        if t < T:
            _strategy_and_reputation_step(n, e, edges_u, edges_v, deg, neighbors, strategies, strategies_next, reputation, cfg, rng_update)
    return coop

def _worker_initializer(prepared: PreparedRealData, cfg: CoevolutionConfig) -> None:
    global _WORKER_PREPARED, _WORKER_CONFIG
    _WORKER_PREPARED = prepared
    _WORKER_CONFIG = cfg

def _worker_task(task: Tuple[str, int]) -> Tuple[str, int, np.ndarray]:
    if _WORKER_PREPARED is None or _WORKER_CONFIG is None:
        raise RuntimeError('Worker state has not been initialized.')
    scenario, run_index = task
    series = simulate_one_run(_WORKER_PREPARED, _WORKER_CONFIG, scenario, run_index)
    return (scenario, run_index, series)

def run_two_scenarios_monte_carlo(prepared: PreparedRealData, cfg: CoevolutionConfig) -> Dict[str, np.ndarray]:
    """Run both network scenarios for the configured number of Monte Carlo replicates."""
    _validate_config(cfg)
    scenarios = ('b_a_r_tcn_pgg', 'b_a_based_pgg')
    T1 = len(prepared.batches) + 1
    results = {scenario: np.empty((cfg.num_runs, T1), dtype=np.float64) for scenario in scenarios}
    tasks = [(scenario, run) for scenario in scenarios for run in range(cfg.num_runs)]
    if cfg.n_jobs == 1:
        for scenario, run in tasks:
            results[scenario][run, :] = simulate_one_run(prepared, cfg, scenario, run)
        return results
    completed = 0
    with ProcessPoolExecutor(max_workers=cfg.n_jobs, initializer=_worker_initializer, initargs=(prepared, cfg)) as executor:
        future_map = {executor.submit(_worker_task, task): task for task in tasks}
        for future in as_completed(future_map):
            scenario, run, series = future.result()
            results[scenario][run, :] = series
            completed += 1
            if completed % 10 == 0 or completed == len(tasks):
                print(f'Monte Carlo progress: {completed}/{len(tasks)}')
    return results

def save_cooperation_csv(run_matrix: np.ndarray, output_path: str | Path) -> Path:
    """Save t, run0,...,runN, and the across-run mean cooperation trajectory."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if run_matrix.ndim != 2:
        raise ValueError('run_matrix must be a two-dimensional array with shape (num_runs, T+1).')
    num_runs, time_len = run_matrix.shape
    data: Dict[str, np.ndarray] = {'t': np.arange(time_len, dtype=np.int32)}
    for run in range(num_runs):
        data[f'run{run}'] = run_matrix[run, :]
    data['average'] = np.mean(run_matrix, axis=0)
    pd.DataFrame(data).to_csv(output_path, index=False)
    return output_path
_WORKER_PREPARED: Optional[PreparedRealData] = None
_WORKER_CONFIG: Optional[CoevolutionConfig] = None
