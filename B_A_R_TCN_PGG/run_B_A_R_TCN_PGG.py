from __future__ import annotations

import math
import os
import warnings
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp

try:
    from numba import njit
    from numba.typed import List as NumbaList
    NUMBA_AVAILABLE = True
except Exception:
    NUMBA_AVAILABLE = False

from B_A_R_TCN_PGG import (
    CoevolutionConfig,
    load_bitcoinalpha,
    prepare_real_data,
    resolve_data_path,
    run_two_scenarios_monte_carlo,
    save_cooperation_csv,
)

EPS = 1e-15
NEG_INF = -1.0e300
MAX_EXACT_M = 18

@dataclass
class ChoiceEvent:
    batch_index: int
    timestamp: int
    new_node: int
    new_node_original: int
    targets: np.ndarray
    targets_original: np.ndarray
    target_neighbor_offsets: np.ndarray
    target_neighbor_flat: np.ndarray
    target_adjacency: np.ndarray

    @property
    def m(self) -> int:
        return int(self.targets.size)

@dataclass
class BatchData:
    batch_index: int
    timestamp: int
    old_n: int
    new_nodes: np.ndarray
    new_nodes_original: np.ndarray
    reputation_old: np.ndarray
    events: List[ChoiceEvent]
    new_old_edges: np.ndarray
    new_new_edges: np.ndarray
    excluded_old_old_edges: int

@dataclass
class PreparedData:
    raw_rows: int
    n_nodes: int
    n_unique_undirected_edges: int
    entry_times: np.ndarray
    original_ids: np.ndarray
    original_to_internal: Dict[int, int]
    seed_n_requested: int
    seed_n_actual: int
    seed_cut_timestamp: int
    seed_cut_batch_index: int
    seed_edges: np.ndarray
    seed_neighbors: List[Set[int]]
    batches: List[BatchData]
    max_m_old: int
    total_post_seed_new_old_edges: int
    total_post_seed_new_new_edges: int
    total_post_seed_excluded_old_old_edges: int

def prepare_parameter_estimation_data(df: pd.DataFrame, n0: int=100) -> PreparedData:
    """Prepare chronological entry batches and exact unordered target-set likelihood inputs."""
    if n0 <= 1:
        raise ValueError('n0 must be greater than 1.')
    src = df['source'].to_numpy(np.int64)
    tgt = df['target'].to_numpy(np.int64)
    rating = df['rating'].to_numpy(np.float64)
    times = df['time'].to_numpy(np.int64)
    entry_time_by_orig: Dict[int, int] = {}
    for s, t, tm in zip(src.tolist(), tgt.tolist(), times.tolist()):
        if s not in entry_time_by_orig or tm < entry_time_by_orig[s]:
            entry_time_by_orig[s] = tm
        if t not in entry_time_by_orig or tm < entry_time_by_orig[t]:
            entry_time_by_orig[t] = tm
    ordered_nodes = sorted(entry_time_by_orig.keys(), key=lambda x: (entry_time_by_orig[x], x))
    n_nodes = len(ordered_nodes)
    if n0 >= n_nodes:
        raise ValueError(f'n0={n0} must be smaller than the total number of nodes {n_nodes}.')
    original_ids = np.asarray(ordered_nodes, dtype=np.int64)
    original_to_internal = {int(u): idx for idx, u in enumerate(ordered_nodes)}
    entry_times = np.asarray([entry_time_by_orig[int(u)] for u in ordered_nodes], dtype=np.int64)
    unique_entry_times, batch_starts, batch_counts = np.unique(entry_times, return_index=True, return_counts=True)
    cum_counts = np.cumsum(batch_counts)
    seed_batch_pos = int(np.searchsorted(cum_counts, n0, side='left'))
    seed_n_actual = int(cum_counts[seed_batch_pos])
    seed_cut_timestamp = int(unique_entry_times[seed_batch_pos])
    edge_first: Dict[Tuple[int, int], int] = {}
    for s0, t0, tm in zip(src.tolist(), tgt.tolist(), times.tolist()):
        if s0 == t0:
            continue
        a = original_to_internal[int(s0)]
        b = original_to_internal[int(t0)]
        if a > b:
            a, b = (b, a)
        key = (a, b)
        old = edge_first.get(key)
        if old is None or tm < old:
            edge_first[key] = int(tm)
    edges_by_time: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    for edge, tm in edge_first.items():
        edges_by_time[int(tm)].append(edge)
    seed_edge_list: List[Tuple[int, int]] = []
    seed_neighbors: List[Set[int]] = [set() for _ in range(n_nodes)]
    for (a, b), tm in edge_first.items():
        if tm <= seed_cut_timestamp:
            if a < seed_n_actual and b < seed_n_actual:
                seed_edge_list.append((a, b))
                seed_neighbors[a].add(b)
                seed_neighbors[b].add(a)
    seed_edges = np.asarray(seed_edge_list, dtype=np.int32).reshape(-1, 2)
    neighbors: List[Set[int]] = [set(x) for x in seed_neighbors]
    order = np.argsort(times, kind='mergesort')
    tgt_sorted = tgt[order]
    rating_sorted = rating[order]
    time_sorted = times[order]
    rep_sum = np.zeros(n_nodes, dtype=np.float64)
    rep_count = np.zeros(n_nodes, dtype=np.int32)
    rating_ptr = 0
    batches: List[BatchData] = []
    max_m_old = 0
    total_new_old = 0
    total_new_new = 0
    total_excluded_oo = 0
    for batch_pos in range(seed_batch_pos + 1, len(unique_entry_times)):
        tm = int(unique_entry_times[batch_pos])
        start = int(batch_starts[batch_pos])
        count = int(batch_counts[batch_pos])
        new_nodes = np.arange(start, start + count, dtype=np.int32)
        old_n = start
        while rating_ptr < len(time_sorted) and int(time_sorted[rating_ptr]) < tm:
            v_orig = int(tgt_sorted[rating_ptr])
            v = original_to_internal[v_orig]
            rep_sum[v] += float(rating_sorted[rating_ptr])
            rep_count[v] += 1
            rating_ptr += 1
        reputation_old = np.zeros(old_n, dtype=np.float64)
        positive = rep_count[:old_n] > 0
        np.divide(rep_sum[:old_n], rep_count[:old_n] * 10.0, out=reputation_old, where=positive)
        np.clip(reputation_old, -1.0, 1.0, out=reputation_old)
        targets_by_new: Dict[int, List[int]] = defaultdict(list)
        new_old_edges: List[Tuple[int, int]] = []
        new_new_edges: List[Tuple[int, int]] = []
        excluded_old_old = 0
        for a, b in edges_by_time.get(tm, []):
            ea = int(entry_times[a])
            eb = int(entry_times[b])
            a_new = ea == tm
            b_new = eb == tm
            if a_new and b_new:
                new_new_edges.append((a, b))
            elif a_new and eb < tm:
                targets_by_new[a].append(b)
                new_old_edges.append((a, b))
            elif b_new and ea < tm:
                targets_by_new[b].append(a)
                new_old_edges.append((b, a))
            elif ea < tm and eb < tm:
                excluded_old_old += 1
            else:
                raise RuntimeError('An edge timestamp inconsistent with the node-entry definition was found.')
        events: List[ChoiceEvent] = []
        for new_node in new_nodes.tolist():
            target_list = sorted(set(targets_by_new.get(int(new_node), [])))
            if not target_list:
                continue
            targets_arr = np.asarray(target_list, dtype=np.int32)
            m = int(targets_arr.size)
            max_m_old = max(max_m_old, m)
            target_neighbor_offsets = np.empty(m + 1, dtype=np.int32)
            target_neighbor_offsets[0] = 0
            total_neighbor_items = sum((len(neighbors[int(v)]) for v in targets_arr))
            target_neighbor_flat = np.empty(total_neighbor_items, dtype=np.int32)
            cursor = 0
            for row, v in enumerate(targets_arr):
                neigh_set = neighbors[int(v)]
                degree_v = len(neigh_set)
                if degree_v:
                    target_neighbor_flat[cursor:cursor + degree_v] = np.fromiter(neigh_set, dtype=np.int32, count=degree_v)
                cursor += degree_v
                target_neighbor_offsets[row + 1] = cursor
            target_adjacency = np.zeros((m, m), dtype=np.uint8)
            for row in range(m):
                v = int(targets_arr[row])
                neigh_set = neighbors[v]
                for col in range(row + 1, m):
                    if int(targets_arr[col]) in neigh_set:
                        target_adjacency[row, col] = 1
                        target_adjacency[col, row] = 1
            events.append(ChoiceEvent(batch_index=len(batches), timestamp=tm, new_node=int(new_node), new_node_original=int(original_ids[new_node]), targets=targets_arr, targets_original=original_ids[targets_arr].astype(np.int64, copy=True), target_neighbor_offsets=target_neighbor_offsets, target_neighbor_flat=target_neighbor_flat, target_adjacency=target_adjacency))
        for u, v in new_old_edges:
            neighbors[u].add(v)
            neighbors[v].add(u)
        for u, v in new_new_edges:
            neighbors[u].add(v)
            neighbors[v].add(u)
        total_new_old += len(new_old_edges)
        total_new_new += len(new_new_edges)
        total_excluded_oo += excluded_old_old
        batches.append(BatchData(batch_index=len(batches), timestamp=tm, old_n=old_n, new_nodes=new_nodes, new_nodes_original=original_ids[new_nodes].astype(np.int64, copy=True), reputation_old=reputation_old, events=events, new_old_edges=np.asarray(new_old_edges, dtype=np.int32).reshape(-1, 2), new_new_edges=np.asarray(new_new_edges, dtype=np.int32).reshape(-1, 2), excluded_old_old_edges=excluded_old_old))
    return PreparedData(raw_rows=int(len(df)), n_nodes=n_nodes, n_unique_undirected_edges=len(edge_first), entry_times=entry_times, original_ids=original_ids, original_to_internal=original_to_internal, seed_n_requested=n0, seed_n_actual=seed_n_actual, seed_cut_timestamp=seed_cut_timestamp, seed_cut_batch_index=seed_batch_pos, seed_edges=seed_edges, seed_neighbors=seed_neighbors, batches=batches, max_m_old=max_m_old, total_post_seed_new_old_edges=total_new_old, total_post_seed_new_new_edges=total_new_new, total_post_seed_excluded_old_old_edges=total_excluded_oo)

def _logaddexp_scalar(a: float, b: float) -> float:
    if a <= NEG_INF / 2:
        return b
    if b <= NEG_INF / 2:
        return a
    if a < b:
        a, b = (b, a)
    return a + math.log1p(math.exp(b - a))

def _unordered_set_logprob_python(target_weights: np.ndarray, global_total: float, local_totals: np.ndarray, target_adjacency: np.ndarray, theta: float) -> float:
    m = int(target_weights.size)
    if m == 0:
        return 0.0
    if m == 1:
        return float(math.log(float(target_weights[0])) - math.log(global_total))
    nmask = 1 << m
    subset_sum = np.zeros(nmask, dtype=np.float64)
    local_selected = np.zeros((m, nmask), dtype=np.float64)
    for mask in range(1, nmask):
        lsb = mask & -mask
        k = lsb.bit_length() - 1
        prev = mask ^ lsb
        wk = float(target_weights[k])
        subset_sum[mask] = subset_sum[prev] + wk
        local_selected[:, mask] = local_selected[:, prev] + target_adjacency[:, k] * wk
    logdp = np.full((nmask, m), NEG_INF, dtype=np.float64)
    for first in range(m):
        logdp[1 << first, first] = math.log(float(target_weights[first])) - math.log(global_total)
    log_theta = math.log(theta) if theta > 0.0 else NEG_INF
    log_one_minus = math.log1p(-theta) if theta < 1.0 else NEG_INF
    full = nmask - 1
    for mask in range(1, full):
        global_denom = global_total - float(subset_sum[mask])
        if global_denom <= EPS:
            continue
        for last in range(m):
            current = float(logdp[mask, last])
            if current <= NEG_INF / 2:
                continue
            local_denom = float(local_totals[last] - local_selected[last, mask])
            local_available = local_denom > EPS
            for nxt in range(m):
                if mask & 1 << nxt:
                    continue
                log_pg = math.log(float(target_weights[nxt])) - math.log(global_denom)
                if not local_available:
                    log_p = log_pg
                else:
                    term_g = log_one_minus + log_pg if theta < 1.0 else NEG_INF
                    term_l = NEG_INF
                    if theta > 0.0 and target_adjacency[last, nxt] != 0:
                        term_l = log_theta + math.log(float(target_weights[nxt])) - math.log(local_denom)
                    log_p = _logaddexp_scalar(term_l, term_g)
                if log_p <= NEG_INF / 2:
                    continue
                new_mask = mask | 1 << nxt
                logdp[new_mask, nxt] = _logaddexp_scalar(float(logdp[new_mask, nxt]), current + log_p)
    return float(logsumexp(logdp[full, :]))

def chronological_split(batches: Sequence[BatchData], train_fraction: float) -> Tuple[np.ndarray, np.ndarray]:
    if not 0.0 < train_fraction < 1.0:
        raise ValueError('train_fraction must be in (0, 1).')
    n = len(batches)
    if n < 2:
        raise ValueError('At least two post-seed entry batches are required for a chronological train/test split.')
    split = int(math.floor(n * train_fraction))
    split = min(max(split, 1), n - 1)
    return (np.arange(split, dtype=np.int32), np.arange(split, n, dtype=np.int32))
if NUMBA_AVAILABLE:

    @njit(cache=True, nogil=True)
    def _unordered_set_logprob_scaled_workspace_numba(target_weights: np.ndarray, local_totals: np.ndarray, target_adjacency: np.ndarray, m: int, global_total: float, theta: float, subset_sum: np.ndarray, local_selected: np.ndarray, dp: np.ndarray, prev_mask: np.ndarray, bit_index: np.ndarray, popcount: np.ndarray) -> float:
        if m == 0:
            return 0.0
        if m == 1:
            return math.log(target_weights[0]) - math.log(global_total)
        nmask = 1 << m
        subset_sum[0] = 0.0
        for last in range(m):
            local_selected[last, 0] = 0.0
        for mask in range(1, nmask):
            prev = prev_mask[mask]
            k = bit_index[mask]
            wk = target_weights[k]
            subset_sum[mask] = subset_sum[prev] + wk
            for last in range(m):
                value = local_selected[last, prev]
                if target_adjacency[last, k] != 0:
                    value += wk
                local_selected[last, mask] = value
        for mask in range(nmask):
            for last in range(m):
                dp[mask, last] = 0.0
        layer_scale = 0.0
        for first in range(m):
            value = target_weights[first] / global_total
            dp[1 << first, first] = value
            layer_scale += value
        if layer_scale <= 0.0 or not math.isfinite(layer_scale):
            return NEG_INF
        inv_scale = 1.0 / layer_scale
        for first in range(m):
            dp[1 << first, first] *= inv_scale
        log_scale = math.log(layer_scale)
        one_minus_theta = 1.0 - theta
        full = nmask - 1
        for selected_size in range(1, m):
            for mask in range(1, full):
                if popcount[mask] != selected_size:
                    continue
                global_denom = global_total - subset_sum[mask]
                if global_denom <= EPS:
                    continue
                for last in range(m):
                    current = dp[mask, last]
                    if current == 0.0:
                        continue
                    local_denom = local_totals[last] - local_selected[last, mask]
                    local_available = local_denom > EPS
                    for nxt in range(m):
                        if mask & 1 << nxt:
                            continue
                        p_global = target_weights[nxt] / global_denom
                        if not local_available:
                            probability = p_global
                        else:
                            probability = one_minus_theta * p_global
                            if target_adjacency[last, nxt] != 0:
                                probability += theta * target_weights[nxt] / local_denom
                        if probability > 0.0:
                            dp[mask | 1 << nxt, nxt] += current * probability
            next_size = selected_size + 1
            layer_scale = 0.0
            for mask in range(1, nmask):
                if popcount[mask] != next_size:
                    continue
                for last in range(m):
                    layer_scale += dp[mask, last]
            if layer_scale <= 0.0 or not math.isfinite(layer_scale):
                return NEG_INF
            inv_scale = 1.0 / layer_scale
            for mask in range(1, nmask):
                if popcount[mask] != next_size:
                    continue
                for last in range(m):
                    dp[mask, last] *= inv_scale
            log_scale += math.log(layer_scale)
        return log_scale

    @njit(cache=True, nogil=True)
    def _dataset_loglik_packed_numba(reputations, event_starts: np.ndarray, event_targets, event_neighbor_offsets, event_neighbor_flat, event_adjacency, gamma: float, theta: float, max_m: int, max_old_n: int) -> float:
        if gamma < 0.0 or theta < 0.0 or theta > 1.0:
            return NEG_INF
        if max_m > MAX_EXACT_M:
            return NEG_INF
        weights = np.empty(max(max_old_n, 1), dtype=np.float64)
        target_weights = np.empty(max(max_m, 1), dtype=np.float64)
        local_totals = np.empty(max(max_m, 1), dtype=np.float64)
        max_nmask = 1 << max(max_m, 1)
        subset_sum = np.empty(max_nmask, dtype=np.float64)
        local_selected = np.empty((max(max_m, 1), max_nmask), dtype=np.float64)
        dp = np.empty((max_nmask, max(max_m, 1)), dtype=np.float64)
        prev_mask = np.empty(max_nmask, dtype=np.int32)
        bit_index = np.empty(max_nmask, dtype=np.int16)
        popcount = np.empty(max_nmask, dtype=np.int16)
        prev_mask[0] = 0
        bit_index[0] = -1
        popcount[0] = 0
        for mask in range(1, max_nmask):
            lsb = mask & -mask
            k = 0
            tmp = lsb
            while tmp > 1:
                tmp >>= 1
                k += 1
            prev_mask[mask] = mask ^ lsb
            bit_index[mask] = k
            popcount[mask] = popcount[mask ^ lsb] + 1
        total_ll = 0.0
        for batch_pos in range(len(reputations)):
            rep = reputations[batch_pos]
            n_old = rep.size
            max_rep = rep[0] if n_old else 0.0
            for i in range(1, n_old):
                if rep[i] > max_rep:
                    max_rep = rep[i]
            global_total = 0.0
            for i in range(n_old):
                weight = math.exp(gamma * (rep[i] - max_rep))
                weights[i] = weight
                global_total += weight
            if global_total <= 0.0 or not math.isfinite(global_total):
                return NEG_INF
            for event_pos in range(event_starts[batch_pos], event_starts[batch_pos + 1]):
                targets = event_targets[event_pos]
                m = targets.size
                for j in range(m):
                    target_weights[j] = weights[targets[j]]
                if m == 1:
                    event_ll = math.log(target_weights[0]) - math.log(global_total)
                else:
                    offsets = event_neighbor_offsets[event_pos]
                    flat = event_neighbor_flat[event_pos]
                    for row in range(m):
                        value = 0.0
                        for q in range(offsets[row], offsets[row + 1]):
                            value += weights[flat[q]]
                        local_totals[row] = value
                    event_ll = _unordered_set_logprob_scaled_workspace_numba(target_weights, local_totals, event_adjacency[event_pos], m, global_total, theta, subset_sum, local_selected, dp, prev_mask, bit_index, popcount)
                if event_ll <= NEG_INF / 2 or not math.isfinite(event_ll):
                    return NEG_INF
                total_ll += event_ll
        return total_ll

class LikelihoodEvaluator:
    """Pack observed entry events for repeated likelihood evaluation during optimization."""

    def __init__(self, batches: Sequence[BatchData], batch_indices: Sequence[int]):
        self.batches = batches
        self.batch_indices = np.asarray(batch_indices, dtype=np.int32)
        self.n_events = 0
        self.n_edges = 0
        self.max_m = 0
        self.max_old_n = 0
        self._cache: Dict[Tuple[float, float], float] = {}
        self._numba_ready = False
        if NUMBA_AVAILABLE:
            reputations = NumbaList()
            event_targets = NumbaList()
            event_neighbor_offsets = NumbaList()
            event_neighbor_flat = NumbaList()
            event_adjacency = NumbaList()
            event_starts = [0]
            for bi in self.batch_indices:
                batch = batches[int(bi)]
                reputations.append(np.ascontiguousarray(batch.reputation_old, dtype=np.float64))
                self.max_old_n = max(self.max_old_n, int(batch.old_n))
                for event in batch.events:
                    event_targets.append(np.ascontiguousarray(event.targets, dtype=np.int32))
                    event_neighbor_offsets.append(np.ascontiguousarray(event.target_neighbor_offsets, dtype=np.int32))
                    event_neighbor_flat.append(np.ascontiguousarray(event.target_neighbor_flat, dtype=np.int32))
                    event_adjacency.append(np.ascontiguousarray(event.target_adjacency, dtype=np.uint8))
                    self.n_events += 1
                    self.n_edges += event.m
                    self.max_m = max(self.max_m, event.m)
                event_starts.append(len(event_targets))
            if self.n_events > 0:
                if self.max_m > MAX_EXACT_M:
                    raise ValueError(f'Found m={self.max_m}; exact unordered-set likelihood is O(2^m), and the current safety limit is {MAX_EXACT_M}.')
                self._reputations = reputations
                self._event_starts = np.asarray(event_starts, dtype=np.int32)
                self._event_targets = event_targets
                self._event_neighbor_offsets = event_neighbor_offsets
                self._event_neighbor_flat = event_neighbor_flat
                self._event_adjacency = event_adjacency
                self._numba_ready = True
        else:
            for bi in self.batch_indices:
                batch = batches[int(bi)]
                self.max_old_n = max(self.max_old_n, int(batch.old_n))
                for event in batch.events:
                    self.n_events += 1
                    self.n_edges += event.m
                    self.max_m = max(self.max_m, event.m)

    def warm_up(self) -> None:
        if self._numba_ready:
            self.loglik(0.0, 0.5, use_cache=False)

    def _python_loglik(self, gamma: float, theta: float, return_event_values: bool=False) -> Tuple[float, Optional[List[float]]]:
        total_ll = 0.0
        event_values: Optional[List[float]] = [] if return_event_values else None
        for bi in self.batch_indices:
            batch = self.batches[int(bi)]
            if not batch.events:
                continue
            rep = batch.reputation_old
            z = gamma * rep
            if z.size:
                z = z - float(np.max(z))
            weights = np.exp(z)
            global_total = float(weights.sum())
            if not np.isfinite(global_total) or global_total <= 0.0:
                return (NEG_INF, event_values)
            for event in batch.events:
                target_weights = weights[event.targets]
                if event.m == 1:
                    event_ll = math.log(float(target_weights[0])) - math.log(global_total)
                else:
                    local_totals = np.empty(event.m, dtype=np.float64)
                    offsets = event.target_neighbor_offsets
                    flat = event.target_neighbor_flat
                    for row in range(event.m):
                        local_totals[row] = float(weights[flat[offsets[row]:offsets[row + 1]]].sum())
                    event_ll = _unordered_set_logprob_python(target_weights, global_total, local_totals, event.target_adjacency, theta)
                if not np.isfinite(event_ll) or event_ll <= NEG_INF / 2:
                    return (NEG_INF, event_values)
                total_ll += float(event_ll)
                if event_values is not None:
                    event_values.append(float(event_ll))
        return (float(total_ll), event_values)

    def loglik(self, gamma: float, theta: float, *, use_cache: bool=True, return_event_values: bool=False) -> Tuple[float, int, int, Optional[List[float]]]:
        gamma = float(gamma)
        theta = float(theta)
        if gamma < 0.0 or not 0.0 <= theta <= 1.0:
            return (NEG_INF, self.n_events, self.n_edges, [] if return_event_values else None)
        if return_event_values:
            ll, values = self._python_loglik(gamma, theta, return_event_values=True)
            return (ll, self.n_events, self.n_edges, values)
        key = (gamma, theta)
        if use_cache:
            cached = self._cache.get(key)
            if cached is not None:
                return (cached, self.n_events, self.n_edges, None)
        if self._numba_ready:
            ll = float(_dataset_loglik_packed_numba(self._reputations, self._event_starts, self._event_targets, self._event_neighbor_offsets, self._event_neighbor_flat, self._event_adjacency, gamma, theta, self.max_m, self.max_old_n))
        else:
            ll, _ = self._python_loglik(gamma, theta, return_event_values=False)
        if use_cache:
            if len(self._cache) >= 2048:
                self._cache.clear()
            self._cache[key] = ll
        return (ll, self.n_events, self.n_edges, None)

def fit_full_model(evaluator: LikelihoodEvaluator, gamma_max: float=20.0, workers: int=1) -> Dict[str, object]:
    """Estimate gamma and theta from multiple starting values using bounded maximum likelihood."""
    from concurrent.futures import ThreadPoolExecutor
    raw_starts = [(0.0, 0.1), (0.0, 0.5), (0.5, 0.25), (1.0, 0.5), (2.0, 0.75), (5.0, 0.9)]
    starts: List[Tuple[float, float]] = []
    for gamma0, theta0 in raw_starts:
        start = (min(float(gamma0), float(gamma_max)), float(theta0))
        if start not in starts:
            starts.append(start)

    def optimize_from(start: Tuple[float, float]):
        local_cache: Dict[Tuple[float, float], float] = {}

        def objective(x: np.ndarray) -> float:
            key = (float(x[0]), float(x[1]))
            value = local_cache.get(key)
            if value is not None:
                return value
            ll, _, _, _ = evaluator.loglik(key[0], key[1], use_cache=False, return_event_values=False)
            value = 1e+100 if ll <= NEG_INF / 2 else -ll
            local_cache[key] = value
            return value
        return minimize(objective, x0=np.asarray(start, dtype=np.float64), method='L-BFGS-B', bounds=[(0.0, gamma_max), (0.0, 1.0)], options={'maxiter': 300, 'ftol': 1e-10, 'gtol': 1e-07, 'maxls': 30})
    workers = max(1, int(workers))
    if not NUMBA_AVAILABLE:
        workers = 1
    workers = min(workers, len(starts))
    if workers == 1:
        results = [optimize_from(start) for start in starts]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(optimize_from, starts))
    best = min(results, key=lambda result: float(result.fun))
    return {'gamma': float(best.x[0]), 'theta': float(best.x[1]), 'train_loglik': -float(best.fun), 'success': bool(best.success), 'status': int(best.status), 'message': str(best.message), 'nit': int(best.nit), 'nfev': int(best.nfev), 'total_nfev': int(sum((int(result.nfev) for result in results))), 'starts_run': len(starts), 'workers': workers}

def numerical_hessian_2d(func, x: np.ndarray, steps: Optional[np.ndarray]=None) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if steps is None:
        steps = np.asarray([max(0.0001, 0.001 * max(1.0, abs(x[0]))), 0.0001])
    h0, h1 = (float(steps[0]), float(steps[1]))
    f00 = float(func(x))
    hessian = np.zeros((2, 2), dtype=float)
    xp = x.copy()
    xm = x.copy()
    xp[0] += h0
    xm[0] -= h0
    hessian[0, 0] = (float(func(xp)) - 2.0 * f00 + float(func(xm))) / (h0 * h0)
    xp = x.copy()
    xm = x.copy()
    xp[1] += h1
    xm[1] -= h1
    hessian[1, 1] = (float(func(xp)) - 2.0 * f00 + float(func(xm))) / (h1 * h1)
    xpp = x + np.asarray([h0, h1])
    xpm = x + np.asarray([h0, -h1])
    xmp = x + np.asarray([-h0, h1])
    xmm = x + np.asarray([-h0, -h1])
    hessian[0, 1] = hessian[1, 0] = (float(func(xpp)) - float(func(xpm)) - float(func(xmp)) + float(func(xmm))) / (4.0 * h0 * h1)
    return hessian

def approximate_parameter_uncertainty(evaluator: LikelihoodEvaluator, gamma: float, theta: float) -> Dict[str, float]:

    def nll(x: np.ndarray) -> float:
        g = max(float(x[0]), 0.0)
        th = min(max(float(x[1]), 1e-09), 1.0 - 1e-09)
        ll, _, _, _ = evaluator.loglik(g, th)
        return -ll
    try:
        hessian = numerical_hessian_2d(nll, np.asarray([gamma, theta], dtype=float))
        covariance = np.linalg.inv(hessian)
        standard_errors = np.sqrt(np.maximum(np.diag(covariance), 0.0))
        if not np.all(np.isfinite(standard_errors)):
            raise np.linalg.LinAlgError('Non-finite standard error')
        return {'gamma_se': float(standard_errors[0]), 'theta_se': float(standard_errors[1]), 'gamma_ci_low': max(0.0, float(gamma - 1.96 * standard_errors[0])), 'gamma_ci_high': float(gamma + 1.96 * standard_errors[0]), 'theta_ci_low': max(0.0, float(theta - 1.96 * standard_errors[1])), 'theta_ci_high': min(1.0, float(theta + 1.96 * standard_errors[1])), 'hessian_condition': float(np.linalg.cond(hessian))}
    except Exception as exc:
        warnings.warn(f'Unable to obtain reliable Hessian-based standard errors: {exc}')
        return {'gamma_se': float('nan'), 'theta_se': float('nan'), 'gamma_ci_low': float('nan'), 'gamma_ci_high': float('nan'), 'theta_ci_low': float('nan'), 'theta_ci_high': float('nan'), 'hessian_condition': float('nan')}

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
DATA_DIR = REPO_ROOT / "data"
DATA_PATH: Path = DATA_DIR / "soc-sign-bitcoinalpha.csv.gz"
OUTPUT_DIR = SCRIPT_DIR

N0 = 100
TRAIN_FRACTION = 0.70
GAMMA_MAX = 20.0
FIT_WORKERS = 0

NUM_RUNS = 50
N_JOBS = min(20, os.cpu_count() or 1)
SEED = 42
INITIAL_STRATEGY_SEED = 42
INITIAL_COOP_RATIO = 0.5

R = 3.5
C = 1.0
KAPPA = 0.5
MU = 0.1
BETA = 0.8
ALPHA = 0.2


def count_events_edges(
    batches: Sequence[BatchData], indices: Sequence[int]
) -> Tuple[int, int, int]:
    n_events = 0
    n_edges = 0
    n_multi = 0
    for batch_index in indices:
        for event in batches[int(batch_index)].events:
            n_events += 1
            n_edges += event.m
            if event.m >= 2:
                n_multi += 1
    return n_events, n_edges, n_multi


def estimate_parameters(df: pd.DataFrame) -> Tuple[Dict[str, object], PreparedData]:
    prepared = prepare_parameter_estimation_data(df, n0=N0)
    if prepared.seed_n_actual != N0:
        raise ValueError(
            f"The N0={N0} boundary falls inside a simultaneous-entry batch; "
            f"retaining that full batch would give N0={prepared.seed_n_actual}."
        )

    train_idx, test_idx = chronological_split(prepared.batches, TRAIN_FRACTION)
    train_evaluator = LikelihoodEvaluator(prepared.batches, train_idx)
    if train_evaluator.n_edges <= 0:
        raise RuntimeError("The training set contains no new-to-old edges for estimation.")

    if NUMBA_AVAILABLE:
        train_evaluator.warm_up()

    fit_workers = FIT_WORKERS
    if fit_workers <= 0:
        fit_workers = min(4, os.cpu_count() or 1) if NUMBA_AVAILABLE else 1

    fit = fit_full_model(
        train_evaluator,
        gamma_max=GAMMA_MAX,
        workers=fit_workers,
    )
    uncertainty = approximate_parameter_uncertainty(
        train_evaluator,
        fit["gamma"],
        fit["theta"],
    )

    tr_events, tr_edges, tr_multi = count_events_edges(prepared.batches, train_idx)
    te_events, te_edges, te_multi = count_events_edges(prepared.batches, test_idx)

    parameter_row = {
        "model": "B_A_R_TCN_PGG",
        "N0_requested": N0,
        "N0_actual": prepared.seed_n_actual,
        "gamma_hat": fit["gamma"],
        "theta_hat": fit["theta"],
        **uncertainty,
        "optimizer_success": fit["success"],
        "optimizer_status": fit["status"],
        "optimizer_message": fit["message"],
        "optimizer_iterations": fit["nit"],
        "optimizer_evaluations": fit["nfev"],
        "optimizer_evaluations_best_start": fit["nfev"],
        "optimizer_evaluations_all_starts": fit["total_nfev"],
        "optimizer_starts": fit["starts_run"],
        "optimizer_workers": fit["workers"],
        "train_fraction": TRAIN_FRACTION,
        "train_batches": len(train_idx),
        "test_batches": len(test_idx),
        "train_events": tr_events,
        "test_events": te_events,
        "train_new_old_edges": tr_edges,
        "test_new_old_edges": te_edges,
        "train_events_m_ge_2": tr_multi,
        "test_events_m_ge_2": te_multi,
        "max_m_old": prepared.max_m_old,
        "seed_cut_timestamp": prepared.seed_cut_timestamp,
    }
    return parameter_row, prepared


def main() -> None:
    data_file = resolve_data_path(DATA_PATH)
    print(f"Loading Bitcoin-Alpha data: {data_file}", flush=True)
    df = load_bitcoinalpha(data_file)

    print("Estimating gamma and theta...", flush=True)
    parameter_row, _ = estimate_parameters(df)
    parameter_path = OUTPUT_DIR / "parameter_estimation.csv"
    pd.DataFrame([parameter_row]).to_csv(parameter_path, index=False)
    gamma_hat = float(parameter_row["gamma_hat"])
    theta_hat = float(parameter_row["theta_hat"])
    print(
        f"Estimated parameters: gamma={gamma_hat:.8f}, theta={theta_hat:.8f}",
        flush=True,
    )

    prepared_simulation = prepare_real_data(df, n0=N0)
    config = CoevolutionConfig(
        num_runs=NUM_RUNS,
        n_jobs=N_JOBS,
        seed=SEED,
        initial_strategy_seed=INITIAL_STRATEGY_SEED,
        initial_coop_ratio=INITIAL_COOP_RATIO,
        r=R,
        c=C,
        kappa=KAPPA,
        mu=MU,
        beta=BETA,
        alpha=ALPHA,
        gamma=gamma_hat,
        theta=theta_hat,
    )

    print(f"Running {NUM_RUNS} Monte Carlo replicates for both scenarios...", flush=True)
    results = run_two_scenarios_monte_carlo(prepared_simulation, config)

    model_path = save_cooperation_csv(
        results["b_a_r_tcn_pgg"],
        OUTPUT_DIR / "coop_B_A_R_TCN_PGG.csv",
    )
    empirical_path = save_cooperation_csv(
        results["b_a_based_pgg"],
        OUTPUT_DIR / "coop_B_A_based_PGG.csv",
    )

    print("Generated files:", flush=True)
    print(f"  {parameter_path.name}", flush=True)
    print(f"  {empirical_path.name}", flush=True)
    print(f"  {model_path.name}", flush=True)


if __name__ == "__main__":
    main()
