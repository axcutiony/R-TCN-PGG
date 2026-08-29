"""Fu-style reputation-based partner-switching PGG baseline."""

from __future__ import annotations

import math
import os
import random
import tempfile
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import networkx as nx
import numpy as np
import pandas as pd

try:
    import scipy.sparse as _scipy_sparse
except Exception:                             
    _scipy_sparse = None

try:
    from numba import njit as _njit
    _NUMBA_AVAILABLE = True
except Exception:                                       
    _njit = None
    _NUMBA_AVAILABLE = False


if _NUMBA_AVAILABLE:
    @_njit(cache=True, nogil=True)
    def _numba_build_csr_from_edges_u16(edge_u, edge_v, n):

        degree = np.zeros(n, dtype=np.int32)
        active_edges = 0
        for e in range(edge_u.size):
            u = edge_u[e]
            if u < 0:
                continue
            v = edge_v[e]
            degree[u] += 1
            degree[v] += 1
            active_edges += 1

        indptr = np.empty(n + 1, dtype=np.int32)
        indptr[0] = 0
        for i in range(n):
            indptr[i + 1] = indptr[i] + degree[i]

        indices = np.empty(2 * active_edges, dtype=np.int32)
        cursor = indptr[:-1].copy()
        for e in range(edge_u.size):
            u = edge_u[e]
            if u < 0:
                continue
            v = edge_v[e]
            indices[cursor[u]] = v
            cursor[u] += 1
            indices[cursor[v]] = u
            cursor[v] += 1
        return indptr, indices


    @_njit(cache=True, nogil=True)
    def _numba_bfs_rows_inplace_u16(dist, indptr, indices, sources, inf_value):

        n = dist.shape[0]
        queue = np.empty(n, dtype=np.int32)
        delta = np.int64(0)
        for bi in range(sources.size):
            source = sources[bi]
            row = dist[source]

            old_sum = np.int64(0)
            for j in range(n):
                old_sum += np.int64(row[j])
                row[j] = inf_value

            row[source] = 0
            queue[0] = source
            head = 0
            tail = 1
            while head < tail:
                u = queue[head]
                head += 1
                next_distance = row[u] + 1
                for pos in range(indptr[u], indptr[u + 1]):
                    v = indices[pos]
                    if row[v] == inf_value:
                        row[v] = next_distance
                        queue[tail] = v
                        tail += 1

            if tail != n:
                return delta, False

            new_sum = np.int64(0)
            for j in range(n):
                new_sum += np.int64(row[j])
            delta += new_sum - old_sum
        return delta, True


    @_njit(cache=True, nogil=True)
    def _numba_bfs_cross_update_u16(
        dist, indptr, indices, sources, targets, inf_value
    ):


        n = dist.shape[0]
        queue = np.empty(n, dtype=np.int32)
        scratch = np.empty(n, dtype=np.uint16)
        target_mark = np.zeros(n, dtype=np.uint8)
        for z in range(targets.size):
            target_mark[targets[z]] = 1

        delta = np.int64(0)
        for bi in range(sources.size):
            for j in range(n):
                scratch[j] = inf_value

            source = sources[bi]
            scratch[source] = 0
            queue[0] = source
            head = 0
            tail = 1
            remaining = targets.size

            while head < tail and remaining > 0:
                u = queue[head]
                head += 1
                next_distance = scratch[u] + 1
                for pos in range(indptr[u], indptr[u + 1]):
                    v = indices[pos]
                    if scratch[v] == inf_value:
                        scratch[v] = next_distance
                        queue[tail] = v
                        tail += 1
                        if target_mark[v] != 0:
                            remaining -= 1

            if remaining != 0:
                return delta, False

            for z in range(targets.size):
                target = targets[z]
                new_distance = scratch[target]
                old_distance = dist[source, target]
                if new_distance != old_distance:
                    dist[source, target] = new_distance
                    dist[target, source] = new_distance
                    delta += 2 * (
                        np.int64(new_distance) - np.int64(old_distance)
                    )

        return delta, True


    @_njit(cache=True, nogil=True)
    def _numba_update_added_edge_cross_u16(dist, u_idx, v_idx):

        n = dist.shape[0]
        du = dist[:, u_idx].copy()
        dv = dist[:, v_idx].copy()
        side_a = np.empty(n, dtype=np.int32)
        side_b = np.empty(n, dtype=np.int32)
        count_a = 0
        count_b = 0

        for i in range(n):
            if np.int64(du[i]) + 1 < np.int64(dv[i]):
                side_a[count_a] = i
                count_a += 1
            elif np.int64(dv[i]) + 1 < np.int64(du[i]):
                side_b[count_b] = i
                count_b += 1

        delta = np.int64(0)
        for ai in range(count_a):
            source = side_a[ai]
            prefix = np.int64(du[source]) + 1
            for bi in range(count_b):
                target = side_b[bi]
                old_distance = dist[source, target]
                candidate = prefix + np.int64(dv[target])
                if candidate < old_distance:
                    dist[source, target] = candidate
                    dist[target, source] = candidate
                    delta += 2 * (
                        candidate - np.int64(old_distance)
                    )
        return delta


    @_njit(cache=True, nogil=True)
    def _numba_update_added_edge_u16(dist, u_idx, v_idx):

        n = dist.shape[0]
        du = dist[:, u_idx].copy()
        dv = dist[:, v_idx].copy()
        delta = np.int64(0)

        for i in range(n):
            via_u_prefix = np.int64(du[i]) + 1
            via_v_prefix = np.int64(dv[i]) + 1
            for j in range(n):
                old_distance = dist[i, j]
                best = np.int64(old_distance)
                candidate_uv = via_u_prefix + np.int64(dv[j])
                if candidate_uv < best:
                    best = candidate_uv
                candidate_vu = via_v_prefix + np.int64(du[j])
                if candidate_vu < best:
                    best = candidate_vu
                if best != old_distance:
                    dist[i, j] = best
                    delta += best - np.int64(old_distance)
        return delta


def _warm_numba_path_kernels() -> None:

    if not _NUMBA_AVAILABLE:
        return
    edge_u = np.asarray([0], dtype=np.int32)
    edge_v = np.asarray([1], dtype=np.int32)
    indptr, indices = _numba_build_csr_from_edges_u16(edge_u, edge_v, 2)
    dist = np.asarray([[0, 1], [1, 0]], dtype=np.uint16)
    sources = np.asarray([0], dtype=np.int32)
    _numba_bfs_rows_inplace_u16(dist.copy(), indptr, indices, sources, 65535)
    _numba_bfs_cross_update_u16(
        dist.copy(), indptr, indices, sources, np.asarray([1], dtype=np.int32), 65535
    )
    _numba_update_added_edge_cross_u16(dist.copy(), 0, 1)
    _numba_update_added_edge_u16(dist.copy(), 0, 1)


                                                                              
                                 
                                                                              


@dataclass(frozen=True)
class RewiringStats:


    attempted: int
    successful: int

    @property
    def success_rate(self) -> float:
        return (
            float(self.successful) / float(self.attempted)
            if self.attempted > 0
            else float("nan")
        )


                                                                              
      
                                                                              


METRIC_FILE_MAP: Dict[str, str] = {
    "coop_ratio": "cooperation_ratio.csv",
    "avg_degree": "average_degree.csv",
    "num_nodes": "num_nodes.csv",
    "triangle_count": "triangle_count.csv",
    "global_clustering": "global_clustering_coefficient.csv",
    "local_clustering": "average_local_clustering_coefficient.csv",
    "triangle_participation": "triangle_participation.csv",
    "avg_path_length": "average_path_length.csv",
    "avg_triangles_per_node": "average_triangles_per_node.csv",
}
SUMMARY_METRICS: List[str] = list(METRIC_FILE_MAP.keys())


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _merge_runs_timeseries(
    timeseries_per_run: Sequence[Sequence[float]],
) -> pd.DataFrame:

    if not timeseries_per_run:
        return pd.DataFrame({"t": [], "average": []})

    max_length = max(len(series) for series in timeseries_per_run)
    data: Dict[str, Any] = {"t": np.arange(max_length, dtype=int)}
    run_columns: List[str] = []

    for run_idx, series in enumerate(timeseries_per_run):
        column = f"run{run_idx}"
        values = np.full(max_length, np.nan, dtype=float)
        values[: len(series)] = np.asarray(series, dtype=float)
        data[column] = values
        run_columns.append(column)

    result = pd.DataFrame(data)
    result["average"] = result[run_columns].mean(axis=1, skipna=True)
    return result


def _export_macro_model_details(
    all_runs_series: Dict[str, List[List[float]]],
    out_dir: str,
) -> Dict[str, str]:

    model_dir = os.path.join(out_dir, "macro", "model_details")
    _ensure_dir(model_dir)

    output_paths: Dict[str, str] = {}
    for key, filename in METRIC_FILE_MAP.items():
        runs = all_runs_series.get(key, [])
        if not runs:
            continue
        output_path = os.path.join(model_dir, filename)
        _merge_runs_timeseries(runs).to_csv(output_path, index=False)
        output_paths[key] = output_path

    return output_paths


def _export_degree_distributions(
    results: Sequence[Optional[Dict[str, Any]]],
    out_dir: str,
    degree_snapshot_ts: Optional[Sequence[int]],
) -> Optional[str]:


    snapshot_ts = sorted(set(int(t) for t in (degree_snapshot_ts or [])))
    if not snapshot_ts:
        return None

                                                       
    degree_root = os.path.join(out_dir, "degree_distribution")
    _ensure_dir(degree_root)

                              
    for filename in os.listdir(degree_root):
        if filename.startswith("degree_distribution_t=") and filename.endswith(".csv"):
            os.remove(os.path.join(degree_root, filename))

    for t in snapshot_ts:
        all_degrees: Set[int] = set()
        for result in results:
            if result is None:
                continue
            counts = result.get("degree_distributions", {}).get(int(t), {})
            all_degrees.update(int(k) for k in counts.keys())

                              
        if not all_degrees:
            continue

        degrees = sorted(all_degrees)
        data: Dict[str, Any] = {"degree": degrees}
        count_columns: List[str] = []
        probability_columns: List[str] = []

        for run_idx, result in enumerate(results):
            count_column = f"run{run_idx}_count"
            probability_column = f"run{run_idx}_probability"
            count_columns.append(count_column)
            probability_columns.append(probability_column)

            counts = (
                {}
                if result is None
                else result.get("degree_distributions", {}).get(int(t), {})
            )
            total_nodes = int(sum(int(v) for v in counts.values()))
            count_values = [float(counts.get(int(k), 0)) for k in degrees]
            probability_values = (
                [value / float(total_nodes) for value in count_values]
                if total_nodes > 0
                else [float("nan")] * len(degrees)
            )

            data[count_column] = count_values
            data[probability_column] = probability_values

        frame = pd.DataFrame(data)
        frame["average_count"] = frame[count_columns].mean(axis=1, skipna=True)
        frame["average_probability"] = frame[probability_columns].mean(
            axis=1, skipna=True
        )
        ordered_columns = (
            ["degree"]
            + count_columns
            + ["average_count"]
            + probability_columns
            + ["average_probability"]
        )
        frame[ordered_columns].to_csv(
            os.path.join(degree_root, f"degree_distribution_t={int(t)}.csv"),
            index=False,
        )

    return degree_root

                                                                              
        
                                                                              


def _read_adjacency_safely(adj_path: str) -> pd.DataFrame:

    if not os.path.isfile(adj_path):
        raise FileNotFoundError(f"Initial adjacency matrix not found: {adj_path}")

    adjacency = pd.read_csv(adj_path, header=0)
    try:
        adjacency.columns = [int(column) for column in adjacency.columns]
        if adjacency.shape[0] != adjacency.shape[1]:
            raise ValueError
        adjacency.index = adjacency.columns
    except (TypeError, ValueError):
        adjacency = pd.read_csv(adj_path, index_col=0)
        try:
            adjacency.index = adjacency.index.astype(int)
            adjacency.columns = adjacency.columns.astype(int)
        except (TypeError, ValueError):
            pass
        adjacency = adjacency.loc[adjacency.index, adjacency.index]

    values = adjacency.to_numpy(copy=True)
    np.fill_diagonal(values, 0)
    values = ((values + values.T) > 0).astype(int)
    return pd.DataFrame(values, index=adjacency.index, columns=adjacency.columns)


def _read_initial_strategies(
    strat_path: str,
    graph: nx.Graph,
) -> Dict[int, int]:

    if not os.path.isfile(strat_path):
        raise FileNotFoundError(f"Initial strategy file not found: {strat_path}")

    table = pd.read_csv(strat_path)
    required = {"node", "strategy"}
    if not required.issubset(table.columns):
        raise ValueError(f"Strategy file is missing required columns {sorted(required)}: {strat_path}")

    raw = {
        int(node): int(strategy)
        for node, strategy in zip(table["node"], table["strategy"])
    }
    illegal = sorted({value for value in raw.values() if value not in (0, 1)})
    if illegal:
        raise ValueError(f"Strategies must be 0 or 1; invalid values: {illegal}")

    return {int(node): int(raw.get(int(node), 0)) for node in graph.nodes()}


                                                                              
                           
                                                                              


def public_goods_game_fast(
    graph: nx.Graph,
    strategies: Dict[int, int],
    r: float,
    c: float,
    _cached_nodes: Optional[Sequence[int]] = None,
    _edge_count: Optional[int] = None,
) -> Dict[int, float]:


    nodes = (
        list(graph.nodes())
        if _cached_nodes is None
        else _cached_nodes
    )
    if not nodes:
        return {}

    n = len(nodes)
    min_id, max_id = min(nodes), max(nodes)
    contiguous = min_id == 0 and max_id == n - 1 and n == max_id + 1

    if contiguous:
        size = max_id + 1
        strategy_array = np.zeros(size, dtype=np.float64)
        for node in nodes:
            strategy_array[int(node)] = int(strategies.get(int(node), 0))

        degrees = np.zeros(size, dtype=np.int32)
        neighbor_cooperators = np.zeros(size, dtype=np.float64)
        neighbor_shares = np.zeros(size, dtype=np.float64)
        edge_count = (
            int(graph.number_of_edges())
            if _edge_count is None
            else int(_edge_count)
        )

        if edge_count > 0:
            flat_edges = np.fromiter(
                (endpoint for edge in graph.edges() for endpoint in edge),
                dtype=np.int64,
                count=2 * edge_count,
            )
            left = flat_edges[0::2]
            right = flat_edges[1::2]
            np.add.at(degrees, left, 1)
            np.add.at(degrees, right, 1)
            np.add.at(neighbor_cooperators, left, strategy_array[right])
            np.add.at(neighbor_cooperators, right, strategy_array[left])

        group_sizes = degrees + 1
        group_cooperators = strategy_array + neighbor_cooperators
        group_shares = (r * c) * group_cooperators / np.maximum(group_sizes, 1)

        if edge_count > 0:
            np.add.at(neighbor_shares, left, group_shares[right])
            np.add.at(neighbor_shares, right, group_shares[left])

        payoffs = group_shares + neighbor_shares - c * group_sizes * strategy_array
        return {int(node): float(payoffs[int(node)]) for node in nodes}

    node_to_index = {node: index for index, node in enumerate(nodes)}
    strategy_array = np.zeros(n, dtype=np.float64)
    for node in nodes:
        strategy_array[node_to_index[node]] = int(strategies.get(int(node), 0))

    degrees = np.zeros(n, dtype=np.int32)
    neighbor_cooperators = np.zeros(n, dtype=np.float64)
    neighbor_shares = np.zeros(n, dtype=np.float64)
    edge_count = (
        int(graph.number_of_edges())
        if _edge_count is None
        else int(_edge_count)
    )

    if edge_count > 0:
        indexed_edges = np.asarray(
            [(node_to_index[u], node_to_index[v]) for u, v in graph.edges()],
            dtype=np.int64,
        )
        left = indexed_edges[:, 0]
        right = indexed_edges[:, 1]
        np.add.at(degrees, left, 1)
        np.add.at(degrees, right, 1)
        np.add.at(neighbor_cooperators, left, strategy_array[right])
        np.add.at(neighbor_cooperators, right, strategy_array[left])

    group_sizes = degrees + 1
    group_cooperators = strategy_array + neighbor_cooperators
    group_shares = (r * c) * group_cooperators / np.maximum(group_sizes, 1)

    if edge_count > 0:
        np.add.at(neighbor_shares, left, group_shares[right])
        np.add.at(neighbor_shares, right, group_shares[left])

    payoffs = group_shares + neighbor_shares - c * group_sizes * strategy_array
    return {
        int(node): float(payoffs[node_to_index[node]])
        for node in nodes
    }


def fermi_update_independent(
    graph: nx.Graph,
    strategies: Dict[int, int],
    payoffs: Dict[int, float],
    kappa: float,
    mu: float,
    rng: random.Random,
) -> Dict[int, int]:

    if not 0.0 <= mu <= 1.0:
        raise ValueError(f"mu must be in [0, 1]; got {mu}")
    if kappa <= 0.0:
        raise ValueError(f"kappa must be > 0; got {kappa}")
    if mu == 0.0:
        return dict(strategies)

    next_strategies = dict(strategies)
    for raw_i in graph.nodes():
        i = int(raw_i)
        if rng.random() >= mu:
            continue
        neighbors = [int(node) for node in graph.neighbors(i)]
        if not neighbors:
            continue

        j = int(rng.choice(neighbors))
        x = (float(payoffs.get(i, 0.0)) - float(payoffs.get(j, 0.0))) / kappa
        if x >= 0.0:
            exp_neg_x = math.exp(-x) if x < 745.0 else 0.0
            imitation_probability = exp_neg_x / (1.0 + exp_neg_x)
        else:
            exp_x = math.exp(x) if x > -745.0 else 0.0
            imitation_probability = 1.0 / (1.0 + exp_x)

        if rng.random() < imitation_probability:
            next_strategies[i] = int(strategies.get(j, 0))

    return next_strategies


def update_reputation(
    reputation: Dict[int, float],
    next_strategies: Dict[int, int],
    beta: float,
    alpha: float,
) -> Dict[int, float]:

    return {
        int(node): (
            beta * float(value)
            + alpha * (2 * int(next_strategies.get(int(node), 0)) - 1)
        )
        for node, value in reputation.items()
    }


def _update_reputation_inplace(
    reputation: Dict[int, float],
    next_strategies: Dict[int, int],
    beta: float,
    alpha: float,
) -> Dict[int, float]:

    for node in reputation:
        reputation[node] = (
            beta * float(reputation[node])
            + alpha * (2 * int(next_strategies.get(int(node), 0)) - 1)
        )
    return reputation


def compute_cooperation_ratio(
    graph: nx.Graph,
    strategies: Dict[int, int],
) -> float:
    n = graph.number_of_nodes()
    if n == 0:
        return float("nan")
    return float(
        sum(int(strategies.get(int(node), 0)) for node in graph.nodes()) / n
    )


                                                                              
                              
                                                                              


def compute_average_degree(graph: nx.Graph) -> float:

    node_count = int(graph.number_of_nodes())
    if node_count == 0:
        return float("nan")
    return float(2.0 * graph.number_of_edges() / float(node_count))


def compute_triangle_structure_metrics(graph: nx.Graph) -> Dict[str, float]:


    node_count = int(graph.number_of_nodes())
    if node_count == 0:
        return {
            "triangle_count": 0.0,
            "global_clustering": 0.0,
            "local_clustering": 0.0,
            "triangle_participation": 0.0,
            "avg_triangles_per_node": 0.0,
        }

    triangles_per_node = nx.triangles(graph)
    sum_ti = int(sum(int(value) for value in triangles_per_node.values()))
    triangle_count = float(sum_ti / 3.0)

    connected_triples = 0
    local_sum = 0.0
    participating_nodes = 0
    for node, degree in graph.degree():
        k_i = int(degree)
        t_i = int(triangles_per_node.get(node, 0))
        connected_triples += k_i * (k_i - 1) // 2
        if k_i >= 2:
            local_sum += 2.0 * t_i / float(k_i * (k_i - 1))
        if t_i > 0:
            participating_nodes += 1

    return {
        "triangle_count": triangle_count,
        "global_clustering": (
            float(3.0 * triangle_count / float(connected_triples))
            if connected_triples > 0
            else 0.0
        ),
        "local_clustering": float(local_sum / float(node_count)),
        "triangle_participation": float(participating_nodes / float(node_count)),
        "avg_triangles_per_node": float(sum_ti / float(node_count)),
    }


def compute_average_path_length(graph: nx.Graph) -> float:

    node_count = int(graph.number_of_nodes())
    if node_count <= 1:
        return 0.0
    if not nx.is_connected(graph):
        return float("nan")
    return float(nx.average_shortest_path_length(graph))


def degree_count_dict(graph: nx.Graph) -> Dict[int, int]:

    return dict(Counter(int(degree) for _, degree in graph.degree()))


class _RewiringStructureStats:


    def __init__(
        self,
        graph: nx.Graph,
        path_block_size: int = 64,
        path_bfs_batch_size: int = 256,
        initial_dist: Optional[np.ndarray] = None,
    ) -> None:
        self.nodes: List[int] = [int(node) for node in graph.nodes()]
        self.n = len(self.nodes)
        self.node_to_idx: Dict[int, int] = {
            node: idx for idx, node in enumerate(self.nodes)
        }
        self.path_block_size = max(32, int(path_block_size))
        self.path_bfs_batch_size = max(1, int(path_bfs_batch_size))

        self.degree = np.zeros(self.n, dtype=np.int32)
        self.triangles = np.zeros(self.n, dtype=np.int64)
        self.local_coeff = np.zeros(self.n, dtype=np.float64)

        triangles_per_node = nx.triangles(graph) if self.n > 0 else {}
        self.sum_ti = 0
        self.connected_triples = 0
        self.participating_nodes = 0
        self.local_sum = 0.0

        for node, degree in graph.degree():
            idx = self.node_to_idx[int(node)]
            k_i = int(degree)
            t_i = int(triangles_per_node.get(node, 0))
            c_i = self._local_clustering_value(k_i, t_i)

            self.degree[idx] = k_i
            self.triangles[idx] = t_i
            self.local_coeff[idx] = c_i
            self.sum_ti += t_i
            self.connected_triples += k_i * (k_i - 1) // 2
            self.local_sum += c_i
            if t_i > 0:
                self.participating_nodes += 1

        if self.n < np.iinfo(np.uint16).max:
            self.dist_dtype = np.uint16
            self.calc_dtype = np.uint32
            self.INF = int(np.iinfo(np.uint16).max)
        else:
            self.dist_dtype = np.uint32
            self.calc_dtype = np.uint64
            self.INF = int(np.iinfo(np.uint32).max)

                                                      
                                                         
        self._safe_native_add = (
            self.n <= 1
            or (2 * (self.n - 1) + 1) < self.INF
        )

        self.dist = np.full((self.n, self.n), self.INF, dtype=self.dist_dtype)
        self.ordered_distance_sum = 0
        if self.n > 0:
            if initial_dist is None:
                self._initialize_exact_distances(graph)
            else:
                cached = np.asarray(initial_dist)
                if cached.shape != (self.n, self.n):
                    raise ValueError(
                        "Cached initial distance matrix has an invalid shape: "
                        f"expected {(self.n, self.n)}, got {cached.shape}"
                    )
                if np.issubdtype(cached.dtype, np.floating) and np.isinf(cached).any():
                    raise RuntimeError("Cached initial distance matrix contains unreachable nodes.")
                self.dist[:, :] = cached.astype(self.dist_dtype, copy=False)
                self.ordered_distance_sum = int(
                    np.sum(self.dist, dtype=np.uint64)
                )

        self._pending_removed_common: Optional[List[int]] = None
        self._pending_affected_sources: Optional[np.ndarray] = None
        self._pending_affected_side_a: Optional[np.ndarray] = None
        self._pending_affected_side_b: Optional[np.ndarray] = None
        self._pending_added_common: Optional[List[int]] = None
        self._pending_removed_edge_slot: Optional[int] = None
        self._cached_metrics: Optional[Dict[str, float]] = None

                                            
                                                 
                                                              
        self._numba_path_enabled = bool(
            _NUMBA_AVAILABLE and self.dist_dtype == np.dtype(np.uint16)
        )
        self._edge_u_idx: Optional[np.ndarray] = None
        self._edge_v_idx: Optional[np.ndarray] = None
        self._edge_slot: Dict[Tuple[int, int], int] = {}
        if self._numba_path_enabled:
            edge_count = int(graph.number_of_edges())
            self._edge_u_idx = np.empty(edge_count, dtype=np.int32)
            self._edge_v_idx = np.empty(edge_count, dtype=np.int32)
            for slot, (raw_u, raw_v) in enumerate(graph.edges()):
                u = int(raw_u)
                v = int(raw_v)
                self._edge_u_idx[slot] = self.node_to_idx[u]
                self._edge_v_idx[slot] = self.node_to_idx[v]
                self._edge_slot[_canonical_edge(u, v)] = int(slot)

    @staticmethod
    def _local_clustering_value(degree: int, triangles: int) -> float:
        if degree < 2:
            return 0.0
        return 2.0 * float(triangles) / float(degree * (degree - 1))

    def _graph_to_csr(self, graph: nx.Graph):

        return nx.to_scipy_sparse_array(
            graph,
            nodelist=self.nodes,
            dtype=np.bool_,
            format="csr",
        )

    def _scipy_batched_bfs_rows(
        self,
        adjacency,
        source_indices: np.ndarray,
    ) -> np.ndarray:


        sources = np.asarray(source_indices, dtype=np.int32)
        k = int(sources.size)
        if k == 0:
            return np.empty((0, self.n), dtype=self.dist_dtype)

                                                    
        frontier = np.zeros((self.n, k), dtype=np.bool_)
        columns = np.arange(k, dtype=np.int32)
        frontier[sources, columns] = True
        visited = frontier.copy()

        distances_t = np.full(
            (self.n, k),
            self.INF,
            dtype=self.dist_dtype,
        )
        distances_t[sources, columns] = 0

        depth = 0
        while True:
            next_frontier = np.asarray(adjacency @ frontier, dtype=np.bool_)
                           
            next_frontier &= ~visited
            if not np.any(next_frontier):
                break

            depth += 1
            distances_t[next_frontier] = depth
            visited |= next_frontier
            frontier = next_frontier

        if not np.all(visited):
            raise RuntimeError("The network is disconnected; exact average path length cannot be maintained.")

                                              
        return distances_t.T

    def _initialize_exact_distances(self, graph: nx.Graph) -> None:

        if _scipy_sparse is not None:
            adjacency = self._graph_to_csr(graph)
            for start in range(0, self.n, self.path_bfs_batch_size):
                end = min(self.n, start + self.path_bfs_batch_size)
                indices = np.arange(start, end, dtype=np.int32)
                block = self._scipy_batched_bfs_rows(adjacency, indices)
                self.dist[start:end, :] = block
                self.ordered_distance_sum += int(
                    np.sum(block, dtype=np.uint64)
                )
            return

                                            
        for source, lengths in nx.all_pairs_shortest_path_length(graph):
            source_idx = self.node_to_idx[int(source)]
            row_sum = 0
            for target, distance in lengths.items():
                target_idx = self.node_to_idx[int(target)]
                self.dist[source_idx, target_idx] = int(distance)
                if source_idx != target_idx:
                    row_sum += int(distance)
            self.ordered_distance_sum += row_sum

    def _set_node_state(self, idx: int, new_degree: int, new_triangles: int) -> None:
        old_degree = int(self.degree[idx])
        old_triangles = int(self.triangles[idx])
        old_local = float(self.local_coeff[idx])
        new_local = self._local_clustering_value(new_degree, new_triangles)

        self.connected_triples += (
            new_degree * (new_degree - 1) // 2
            - old_degree * (old_degree - 1) // 2
        )
        self.local_sum += new_local - old_local

        if old_triangles == 0 and new_triangles > 0:
            self.participating_nodes += 1
        elif old_triangles > 0 and new_triangles == 0:
            self.participating_nodes -= 1

        self.degree[idx] = int(new_degree)
        self.triangles[idx] = int(new_triangles)
        self.local_coeff[idx] = float(new_local)

    def _distance_column(self, idx: int) -> np.ndarray:

        column = self.dist[:, idx]
        if self._safe_native_add:
            return column
        return column.astype(self.calc_dtype, copy=False)

    def _predecessor_count(
        self,
        graph: nx.Graph,
        endpoint: int,
        endpoint_distances: np.ndarray,
    ) -> np.ndarray:

        neighbor_indices = np.fromiter(
            (
                self.node_to_idx[int(neighbor)]
                for neighbor in graph._adj[int(endpoint)]
            ),
            dtype=np.int32,
            count=len(graph._adj[int(endpoint)]),
        )
        if neighbor_indices.size == 0:
            return np.zeros(self.n, dtype=np.int16)

        neighbor_distances = self.dist[:, neighbor_indices]
        if not self._safe_native_add:
            neighbor_distances = neighbor_distances.astype(
                self.calc_dtype,
                copy=False,
            )
        return np.count_nonzero(
            neighbor_distances + 1 == endpoint_distances[:, None],
            axis=1,
        )

    def _affected_source_sides_for_edge_deletion(
        self,
        graph: nx.Graph,
        u: int,
        v: int,
    ) -> Tuple[np.ndarray, np.ndarray]:


        if self.n == 0:
            empty = np.empty(0, dtype=np.int32)
            return empty, empty

        u_idx = self.node_to_idx[int(u)]
        v_idx = self.node_to_idx[int(v)]
        du = self._distance_column(u_idx)
        dv = self._distance_column(v_idx)

        mask_v_farther = du + 1 == dv
        if np.any(mask_v_farther):
            predecessor_count_v = self._predecessor_count(graph, v, dv)
            side_a = np.flatnonzero(
                mask_v_farther & (predecessor_count_v == 1)
            ).astype(np.int32, copy=False)
        else:
            side_a = np.empty(0, dtype=np.int32)

        mask_u_farther = dv + 1 == du
        if np.any(mask_u_farther):
            predecessor_count_u = self._predecessor_count(graph, u, du)
            side_b = np.flatnonzero(
                mask_u_farther & (predecessor_count_u == 1)
            ).astype(np.int32, copy=False)
        else:
            side_b = np.empty(0, dtype=np.int32)

        return side_a, side_b

    def _affected_sources_for_edge_deletion(
        self,
        graph: nx.Graph,
        u: int,
        v: int,
    ) -> np.ndarray:

        side_a, side_b = self._affected_source_sides_for_edge_deletion(
            graph, u, v
        )
        if side_a.size == 0:
            return side_b
        if side_b.size == 0:
            return side_a
        return np.concatenate((side_a, side_b)).astype(np.int32, copy=False)

    def before_edge_removal(self, graph: nx.Graph, u: int, v: int) -> None:

                                
        adj_u = graph._adj[int(u)]
        adj_v = graph._adj[int(v)]
        if len(adj_u) <= len(adj_v):
            common = [int(x) for x in adj_u if x in adj_v]
        else:
            common = [int(x) for x in adj_v if x in adj_u]
        self._pending_removed_common = sorted(common)
        side_a, side_b = self._affected_source_sides_for_edge_deletion(
            graph, u, v
        )
        self._pending_affected_side_a = side_a
        self._pending_affected_side_b = side_b
        if self._numba_path_enabled:
                                                  
            self._pending_affected_sources = None
        elif side_a.size == 0:
            self._pending_affected_sources = side_b
        elif side_b.size == 0:
            self._pending_affected_sources = side_a
        else:
            self._pending_affected_sources = np.concatenate(
                (side_a, side_b)
            ).astype(np.int32, copy=False)

        if self._numba_path_enabled:
            key = _canonical_edge(int(u), int(v))
            slot = self._edge_slot.pop(key, None)
            if slot is None:
                raise RuntimeError(f"Edge cache does not contain the edge to remove: {key}.")
            self._pending_removed_edge_slot = int(slot)
            self._edge_u_idx[slot] = -1
            self._edge_v_idx[slot] = -1

    def _recompute_affected_rows_numba(self) -> None:

        side_a = self._pending_affected_side_a
        side_b = self._pending_affected_side_b
        if side_a is None or side_b is None:
            return
        if side_a.size == 0 or side_b.size == 0:
            return

        if side_a.size <= side_b.size:
            sources = side_a
            targets = side_b
        else:
            sources = side_b
            targets = side_a

        indptr, indices = _numba_build_csr_from_edges_u16(
            self._edge_u_idx,
            self._edge_v_idx,
            self.n,
        )
        delta, connected = _numba_bfs_cross_update_u16(
            self.dist,
            indptr,
            indices,
            np.asarray(sources, dtype=np.int32),
            np.asarray(targets, dtype=np.int32),
            self.INF,
        )
        if not connected:
            raise RuntimeError(
                "The network became disconnected after removing a non-bridge edge."
            )
        self.ordered_distance_sum += int(delta)

    def _recompute_affected_rows_scipy(
        self,
        graph: nx.Graph,
        affected: np.ndarray,
    ) -> None:

        adjacency = self._graph_to_csr(graph)
        for start in range(0, int(affected.size), self.path_bfs_batch_size):
            batch = affected[start : start + self.path_bfs_batch_size]
            old_total = int(
                np.sum(self.dist[batch, :], dtype=np.uint64)
            )
            new_rows = self._scipy_batched_bfs_rows(adjacency, batch)
            new_total = int(np.sum(new_rows, dtype=np.uint64))
            self.dist[batch, :] = new_rows
            self.ordered_distance_sum += int(new_total - old_total)

    def _recompute_affected_rows_networkx(
        self,
        graph: nx.Graph,
        affected: np.ndarray,
    ) -> None:

        for source_idx_raw in affected.tolist():
            source_idx = int(source_idx_raw)
            old_sum = int(
                np.sum(self.dist[source_idx, :], dtype=np.uint64)
            )
            source = self.nodes[source_idx]
            lengths = nx.single_source_shortest_path_length(graph, source)
            if len(lengths) != self.n:
                raise RuntimeError(
                    "The network became disconnected after removing a non-bridge edge."
                )
            row = np.full(self.n, self.INF, dtype=self.dist_dtype)
            for target, distance in lengths.items():
                row[self.node_to_idx[int(target)]] = int(distance)
            new_sum = int(np.sum(row, dtype=np.uint64))
            self.dist[source_idx, :] = row
            self.ordered_distance_sum += int(new_sum - old_sum)

    def after_edge_removal(self, graph: nx.Graph, u: int, v: int) -> None:

        common = self._pending_removed_common or []
        destroyed = len(common)

        u_idx = self.node_to_idx[int(u)]
        v_idx = self.node_to_idx[int(v)]
        self._set_node_state(
            u_idx,
            int(self.degree[u_idx]) - 1,
            int(self.triangles[u_idx]) - destroyed,
        )
        self._set_node_state(
            v_idx,
            int(self.degree[v_idx]) - 1,
            int(self.triangles[v_idx]) - destroyed,
        )
        for node in common:
            idx = self.node_to_idx[int(node)]
            self._set_node_state(
                idx,
                int(self.degree[idx]),
                int(self.triangles[idx]) - 1,
            )
        self.sum_ti -= 3 * destroyed

        if self._numba_path_enabled:
            self._recompute_affected_rows_numba()
        else:
            affected = self._pending_affected_sources
            if affected is not None and affected.size > 0:
                if _scipy_sparse is not None:
                    self._recompute_affected_rows_scipy(graph, affected)
                else:
                    self._recompute_affected_rows_networkx(graph, affected)

        self._pending_removed_common = None
        self._pending_affected_sources = None
        self._pending_affected_side_a = None
        self._pending_affected_side_b = None
        self._cached_metrics = None

    def before_edge_addition(self, graph: nx.Graph, u: int, v: int) -> None:

        adj_u = graph._adj[int(u)]
        adj_v = graph._adj[int(v)]
        if len(adj_u) <= len(adj_v):
            common = [int(x) for x in adj_u if x in adj_v]
        else:
            common = [int(x) for x in adj_v if x in adj_u]
        self._pending_added_common = sorted(common)

    def _update_distances_for_added_edge(self, u: int, v: int) -> None:

        if self.n <= 1:
            return

        u_idx = self.node_to_idx[int(u)]
        v_idx = self.node_to_idx[int(v)]

        if self._numba_path_enabled:
            delta = _numba_update_added_edge_cross_u16(
                self.dist, u_idx, v_idx
            )
            self.ordered_distance_sum += int(delta)
            return

        if self._safe_native_add:
                                                     
                                          
            du = self.dist[:, u_idx].copy()
            dv = self.dist[:, v_idx].copy()
            delta = 0
            for row_start in range(0, self.n, self.path_block_size):
                row_end = min(self.n, row_start + self.path_block_size)
                old_block = self.dist[row_start:row_end, :]
                old_sum = int(np.sum(old_block, dtype=np.uint64))

                candidate_uv = (
                    du[row_start:row_end, None] + 1 + dv[None, :]
                )
                candidate_vu = (
                    dv[row_start:row_end, None] + 1 + du[None, :]
                )
                np.minimum(candidate_uv, candidate_vu, out=candidate_uv)
                np.minimum(old_block, candidate_uv, out=candidate_uv)

                new_sum = int(np.sum(candidate_uv, dtype=np.uint64))
                delta += new_sum - old_sum
                old_block[:, :] = candidate_uv

            self.ordered_distance_sum += int(delta)
            return

                                      
        du = self.dist[:, u_idx].astype(self.calc_dtype, copy=True)
        dv = self.dist[:, v_idx].astype(self.calc_dtype, copy=True)
        delta = 0
        for row_start in range(0, self.n, self.path_block_size):
            row_end = min(self.n, row_start + self.path_block_size)
            old_block = self.dist[row_start:row_end, :].astype(
                self.calc_dtype, copy=True
            )
            old_sum = int(np.sum(old_block, dtype=np.uint64))
            candidate_uv = du[row_start:row_end, None] + 1 + dv[None, :]
            candidate_vu = dv[row_start:row_end, None] + 1 + du[None, :]
            np.minimum(candidate_uv, candidate_vu, out=candidate_uv)
            np.minimum(old_block, candidate_uv, out=candidate_uv)
            new_sum = int(np.sum(candidate_uv, dtype=np.uint64))
            delta += new_sum - old_sum
            self.dist[row_start:row_end, :] = candidate_uv.astype(
                self.dist_dtype,
                copy=False,
            )
        self.ordered_distance_sum += int(delta)

    def after_edge_addition(self, graph: nx.Graph, u: int, v: int) -> None:

        common = self._pending_added_common or []
        created = len(common)

        u_idx = self.node_to_idx[int(u)]
        v_idx = self.node_to_idx[int(v)]
        self._set_node_state(
            u_idx,
            int(self.degree[u_idx]) + 1,
            int(self.triangles[u_idx]) + created,
        )
        self._set_node_state(
            v_idx,
            int(self.degree[v_idx]) + 1,
            int(self.triangles[v_idx]) + created,
        )
        for node in common:
            idx = self.node_to_idx[int(node)]
            self._set_node_state(
                idx,
                int(self.degree[idx]),
                int(self.triangles[idx]) + 1,
            )
        self.sum_ti += 3 * created

        self._update_distances_for_added_edge(u, v)

        if self._numba_path_enabled:
            slot = self._pending_removed_edge_slot
            if slot is None:
                raise RuntimeError("Edge cache is missing the slot reserved for replacement.")
            self._edge_u_idx[slot] = u_idx
            self._edge_v_idx[slot] = v_idx
            self._edge_slot[_canonical_edge(int(u), int(v))] = int(slot)
            self._pending_removed_edge_slot = None

        self._pending_added_common = None
        self._cached_metrics = None

    def rebuild(self, graph: nx.Graph) -> None:

        rebuilt = _RewiringStructureStats(
            graph,
            path_block_size=self.path_block_size,
            path_bfs_batch_size=self.path_bfs_batch_size,
        )
        self.__dict__.update(rebuilt.__dict__)

    def current_metrics(self) -> Dict[str, float]:
        if self._cached_metrics is not None:
            return self._cached_metrics

        if self.n <= 0:
            self._cached_metrics = {
                "triangle_count": 0.0,
                "global_clustering": 0.0,
                "local_clustering": 0.0,
                "triangle_participation": 0.0,
                "avg_path_length": 0.0,
                "avg_triangles_per_node": 0.0,
            }
            return self._cached_metrics

        triangle_count = float(self.sum_ti / 3.0)
        global_clustering = (
            3.0 * triangle_count / float(self.connected_triples)
            if self.connected_triples > 0
            else 0.0
        )
        local_clustering = float(self.local_sum / float(self.n))
        triangle_participation = float(
            self.participating_nodes / float(self.n)
        )
        avg_triangles_per_node = float(self.sum_ti / float(self.n))
        avg_path_length = (
            0.0
            if self.n <= 1
            else float(
                self.ordered_distance_sum / float(self.n * (self.n - 1))
            )
        )

        self._cached_metrics = {
            "triangle_count": triangle_count,
            "global_clustering": float(global_clustering),
            "local_clustering": local_clustering,
            "triangle_participation": triangle_participation,
            "avg_path_length": avg_path_length,
            "avg_triangles_per_node": avg_triangles_per_node,
        }
        return self._cached_metrics

                                                                              
                        
                                                                              


def _canonical_edge(u: int, v: int) -> Tuple[int, int]:
    return (u, v) if u <= v else (v, u)


def _second_order_non_neighbors(graph: nx.Graph, focal: int) -> Set[int]:

    adjacency = graph._adj
    direct_neighbors = set(adjacency[int(focal)])
    second_order: Set[int] = set()
    for neighbor in direct_neighbors:
        second_order.update(adjacency[int(neighbor)])
    second_order.discard(int(focal))
    second_order.difference_update(direct_neighbors)
    return {int(node) for node in second_order}


def _choose_random_tie(candidates: Iterable[int], rng: random.Random) -> int:
    values = sorted(int(value) for value in candidates)
    if not values:
        raise ValueError("Candidate set must not be empty.")
    return int(rng.choice(values))


def _edge_is_bridge_local(graph: nx.Graph, u: int, v: int) -> bool:


    u = int(u)
    v = int(v)
    adjacency = graph._adj

                                  
    if len(adjacency[u]) <= len(adjacency[v]):
        for node in adjacency[u]:
            if node != v and node in adjacency[v]:
                return False
    else:
        for node in adjacency[v]:
            if node != u and node in adjacency[u]:
                return False

    visited = {u}
    queue = deque([u])
    while queue:
        current = queue.popleft()
        for neighbor in adjacency[current]:
                               
            if (
                (current == u and neighbor == v)
                or (current == v and neighbor == u)
            ):
                continue
            if neighbor == v:
                return False
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append(neighbor)
    return True


def fu_rbps_rewire_one(
    graph: nx.Graph,
    reputation: Dict[int, float],
    p_order: float,
    rng: random.Random,
    _structure_stats: Optional[_RewiringStructureStats] = None,
    _cached_nodes: Optional[Sequence[int]] = None,
    _known_edge_count: Optional[int] = None,
) -> bool:


    if not 0.0 <= p_order <= 1.0:
        raise ValueError(f"p_order must be in [0, 1]; got {p_order}")
    if graph.number_of_nodes() < 3:
        return False
    if _known_edge_count is None:
        if graph.number_of_edges() == 0:
            return False
    elif int(_known_edge_count) <= 0:
        return False

    nodes: Sequence[int]
    if _cached_nodes is None:
        nodes = tuple(sorted(int(node) for node in graph.nodes()))
    else:
        nodes = _cached_nodes

    focal = int(rng.choice(nodes))
    neighbors = sorted(int(node) for node in graph._adj[focal])
    if len(neighbors) <= 1:
        return False

    minimum_reputation = min(
        float(reputation.get(node, 0.0)) for node in neighbors
    )
    lowest_neighbors = [
        node
        for node in neighbors
        if math.isclose(
            float(reputation.get(node, 0.0)),
            minimum_reputation,
            rel_tol=0.0,
            abs_tol=1e-12,
        )
    ]

                                               
                                                          
    removable_lowest = [
        node
        for node in lowest_neighbors
        if not _edge_is_bridge_local(graph, focal, node)
    ]
    if not removable_lowest:
        return False
    old_partner = int(rng.choice(removable_lowest))

                                               
    direct_neighbors = set(neighbors)
    if len(direct_neighbors) >= len(nodes) - 1:
        return False

                     
    ordered_candidates = _second_order_non_neighbors(graph, focal)
    use_ordering = rng.random() < p_order
    if use_ordering and ordered_candidates:
        maximum_reputation = max(
            float(reputation.get(node, 0.0)) for node in ordered_candidates
        )
        best_candidates = sorted(
            node
            for node in ordered_candidates
            if math.isclose(
                float(reputation.get(node, 0.0)),
                maximum_reputation,
                rel_tol=0.0,
                abs_tol=1e-12,
            )
        )
        new_partner = int(rng.choice(best_candidates))
    else:
                                 
                                                             
                             
        global_non_neighbors = [
            int(node)
            for node in nodes
            if int(node) != focal and int(node) not in direct_neighbors
        ]
        new_partner = int(rng.choice(global_non_neighbors))

    if new_partner == old_partner or graph.has_edge(focal, new_partner):
        return False

    if _structure_stats is not None:
        _structure_stats.before_edge_removal(graph, focal, old_partner)
    graph.remove_edge(focal, old_partner)
    if _structure_stats is not None:
        _structure_stats.after_edge_removal(graph, focal, old_partner)

    if _structure_stats is not None:
        _structure_stats.before_edge_addition(graph, focal, new_partner)
    graph.add_edge(focal, new_partner)
    if _structure_stats is not None:
        _structure_stats.after_edge_addition(graph, focal, new_partner)

                                              
                                                  
    return True


def _validate_common_parameters(
    *,
    T: int,
    rewire_prob: float,
    p_order: float,
    kappa: float,
    mu: float,
    beta: float,
    alpha: float,
) -> None:
    if int(T) != T or T < 0:
        raise ValueError(f"T must be a non-negative integer; got {T}")
    if not 0.0 <= rewire_prob <= 1.0:
        raise ValueError(
            f"rewire_prob must be in [0, 1]; got {rewire_prob}"
        )
    if not 0.0 <= p_order <= 1.0:
        raise ValueError(f"p_order must be in [0, 1]; got {p_order}")
    if kappa <= 0.0:
        raise ValueError(f"kappa must be > 0; got {kappa}")
    if not 0.0 <= mu <= 1.0:
        raise ValueError(f"mu must be in [0, 1]; got {mu}")
    if not 0.0 <= beta < 1.0:
        raise ValueError(f"beta must be in [0, 1); got {beta}")
    if alpha < 0.0:
        raise ValueError(f"alpha must be >= 0; got {alpha}")


def simulate_fu_rbps_pgg(
    *,
    T: int,
    rewire_prob: float,
    p_order: float,
    r: float,
    c: float,
    kappa: float,
    mu: float,
    beta: float,
    alpha: float,
    adj_path: str,
    strat_path: str,
    seed: Optional[int] = None,
    record_degree_distribution: bool = False,
    degree_snapshot_ts: Optional[Sequence[int]] = None,
    path_block_size: int = 64,
    path_bfs_batch_size: int = 256,
    validate_structure_every: int = 0,
    _initial_nodes: Optional[Sequence[int]] = None,
    _initial_edges: Optional[Sequence[Tuple[int, int]]] = None,
    _initial_strategies: Optional[Dict[int, int]] = None,
    _initial_dist_path: Optional[str] = None,
    **_ignored: Any,
) -> Dict[str, Any]:

    _validate_common_parameters(
        T=T,
        rewire_prob=rewire_prob,
        p_order=p_order,
        kappa=kappa,
        mu=mu,
        beta=beta,
        alpha=alpha,
    )

                                        
                                                             
    if (
        _initial_nodes is not None
        and _initial_edges is not None
        and _initial_strategies is not None
    ):
        graph = nx.Graph()
        graph.add_nodes_from(int(node) for node in _initial_nodes)
        graph.add_edges_from(
            (int(u), int(v)) for u, v in _initial_edges
        )
        strategies = {
            int(node): int(value)
            for node, value in _initial_strategies.items()
        }
    else:
        adjacency = _read_adjacency_safely(adj_path)
        graph = nx.from_pandas_adjacency(adjacency)
        graph.remove_edges_from(nx.selfloop_edges(graph))
        graph = nx.Graph(graph)
        if graph.number_of_nodes() > 0 and not nx.is_connected(graph):
            raise ValueError("Fu baseline requires a connected initial network.")
        strategies = _read_initial_strategies(strat_path, graph)

                                    
    base_seed = (
        int(seed)
        if seed is not None
        else random.SystemRandom().randrange(2**63)
    )
    structure_rng = random.Random(base_seed + 101)
    strategy_rng = random.Random(base_seed + 211)
    reputation_rng = np.random.default_rng(base_seed + 307)

    reputation_bound = (
        float(alpha / (1.0 - beta)) if alpha > 0.0 else 0.0
    )
    nodes = [int(node) for node in graph.nodes()]
    cached_node_order: Tuple[int, ...] = tuple(nodes)
    cached_sorted_nodes: Tuple[int, ...] = tuple(sorted(nodes))
    initial_reputation = reputation_rng.normal(0.0, 1.0, size=len(nodes))
    initial_reputation = np.clip(
        initial_reputation,
        -reputation_bound,
        reputation_bound,
    )
    reputation = {
        node: float(initial_reputation[index])
        for index, node in enumerate(nodes)
    }

    initial_n = int(graph.number_of_nodes())
    initial_edges = int(graph.number_of_edges())
    fixed_average_degree = compute_average_degree(graph)

    series: Dict[str, List[float]] = {key: [] for key in SUMMARY_METRICS}
    degree_snapshot_set = set(int(t) for t in (degree_snapshot_ts or []))
    degree_distributions: Dict[int, Dict[int, int]] = {}

                                  
                                                   
                                        
    initial_dist = None
    if _initial_dist_path:
        initial_dist = np.load(_initial_dist_path, mmap_mode="r")
    structure_stats = _RewiringStructureStats(
        graph,
        path_block_size=path_block_size,
        path_bfs_batch_size=path_bfs_batch_size,
        initial_dist=initial_dist,
    )
    if initial_dist is not None:
        del initial_dist

    attempted_rewirings = 0
    successful_rewirings = 0

    for t in range(int(T) + 1):
        if t >= 1 and structure_rng.random() < rewire_prob:
            attempted_rewirings += 1
            successful_rewirings += int(
                fu_rbps_rewire_one(
                    graph=graph,
                    reputation=reputation,
                    p_order=p_order,
                    rng=structure_rng,
                    _structure_stats=structure_stats,
                    _cached_nodes=cached_sorted_nodes,
                    _known_edge_count=initial_edges,
                )
            )

                                      
                                                               
                                           
        if int(validate_structure_every) > 0 and t % int(validate_structure_every) == 0:
            if graph.number_of_nodes() != initial_n:
                raise RuntimeError("The number of nodes changed unexpectedly.")
            if graph.number_of_edges() != initial_edges:
                raise RuntimeError("The number of edges changed unexpectedly.")
            if initial_n > 0 and not nx.is_connected(graph):
                raise RuntimeError("The network became disconnected unexpectedly.")

        structure = structure_stats.current_metrics()
        series["coop_ratio"].append(
            float(sum(strategies.values()) / float(initial_n))
            if initial_n > 0
            else float("nan")
        )
        series["avg_degree"].append(float(fixed_average_degree))
        series["num_nodes"].append(float(initial_n))
        series["triangle_count"].append(float(structure["triangle_count"]))
        series["global_clustering"].append(
            float(structure["global_clustering"])
        )
        series["local_clustering"].append(
            float(structure["local_clustering"])
        )
        series["triangle_participation"].append(
            float(structure["triangle_participation"])
        )
        series["avg_path_length"].append(
            float(structure["avg_path_length"])
        )
        series["avg_triangles_per_node"].append(
            float(structure["avg_triangles_per_node"])
        )

                                      
        if record_degree_distribution and t in degree_snapshot_set:
            degree_distributions[int(t)] = degree_count_dict(graph)

        if t >= int(T):
            break

        payoffs = public_goods_game_fast(
            graph,
            strategies,
            r=r,
            c=c,
            _cached_nodes=cached_node_order,
            _edge_count=initial_edges,
        )
        next_strategies = fermi_update_independent(
            graph=graph,
            strategies=strategies,
            payoffs=payoffs,
            kappa=kappa,
            mu=mu,
            rng=strategy_rng,
        )
        _update_reputation_inplace(
            reputation=reputation,
            next_strategies=next_strategies,
            beta=beta,
            alpha=alpha,
        )
        strategies = next_strategies

    return {
        "series": {key: list(values) for key, values in series.items()},
                                                
        "coop_ratio": list(series["coop_ratio"]),
        "degree_distributions": (
            dict(degree_distributions) if record_degree_distribution else {}
        ),
        "rewiring_stats": RewiringStats(
            attempted=attempted_rewirings,
            successful=successful_rewirings,
        ),
        "final_num_nodes": graph.number_of_nodes(),
        "final_num_edges": graph.number_of_edges(),
    }


def _one_fu_run(kwargs: Dict[str, Any]) -> Dict[str, Any]:
    return simulate_fu_rbps_pgg(**kwargs)


def monte_carlo_fu_rbps_pgg(
    *,
    num_runs: int,
    n_jobs: int,
    seed: Optional[int],
    out_dir: str,
    T: int,
    rewire_prob: float,
    p_order: float,
    r: float,
    c: float,
    kappa: float,
    mu: float,
    beta: float,
    alpha: float,
    adj_path: str,
    strat_path: str,
    record_degree_distribution: bool = False,
    degree_snapshot_ts: Optional[Sequence[int]] = None,
    path_block_size: int = 64,
    path_bfs_batch_size: int = 256,
    validate_structure_every: int = 0,
    **_ignored: Any,
) -> Dict[str, Any]:

    if int(num_runs) != num_runs or num_runs < 1:
        raise ValueError(f"num_runs must be a positive integer; got {num_runs}")

    _validate_common_parameters(
        T=T,
        rewire_prob=rewire_prob,
        p_order=p_order,
        kappa=kappa,
        mu=mu,
        beta=beta,
        alpha=alpha,
    )

    _ensure_dir(out_dir)

                                                                        
                         
                                                                        
                                         
                                          
                      
                                    
                                            
    adjacency = _read_adjacency_safely(adj_path)
    base_graph = nx.from_pandas_adjacency(adjacency)
    base_graph.remove_edges_from(nx.selfloop_edges(base_graph))
    base_graph = nx.Graph(base_graph)
    if base_graph.number_of_nodes() > 0 and not nx.is_connected(base_graph):
        raise ValueError("Fu baseline requires a connected initial network.")
    base_strategies = _read_initial_strategies(strat_path, base_graph)

    initial_nodes = tuple(int(node) for node in base_graph.nodes())
    initial_edges = tuple(
        (int(u), int(v)) for u, v in base_graph.edges()
    )
    initial_strategies = {
        int(node): int(base_strategies[int(node)])
        for node in initial_nodes
    }

    initial_stats = _RewiringStructureStats(
        base_graph,
        path_block_size=path_block_size,
        path_bfs_batch_size=path_bfs_batch_size,
    )
    cache_handle = tempfile.NamedTemporaryFile(
        prefix="fu_rbps_initial_dist_",
        suffix=".npy",
        dir=out_dir,
        delete=False,
    )
    initial_dist_path = cache_handle.name
    cache_handle.close()
    np.save(initial_dist_path, initial_stats.dist, allow_pickle=False)
    del initial_stats
    del adjacency

                                             
                                                 
    _warm_numba_path_kernels()

    tasks: List[Dict[str, Any]] = []
    for run_idx in range(int(num_runs)):
        run_seed = (
            None
            if seed is None
            else int(seed) + 7919 * int(run_idx)
        )
        tasks.append(
            dict(
                T=T,
                rewire_prob=rewire_prob,
                p_order=p_order,
                r=r,
                c=c,
                kappa=kappa,
                mu=mu,
                beta=beta,
                alpha=alpha,
                adj_path=adj_path,
                strat_path=strat_path,
                seed=run_seed,
                record_degree_distribution=record_degree_distribution,
                degree_snapshot_ts=degree_snapshot_ts,
                path_block_size=path_block_size,
                path_bfs_batch_size=path_bfs_batch_size,
                validate_structure_every=validate_structure_every,
                _initial_nodes=initial_nodes,
                _initial_edges=initial_edges,
                _initial_strategies=initial_strategies,
                _initial_dist_path=initial_dist_path,
            )
        )

    real_jobs = max(1, min(int(n_jobs or 1), int(num_runs)))
    ordered_results: List[Optional[Dict[str, Any]]]
    try:
        if real_jobs == 1:
            ordered_results = [
                simulate_fu_rbps_pgg(**task) for task in tasks
            ]
        else:
            ordered_results = [None] * int(num_runs)
            with ProcessPoolExecutor(max_workers=real_jobs) as executor:
                futures = {
                    executor.submit(_one_fu_run, task): index
                    for index, task in enumerate(tasks)
                }
                for future in as_completed(futures):
                    ordered_results[futures[future]] = future.result()
    finally:
        try:
            os.remove(initial_dist_path)
        except OSError:
            pass

    all_runs_series: Dict[str, List[List[float]]] = {
        key: [] for key in SUMMARY_METRICS
    }
    for result in ordered_results:
        if result is None:
            continue
        run_series = result["series"]
        for key in SUMMARY_METRICS:
            all_runs_series[key].append(list(run_series.get(key, [])))

    metric_paths = _export_macro_model_details(all_runs_series, out_dir)

    degree_distribution_dir: Optional[str] = None
    if record_degree_distribution:
        degree_distribution_dir = _export_degree_distributions(
            ordered_results,
            out_dir,
            degree_snapshot_ts,
        )

    total_attempted = sum(
        result["rewiring_stats"].attempted
        for result in ordered_results
        if result is not None
    )
    total_successful = sum(
        result["rewiring_stats"].successful
        for result in ordered_results
        if result is not None
    )
    success_rate = (
        float(total_successful) / float(total_attempted)
        if total_attempted > 0
        else float("nan")
    )

    cooperation_runs = all_runs_series["coop_ratio"]
    final_values = [series[-1] for series in cooperation_runs if series]
    final_average = (
        float(np.mean(final_values)) if final_values else float("nan")
    )

    cooperation_output_path = metric_paths.get("coop_ratio", "")
    return {
        "all_runs_series": all_runs_series,
        "cooperation_runs": cooperation_runs,
        "metric_paths": metric_paths,
                                                      
        "output_path": cooperation_output_path,
        "model_details_dir": os.path.join(out_dir, "macro", "model_details"),
        "degree_distribution_dir": degree_distribution_dir,
        "final_average": final_average,
        "attempted_rewirings": total_attempted,
        "successful_rewirings": total_successful,
        "rewiring_success_rate": success_rate,
        "path_backend": (
            "scipy-sparse-bfs-exact"
            if _scipy_sparse is not None
            else "networkx-exact-fallback"
        ),
    }


            
simulate_evolution = simulate_fu_rbps_pgg
monte_carlo_simulation = monte_carlo_fu_rbps_pgg


__all__ = [
    "METRIC_FILE_MAP",
    "SUMMARY_METRICS",
    "RewiringStats",
    "compute_average_degree",
    "compute_average_path_length",
    "compute_cooperation_ratio",
    "compute_triangle_structure_metrics",
    "degree_count_dict",
    "fermi_update_independent",
    "_edge_is_bridge_local",
    "fu_rbps_rewire_one",
    "monte_carlo_fu_rbps_pgg",
    "public_goods_game_fast",
    "simulate_fu_rbps_pgg",
    "update_reputation",
]
