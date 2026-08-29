# -*- coding: utf-8 -*-
"""Holme-Kim baseline simulation library."""

from __future__ import annotations

import math
import os
import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Sequence, Set

import networkx as nx
import numpy as np
import pandas as pd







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
    """Create a directory if it does not exist."""
    os.makedirs(path, exist_ok=True)


def _merge_runs_timeseries(
    timeseries_per_run: List[List[float]],
) -> pd.DataFrame:
    """Merge Monte Carlo time series into t/run*/average format."""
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
    """Export macro-level metrics to CSV."""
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
    results: List[Optional[Dict[str, Any]]],
    out_dir: str,
    degree_snapshot_ts: Optional[List[int]],
) -> Optional[str]:
    """Export degree-distribution snapshots for all Monte Carlo runs."""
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

            if result is None:
                counts: Dict[int, int] = {}
            else:
                counts = result.get("degree_distributions", {}).get(int(t), {})

            total_nodes = int(sum(int(v) for v in counts.values()))
            count_values = [float(counts.get(int(k), 0)) for k in degrees]
            if total_nodes > 0:
                probability_values = [
                    value / float(total_nodes) for value in count_values
                ]
            else:
                probability_values = [float("nan")] * len(degrees)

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
        frame = frame[ordered_columns]
        frame.to_csv(
            os.path.join(degree_root, f"degree_distribution_t={int(t)}.csv"),
            index=False,
        )

    return degree_root







def _read_adjacency_safely(adj_path: str) -> pd.DataFrame:
    """Load an undirected binary adjacency matrix from CSV."""
    if not os.path.exists(adj_path):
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
    """Load binary initial strategies for graph nodes."""
    if not os.path.exists(strat_path):
        raise FileNotFoundError(f"Initial strategy file not found: {strat_path}")

    strategy_table = pd.read_csv(strat_path)
    required_columns = {"node", "strategy"}
    if not required_columns.issubset(strategy_table.columns):
        raise ValueError(
            f"Strategy file is missing required columns {sorted(required_columns)}: {strat_path}"
        )

    raw_strategies = {
        int(node): int(strategy)
        for node, strategy in zip(
            strategy_table["node"], strategy_table["strategy"]
        )
    }

    invalid_values = sorted(
        {value for value in raw_strategies.values() if value not in (0, 1)}
    )
    if invalid_values:
        raise ValueError(f"Strategies must be 0 or 1; invalid values: {invalid_values}")

    return {
        int(node): int(raw_strategies.get(int(node), 0))
        for node in graph.nodes()
    }







def public_goods_game_fast(
    graph: nx.Graph,
    strategies: Dict[int, int],
    r: float,
    c: float,
) -> Dict[int, float]:
    """Compute total public-goods-game payoffs for all nodes."""
    nodes = list(graph.nodes())
    if not nodes:
        return {}

    node_count = len(nodes)
    min_id = min(nodes)
    max_id = max(nodes)
    ids_are_contiguous = (
        min_id == 0
        and max_id == node_count - 1
        and node_count == max_id - min_id + 1
    )

    if ids_are_contiguous:
        array_size = max_id + 1
        strategy_array = np.zeros(array_size, dtype=np.float64)
        for node in nodes:
            strategy_array[int(node)] = int(strategies.get(int(node), 0))

        edge_count = graph.number_of_edges()
        degrees = np.zeros(array_size, dtype=np.int32)
        neighbor_cooperators = np.zeros(array_size, dtype=np.float64)
        neighbor_shares = np.zeros(array_size, dtype=np.float64)

        if edge_count > 0:
            flattened_edges = np.fromiter(
                (endpoint for edge in graph.edges() for endpoint in edge),
                dtype=np.int64,
                count=2 * edge_count,
            )
            left = flattened_edges[0::2]
            right = flattened_edges[1::2]

            np.add.at(degrees, left, 1)
            np.add.at(degrees, right, 1)
            np.add.at(neighbor_cooperators, left, strategy_array[right])
            np.add.at(neighbor_cooperators, right, strategy_array[left])

        group_sizes = degrees + 1
        total_group_cooperators = strategy_array + neighbor_cooperators
        group_shares = (
            (r * c)
            * total_group_cooperators
            / np.maximum(group_sizes, 1)
        )

        if edge_count > 0:
            np.add.at(neighbor_shares, left, group_shares[right])
            np.add.at(neighbor_shares, right, group_shares[left])

        payoffs = (
            group_shares
            + neighbor_shares
            - c * group_sizes * strategy_array
        )
        return {int(node): float(payoffs[int(node)]) for node in nodes}


    node_to_index = {node: index for index, node in enumerate(nodes)}
    strategy_array = np.zeros(node_count, dtype=np.float64)
    for node in nodes:
        strategy_array[node_to_index[node]] = int(
            strategies.get(int(node), 0)
        )

    edge_count = graph.number_of_edges()
    degrees = np.zeros(node_count, dtype=np.int32)
    neighbor_cooperators = np.zeros(node_count, dtype=np.float64)
    neighbor_shares = np.zeros(node_count, dtype=np.float64)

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
    total_group_cooperators = strategy_array + neighbor_cooperators
    group_shares = (
        (r * c)
        * total_group_cooperators
        / np.maximum(group_sizes, 1)
    )

    if edge_count > 0:
        np.add.at(neighbor_shares, left, group_shares[right])
        np.add.at(neighbor_shares, right, group_shares[left])

    payoffs = (
        group_shares
        + neighbor_shares
        - c * group_sizes * strategy_array
    )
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
    """Apply synchronous Fermi strategy updating."""
    if mu <= 0.0:
        return dict(strategies)
    if kappa <= 0.0:
        raise ValueError(f"kappa must be > 0; got {kappa}")

    next_strategies = dict(strategies)

    for node_raw in graph.nodes():
        node = int(node_raw)
        if rng.random() >= mu:
            continue

        neighbors = list(graph.neighbors(node_raw))
        if not neighbors:
            continue

        role_model = int(rng.choice(neighbors))
        own_payoff = float(payoffs.get(node, 0.0))
        model_payoff = float(payoffs.get(role_model, 0.0))
        scaled_difference = (own_payoff - model_payoff) / kappa

        try:
            imitation_probability = 1.0 / (
                1.0 + math.exp(scaled_difference)
            )
        except OverflowError:
            imitation_probability = (
                0.0 if scaled_difference > 0.0 else 1.0
            )

        if rng.random() < imitation_probability:
            next_strategies[node] = int(strategies.get(role_model, 0))

    return next_strategies







def _degree_preferential_choice(
    graph: nx.Graph,
    old_nodes: Sequence[int],
    already_connected: Set[int],
    rng: random.Random,
) -> int:
    """Sample an old node by degree-proportional attachment."""
    candidates = [
        int(node)
        for node in old_nodes
        if int(node) not in already_connected
    ]
    if not candidates:
        raise RuntimeError("No eligible old nodes remain for attachment.")

    weights = [float(graph.degree(node)) for node in candidates]
    total_weight = float(sum(weights))

    if total_weight <= 0.0:
        return int(rng.choice(candidates))

    threshold = rng.random() * total_weight
    cumulative = 0.0
    for node, weight in zip(candidates, weights):
        cumulative += weight
        if threshold < cumulative:
            return int(node)

    return int(candidates[-1])


def add_one_node_holme_kim_growth(
    graph: nx.Graph,
    m: int,
    eta: float,
    rng: random.Random,
) -> int:
    """Add one node using Holme-Kim preferential attachment and triad formation."""
    if int(m) < 1:
        raise ValueError(f"Holme-Kim requires m >= 1; got {m}")
    if not 0.0 <= float(eta) <= 1.0:
        raise ValueError(f"eta must be in [0, 1]; got {eta}")
    if graph.is_directed() or graph.is_multigraph():
        raise TypeError("Holme-Kim baseline requires an undirected simple nx.Graph.")

    old_nodes = sorted(int(node) for node in graph.nodes())
    if len(old_nodes) < int(m):
        raise ValueError(
            "The number of old nodes before growth must be at least m; "
            f"old_nodes={len(old_nodes)}, m={m}"
        )

    old_node_set = set(old_nodes)
    new_node = max(old_nodes) + 1 if old_nodes else 0
    graph.add_node(new_node)

    connected: Set[int] = set()


    anchor = _degree_preferential_choice(
        graph=graph,
        old_nodes=old_nodes,
        already_connected=connected,
        rng=rng,
    )
    graph.add_edge(new_node, anchor)
    connected.add(anchor)


    while len(connected) < int(m):
        triad_formed = False

        if rng.random() < float(eta):
            tf_candidates = sorted(
                int(neighbor)
                for neighbor in graph.neighbors(anchor)
                if (
                    int(neighbor) in old_node_set
                    and int(neighbor) not in connected
                )
            )

            if tf_candidates:
                tf_target = int(rng.choice(tf_candidates))
                graph.add_edge(new_node, tf_target)
                connected.add(tf_target)
                triad_formed = True


        if triad_formed:
            continue


        anchor = _degree_preferential_choice(
            graph=graph,
            old_nodes=old_nodes,
            already_connected=connected,
            rng=rng,
        )
        graph.add_edge(new_node, anchor)
        connected.add(anchor)

    return int(new_node)







def compute_coop_ratio(
    graph: nx.Graph,
    strategies: Dict[int, int],
) -> float:
    """Compute the fraction of cooperative nodes."""
    node_count = graph.number_of_nodes()
    if node_count == 0:
        return float("nan")

    cooperator_count = sum(
        int(strategies.get(int(node), 0)) for node in graph.nodes()
    )
    return float(cooperator_count / node_count)


def compute_avg_degree(graph: nx.Graph) -> float:
    """Compute the mean degree."""
    node_count = int(graph.number_of_nodes())
    if node_count == 0:
        return float("nan")
    return float(2.0 * graph.number_of_edges() / float(node_count))


def compute_triangle_structure_metrics(graph: nx.Graph) -> Dict[str, float]:
    """Compute triangle and clustering metrics directly."""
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

    global_clustering = (
        3.0 * triangle_count / float(connected_triples)
        if connected_triples > 0
        else 0.0
    )

    return {
        "triangle_count": triangle_count,
        "global_clustering": float(global_clustering),
        "local_clustering": float(local_sum / float(node_count)),
        "triangle_participation": float(participating_nodes / float(node_count)),
        "avg_triangles_per_node": float(sum_ti / float(node_count)),
    }


def compute_avg_path_length(graph: nx.Graph) -> float:
    """Compute the exact average shortest-path length."""
    node_count = int(graph.number_of_nodes())
    if node_count <= 1:
        return 0.0
    if not nx.is_connected(graph):
        return float("nan")
    return float(nx.average_shortest_path_length(graph))


def degree_count_dict(graph: nx.Graph) -> Dict[int, int]:
    """Return the degree-frequency distribution."""
    return dict(Counter(int(degree) for _, degree in graph.degree()))








class _FenwickDegreeSampler:
    """Fenwick tree for exact degree-proportional sampling."""

    def __init__(self, values: np.ndarray, size: int) -> None:
        self.n = int(size)
        self.tree: List[int] = [0] * (self.n + 1)

        limit = min(len(values), self.n)
        for idx in range(limit):
            self.tree[idx + 1] = int(values[idx])


        for idx in range(1, self.n + 1):
            parent = idx + (idx & -idx)
            if parent <= self.n:
                self.tree[parent] += self.tree[idx]

    def add(self, index: int, delta: int) -> None:
        i = int(index) + 1
        delta_int = int(delta)
        while i <= self.n:
            self.tree[i] += delta_int
            i += i & -i

    def prefix_sum(self, length: int) -> int:
        """Return the weight sum over [0, length)."""
        i = int(length)
        total = 0
        while i > 0:
            total += self.tree[i]
            i -= i & -i
        return int(total)

    def find_first_prefix_greater(
        self,
        threshold: float,
        limit: int,
    ) -> int:
        """Find the first index whose prefix sum exceeds a threshold."""
        limit_int = int(limit)
        if limit_int <= 0:
            raise RuntimeError("Fenwick sampling range is empty.")

        index = 0
        accumulated = 0
        bit = 1 << (limit_int.bit_length() - 1)

        while bit:
            next_index = index + bit
            if (
                next_index <= limit_int
                and accumulated + self.tree[next_index] <= threshold
            ):
                accumulated += self.tree[next_index]
                index = next_index
            bit >>= 1


        if index >= limit_int:
            return limit_int - 1
        return int(index)


class _FastDynamicGraphState:
    """Cache graph state for the contiguous-node fast path."""

    def __init__(
        self,
        graph: nx.Graph,
        *,
        max_nodes: int,
        m: int,
    ) -> None:
        nodes = [int(node) for node in graph.nodes()]
        if nodes != list(range(len(nodes))):
            raise ValueError("_FastDynamicGraphState requires node identifiers 0..N-1.")

        self.n = int(len(nodes))
        self.max_nodes = max(int(max_nodes), self.n)
        self.degree = np.zeros(self.max_nodes, dtype=np.int32)
        self.neighbors: List[List[int]] = [
            [] for _ in range(self.max_nodes)
        ]

        for node in nodes:
            neighbor_list = [int(v) for v in graph.neighbors(node)]
            self.neighbors[node] = neighbor_list
            self.degree[node] = len(neighbor_list)

        self.edge_count = int(
            sum(int(self.degree[node]) for node in range(self.n)) // 2
        )

        max_possible_edges = (
            self.edge_count
            + int(m) * max(0, self.max_nodes - self.n)
        )
        directed_capacity = max(1, 2 * max_possible_edges)
        self.edge_src = np.empty(directed_capacity, dtype=np.int32)
        self.edge_dst = np.empty(directed_capacity, dtype=np.int32)

        write = 0
        for u_raw, v_raw in graph.edges():
            u = int(u_raw)
            v = int(v_raw)
            self.edge_src[write] = u
            self.edge_dst[write] = v
            self.edge_src[write + 1] = v
            self.edge_dst[write + 1] = u
            write += 2
        self.directed_edge_count = int(write)

        self.degree_sampler = _FenwickDegreeSampler(
            self.degree,
            self.max_nodes,
        )

    def add_node(self) -> int:
        new_node = int(self.n)
        self.n += 1
        self.degree[new_node] = 0
        self.neighbors[new_node] = []
        return new_node

    def add_edge(
        self,
        graph: nx.Graph,
        u: int,
        v: int,
    ) -> None:
        u_int = int(u)
        v_int = int(v)

        graph.add_edge(u_int, v_int)




        self.neighbors[u_int].append(v_int)
        self.neighbors[v_int].append(u_int)

        self.degree[u_int] += 1
        self.degree[v_int] += 1
        self.degree_sampler.add(u_int, 1)
        self.degree_sampler.add(v_int, 1)

        write = int(self.directed_edge_count)
        self.edge_src[write] = u_int
        self.edge_dst[write] = v_int
        self.edge_src[write + 1] = v_int
        self.edge_dst[write + 1] = u_int
        self.directed_edge_count = write + 2
        self.edge_count += 1

    def degree_distribution(self) -> Dict[int, int]:
        if self.n <= 0:
            return {}
        counts = np.bincount(
            self.degree[: self.n],
            minlength=int(np.max(self.degree[: self.n])) + 1,
        )
        return {
            int(degree): int(count)
            for degree, count in enumerate(counts)
            if int(count) > 0
        }


def _degree_preferential_choice_fast(
    state: _FastDynamicGraphState,
    *,
    old_n: int,
    already_connected: Set[int],
    rng: random.Random,
) -> int:
    """Fast degree-proportional attachment using the Fenwick tree."""
    removed: List[tuple[int, int]] = []


    for node in sorted(int(v) for v in already_connected):
        weight = int(state.degree[node])
        if weight > 0:
            state.degree_sampler.add(node, -weight)
            removed.append((node, weight))

    total_weight = int(state.degree_sampler.prefix_sum(int(old_n)))

    if total_weight <= 0:
        candidates = [
            node
            for node in range(int(old_n))
            if node not in already_connected
        ]
        if not candidates:
            for node, weight in removed:
                state.degree_sampler.add(node, weight)
            raise RuntimeError("No eligible old nodes remain for attachment.")
        target = int(rng.choice(candidates))
    else:
        threshold = rng.random() * float(total_weight)
        target = int(
            state.degree_sampler.find_first_prefix_greater(
                threshold,
                int(old_n),
            )
        )

    for node, weight in removed:
        state.degree_sampler.add(node, weight)

    return target


def _add_one_node_holme_kim_growth_fast(
    graph: nx.Graph,
    state: _FastDynamicGraphState,
    *,
    m: int,
    eta: float,
    rng: random.Random,
) -> int:
    """Fast Holme-Kim growth for contiguous node identifiers."""
    old_n = int(state.n)
    if old_n < int(m):
        raise ValueError(
            "The number of old nodes before growth must be at least m; "
            f"old_nodes={old_n}, m={m}"
        )

    new_node = state.add_node()
    connected: Set[int] = set()

    anchor = _degree_preferential_choice_fast(
        state,
        old_n=old_n,
        already_connected=connected,
        rng=rng,
    )
    state.add_edge(graph, new_node, anchor)
    connected.add(anchor)

    while len(connected) < int(m):
        triad_formed = False


        if rng.random() < float(eta):
            tf_candidates = sorted(
                int(neighbor)
                for neighbor in state.neighbors[anchor]
                if (
                    int(neighbor) < old_n
                    and int(neighbor) not in connected
                )
            )

            if tf_candidates:
                tf_target = int(rng.choice(tf_candidates))
                state.add_edge(graph, new_node, tf_target)
                connected.add(tf_target)
                triad_formed = True

        if triad_formed:
            continue

        anchor = _degree_preferential_choice_fast(
            state,
            old_n=old_n,
            already_connected=connected,
            rng=rng,
        )
        state.add_edge(graph, new_node, anchor)
        connected.add(anchor)

    return int(new_node)


def _public_goods_game_cached_edges(
    state: _FastDynamicGraphState,
    strategies: np.ndarray,
    *,
    r: float,
    c: float,
) -> np.ndarray:
    """Compute PGG payoffs using cached directed edge arrays."""
    n = int(state.n)
    if n <= 0:
        return np.empty(0, dtype=np.float64)

    src = state.edge_src[: state.directed_edge_count]
    dst = state.edge_dst[: state.directed_edge_count]

    strategy_view = strategies[:n]
    neighbor_cooperators = np.bincount(
        src,
        weights=strategy_view[dst],
        minlength=n,
    )

    group_sizes = state.degree[:n].astype(np.float64, copy=True)
    group_sizes += 1.0

    group_shares = (
        (float(r) * float(c))
        * (strategy_view + neighbor_cooperators[:n])
        / group_sizes
    )

    neighbor_shares = np.bincount(
        src,
        weights=group_shares[dst],
        minlength=n,
    )

    return (
        group_shares
        + neighbor_shares[:n]
        - float(c) * group_sizes * strategy_view
    )


def _fermi_update_cached_neighbors(
    state: _FastDynamicGraphState,
    strategies: np.ndarray,
    payoffs: np.ndarray,
    *,
    kappa: float,
    mu: float,
    rng: random.Random,
    cooperator_count: int,
) -> tuple[np.ndarray, int]:
    """Apply synchronous Fermi updating using cached neighbors."""
    if mu <= 0.0:
        return strategies.copy(), int(cooperator_count)
    if kappa <= 0.0:
        raise ValueError(f"kappa must be > 0; got {kappa}")

    next_strategies = strategies.copy()
    next_cooperator_count = int(cooperator_count)
    n = int(state.n)



    for node in range(n):
        if rng.random() >= float(mu):
            continue

        neighbors = state.neighbors[node]
        if not neighbors:
            continue

        role_model = int(rng.choice(neighbors))
        scaled_difference = (
            float(payoffs[node]) - float(payoffs[role_model])
        ) / float(kappa)

        try:
            imitation_probability = 1.0 / (
                1.0 + math.exp(scaled_difference)
            )
        except OverflowError:
            imitation_probability = (
                0.0 if scaled_difference > 0.0 else 1.0
            )

        if rng.random() < imitation_probability:
            old_strategy = int(strategies[node])
            new_strategy = int(strategies[role_model])
            next_strategies[node] = new_strategy
            next_cooperator_count += new_strategy - old_strategy

    return next_strategies, int(next_cooperator_count)


class _IncrementalStructureStats:
    """Maintain exact structural metrics incrementally."""

    def __init__(
        self,
        graph: nx.Graph,
        max_nodes: int,
        path_block_size: int = 256,
    ) -> None:
        self.n = int(graph.number_of_nodes())
        self.max_nodes = max(int(max_nodes), self.n)
        self.path_block_size = max(32, int(path_block_size))

        self.node_to_idx: Dict[int, int] = {
            int(node): idx for idx, node in enumerate(graph.nodes())
        }

        self.degree = np.zeros(self.max_nodes, dtype=np.int32)
        self.triangles = np.zeros(self.max_nodes, dtype=np.int64)
        self.local_coeff = np.zeros(self.max_nodes, dtype=np.float64)

        initial_triangles = nx.triangles(graph) if self.n > 0 else {}
        self.sum_ti = 0
        self.connected_triples = 0
        self.participating_nodes = 0
        self.local_sum = 0.0

        for node, degree in graph.degree():
            idx = self.node_to_idx[int(node)]
            k_i = int(degree)
            t_i = int(initial_triangles.get(node, 0))
            c_i = self._local_clustering_value(k_i, t_i)

            self.degree[idx] = k_i
            self.triangles[idx] = t_i
            self.local_coeff[idx] = c_i

            self.sum_ti += t_i
            self.connected_triples += k_i * (k_i - 1) // 2
            self.local_sum += c_i
            if t_i > 0:
                self.participating_nodes += 1


        if self.max_nodes < np.iinfo(np.uint16).max:
            self.dist_dtype = np.uint16
            self.calc_dtype = np.uint32
            self.INF = int(np.iinfo(np.uint16).max)
        else:
            self.dist_dtype = np.uint32
            self.calc_dtype = np.uint64
            self.INF = int(np.iinfo(np.uint32).max)

        self.dist = np.full(
            (self.max_nodes, self.max_nodes),
            self.INF,
            dtype=self.dist_dtype,
        )

        self.ordered_reachable_pairs = 0
        self.ordered_distance_sum = 0
        if self.n > 0:
            for source, lengths in nx.all_pairs_shortest_path_length(graph):
                source_idx = self.node_to_idx[int(source)]
                self.dist[source_idx, source_idx] = 0
                for target, distance in lengths.items():
                    target_idx = self.node_to_idx[int(target)]
                    self.dist[source_idx, target_idx] = int(distance)
                    if source_idx != target_idx:
                        self.ordered_reachable_pairs += 1
                        self.ordered_distance_sum += int(distance)

        self._last_num_edges = int(graph.number_of_edges())
        self._cached_metrics: Optional[Dict[str, float]] = None

    @staticmethod
    def _local_clustering_value(degree: int, triangles: int) -> float:
        if degree < 2:
            return 0.0
        return 2.0 * float(triangles) / float(degree * (degree - 1))

    def _find_added_node(self, graph: nx.Graph) -> Optional[int]:
        if graph.number_of_nodes() != self.n + 1:
            return None


        candidate = int(max(graph.nodes()))
        if candidate not in self.node_to_idx:
            return candidate

        for node in graph.nodes():
            node_int = int(node)
            if node_int not in self.node_to_idx:
                return node_int
        return None

    def _update_triangle_metrics_for_new_node(
        self,
        graph: nx.Graph,
        new_node: int,
    ) -> None:
        old_n = self.n
        new_idx = old_n
        neighbors = [int(node) for node in graph.neighbors(new_node)]
        neighbor_indices = [self.node_to_idx[node] for node in neighbors]

        delta_triangles_old: Dict[int, int] = {
            idx: 0 for idx in neighbor_indices
        }
        new_node_triangles = 0

        for pos_a in range(len(neighbors)):
            node_a = neighbors[pos_a]
            idx_a = neighbor_indices[pos_a]
            for pos_b in range(pos_a + 1, len(neighbors)):
                node_b = neighbors[pos_b]
                if graph.has_edge(node_a, node_b):
                    idx_b = neighbor_indices[pos_b]
                    new_node_triangles += 1
                    delta_triangles_old[idx_a] += 1
                    delta_triangles_old[idx_b] += 1


        for idx in neighbor_indices:
            old_degree = int(self.degree[idx])
            old_triangles = int(self.triangles[idx])
            old_local = float(self.local_coeff[idx])

            new_degree = old_degree + 1
            new_triangles = old_triangles + int(delta_triangles_old[idx])
            new_local = self._local_clustering_value(
                new_degree, new_triangles
            )

            self.connected_triples += old_degree
            self.degree[idx] = new_degree
            self.triangles[idx] = new_triangles
            self.local_coeff[idx] = new_local
            self.local_sum += new_local - old_local

            if old_triangles == 0 and new_triangles > 0:
                self.participating_nodes += 1


        self.node_to_idx[int(new_node)] = new_idx
        new_degree = len(neighbors)
        new_local = self._local_clustering_value(
            new_degree, int(new_node_triangles)
        )

        self.degree[new_idx] = new_degree
        self.triangles[new_idx] = int(new_node_triangles)
        self.local_coeff[new_idx] = new_local
        self.local_sum += new_local
        self.connected_triples += new_degree * (new_degree - 1) // 2
        self.sum_ti += 3 * int(new_node_triangles)

        if new_node_triangles > 0:
            self.participating_nodes += 1

    def _new_node_distances(
        self,
        neighbor_indices: List[int],
        old_n: int,
    ) -> np.ndarray:
        """Compute exact distances from the new node to old nodes."""
        if not neighbor_indices:
            return np.full(old_n, self.INF, dtype=self.dist_dtype)

        old_view = self.dist[:old_n, :old_n]
        best = np.full(old_n, self.INF, dtype=self.calc_dtype)

        for neighbor_idx in neighbor_indices:
            row = old_view[neighbor_idx, :].astype(self.calc_dtype, copy=False)
            candidate = np.where(
                row == self.INF,
                self.INF,
                row + 1,
            )
            np.minimum(best, candidate, out=best)

        best = np.minimum(best, self.INF)
        return best.astype(self.dist_dtype, copy=False)

    @staticmethod
    def _neighbors_form_clique(graph: nx.Graph, neighbors: List[int]) -> bool:
        """Check whether all neighbors form a clique."""
        if len(neighbors) <= 1:
            return True
        for i in range(len(neighbors)):
            for j in range(i + 1, len(neighbors)):
                if not graph.has_edge(neighbors[i], neighbors[j]):
                    return False
        return True

    def _update_old_pair_distances_via_new_node(
        self,
        d_new: np.ndarray,
        old_n: int,
    ) -> None:
        """Update old-node shortest paths when the new node creates shortcuts."""
        old_dist = self.dist[:old_n, :old_n]
        d_new_calc = d_new.astype(self.calc_dtype, copy=False)

        for row_start in range(0, old_n, self.path_block_size):
            row_end = min(old_n, row_start + self.path_block_size)
            current = old_dist[row_start:row_end, :]

            left = d_new_calc[row_start:row_end, None]
            right = d_new_calc[None, :]
            candidate = left + right
            candidate = np.where(candidate >= self.INF, self.INF, candidate)

            improve = candidate < current
            if not np.any(improve):
                continue

            rows, cols = np.nonzero(improve)
            old_values = current[rows, cols].astype(self.calc_dtype, copy=False)
            new_values = candidate[rows, cols].astype(self.calc_dtype, copy=False)

            old_finite = old_values < self.INF
            newly_reachable = ~old_finite

            if np.any(old_finite):
                self.ordered_distance_sum += (
                    int(np.sum(new_values[old_finite], dtype=np.uint64))
                    - int(np.sum(old_values[old_finite], dtype=np.uint64))
                )

            if np.any(newly_reachable):
                self.ordered_reachable_pairs += int(
                    np.count_nonzero(newly_reachable)
                )
                self.ordered_distance_sum += int(
                    np.sum(new_values[newly_reachable], dtype=np.uint64)
                )

            current[rows, cols] = new_values.astype(
                self.dist_dtype, copy=False
            )

    def _update_path_metrics_for_new_node(
        self,
        graph: nx.Graph,
        new_node: int,
    ) -> None:
        old_n = self.n
        new_idx = old_n
        neighbors = [int(node) for node in graph.neighbors(new_node)]
        neighbor_indices = [self.node_to_idx[node] for node in neighbors]

        d_new = self._new_node_distances(neighbor_indices, old_n)





        can_shorten_old_pairs = False
        for i in range(len(neighbor_indices)):
            idx_i = neighbor_indices[i]
            for j in range(i + 1, len(neighbor_indices)):
                idx_j = neighbor_indices[j]
                if int(self.dist[idx_i, idx_j]) > 2:
                    can_shorten_old_pairs = True
                    break
            if can_shorten_old_pairs:
                break

        if can_shorten_old_pairs:
            self._update_old_pair_distances_via_new_node(d_new, old_n)


        self.dist[new_idx, new_idx] = 0
        self.dist[new_idx, :old_n] = d_new
        self.dist[:old_n, new_idx] = d_new

        finite_new = d_new < self.INF
        finite_count = int(np.count_nonzero(finite_new))
        if finite_count > 0:
            finite_sum = int(np.sum(d_new[finite_new], dtype=np.uint64))
            self.ordered_reachable_pairs += 2 * finite_count
            self.ordered_distance_sum += 2 * finite_sum

    def _rebuild_from_graph(self, graph: nx.Graph) -> None:
        """Rebuild structural statistics from the current graph."""
        rebuilt = _IncrementalStructureStats(
            graph,
            max_nodes=self.max_nodes,
            path_block_size=self.path_block_size,
        )
        self.__dict__.update(rebuilt.__dict__)

    def update_and_get(
        self,
        graph: nx.Graph,
        *,
        new_node_hint: Optional[int] = None,
        current_edges_hint: Optional[int] = None,
    ) -> Dict[str, float]:
        """Synchronize statistics with the current graph."""
        current_n = int(graph.number_of_nodes())
        current_edges = (
            int(current_edges_hint)
            if current_edges_hint is not None
            else int(graph.number_of_edges())
        )

        if current_n == self.n and current_edges == self._last_num_edges:
            return self.current_metrics()

        if current_n == self.n + 1:
            new_node = (
                int(new_node_hint)
                if new_node_hint is not None
                else self._find_added_node(graph)
            )
            if new_node is not None and int(new_node) not in self.node_to_idx:
                self._update_triangle_metrics_for_new_node(graph, int(new_node))
                self._update_path_metrics_for_new_node(graph, int(new_node))
                self.n = current_n
                self._last_num_edges = current_edges
                self._cached_metrics = None
                return self.current_metrics()

        self._rebuild_from_graph(graph)
        return self.current_metrics()

    def current_metrics(self) -> Dict[str, float]:
        if self._cached_metrics is not None:
            return self._cached_metrics

        node_count = int(self.n)
        if node_count <= 0:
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
        local_clustering = float(self.local_sum / float(node_count))
        triangle_participation = float(
            self.participating_nodes / float(node_count)
        )
        avg_triangles_per_node = float(self.sum_ti / float(node_count))

        required_pairs = node_count * (node_count - 1)
        if node_count <= 1:
            avg_path_length = 0.0
        elif self.ordered_reachable_pairs != required_pairs:

            avg_path_length = float("nan")
        else:
            avg_path_length = float(
                self.ordered_distance_sum / float(required_pairs)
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







def _simulate_holme_kim_baseline_generic(
    *,
    T: int,
    lam: float,
    m: int,
    eta: float,
    r: float,
    c: float,
    kappa: float,
    mu: float,
    beta: float,
    alpha: float,
    gamma: float,
    adj_path: str,
    strat_path: str,
    seed: Optional[int] = None,
    record_degree_distribution: bool = False,
    degree_snapshot_ts: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Run one Holme-Kim baseline simulation using the generic implementation."""
    if int(T) < 0:
        raise ValueError(f"T must be >= 0; got {T}")
    if not 0.0 <= float(lam) <= 1.0:
        raise ValueError(f"lam must be in [0, 1]; got {lam}")
    if int(m) < 1:
        raise ValueError(f"Holme-Kim requires m >= 1; got {m}")
    if not 0.0 <= float(eta) <= 1.0:
        raise ValueError(f"eta must be in [0, 1]; got {eta}")
    if kappa <= 0.0:
        raise ValueError(f"kappa must be > 0; got {kappa}")
    if not 0.0 <= float(mu) <= 1.0:
        raise ValueError(f"mu must be in [0, 1]; got {mu}")
    if not 0.0 <= float(beta) < 1.0:
        raise ValueError(f"beta must be in [0, 1); got {beta}")
    if alpha < 0.0:
        raise ValueError(f"alpha must be >= 0; got {alpha}")
    if gamma < 0.0:
        raise ValueError(f"gamma must be >= 0; got {gamma}")


    _ = (beta, alpha, gamma)


    rng = random.Random(seed)

    adjacency = _read_adjacency_safely(adj_path)
    graph = nx.from_pandas_adjacency(adjacency)
    graph.remove_edges_from(nx.selfloop_edges(graph))

    if graph.number_of_nodes() < int(m):
        raise ValueError(
            "The initial network must contain at least m nodes; "
            f"nodes={graph.number_of_nodes()}, m={m}"
        )

    strategies = _read_initial_strategies(strat_path, graph)

    series: Dict[str, List[float]] = {key: [] for key in SUMMARY_METRICS}

    degree_snapshot_set = set(int(t) for t in (degree_snapshot_ts or []))
    degree_distributions: Dict[int, Dict[int, int]] = {}


    structure_stats = _IncrementalStructureStats(
        graph,
        max_nodes=int(graph.number_of_nodes()) + int(T),
    )

    for time_step in range(int(T) + 1):

        if time_step >= 1 and rng.random() < float(lam):

            current_cooperation_ratio = compute_coop_ratio(graph, strategies)

            new_node = add_one_node_holme_kim_growth(
                graph=graph,
                m=m,
                eta=eta,
                rng=rng,
            )


            strategies[new_node] = (
                1
                if rng.random() < float(current_cooperation_ratio)
                else 0
            )


        cooperation_ratio = compute_coop_ratio(graph, strategies)
        avg_degree = compute_avg_degree(graph)
        num_nodes = float(graph.number_of_nodes())
        structure = structure_stats.update_and_get(graph)

        series["coop_ratio"].append(float(cooperation_ratio))
        series["avg_degree"].append(float(avg_degree))
        series["num_nodes"].append(float(num_nodes))
        series["triangle_count"].append(float(structure["triangle_count"]))
        series["global_clustering"].append(float(structure["global_clustering"]))
        series["local_clustering"].append(float(structure["local_clustering"]))
        series["triangle_participation"].append(
            float(structure["triangle_participation"])
        )
        series["avg_path_length"].append(float(structure["avg_path_length"]))
        series["avg_triangles_per_node"].append(
            float(structure["avg_triangles_per_node"])
        )


        if record_degree_distribution and time_step in degree_snapshot_set:
            degree_distributions[int(time_step)] = degree_count_dict(graph)

        if time_step >= int(T):
            break


        payoffs = public_goods_game_fast(
            graph=graph,
            strategies=strategies,
            r=r,
            c=c,
        )
        strategies_next = fermi_update_independent(
            graph=graph,
            strategies=strategies,
            payoffs=payoffs,
            kappa=kappa,
            mu=mu,
            rng=rng,
        )

        strategies = strategies_next

    return {
        "series": {key: list(values) for key, values in series.items()},

        "coop_ratio": list(series["coop_ratio"]),
        "degree_distributions": (
            dict(degree_distributions) if record_degree_distribution else {}
        ),
    }



def simulate_holme_kim_baseline(
    *,
    T: int,
    lam: float,
    m: int,
    eta: float,
    r: float,
    c: float,
    kappa: float,
    mu: float,
    beta: float,
    alpha: float,
    gamma: float,
    adj_path: str,
    strat_path: str,
    seed: Optional[int] = None,
    record_degree_distribution: bool = False,
    degree_snapshot_ts: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Run one Holme-Kim baseline simulation."""
    if int(T) < 0:
        raise ValueError(f"T must be >= 0; got {T}")
    if not 0.0 <= float(lam) <= 1.0:
        raise ValueError(f"lam must be in [0, 1]; got {lam}")
    if int(m) < 1:
        raise ValueError(f"Holme-Kim requires m >= 1; got {m}")
    if not 0.0 <= float(eta) <= 1.0:
        raise ValueError(f"eta must be in [0, 1]; got {eta}")
    if kappa <= 0.0:
        raise ValueError(f"kappa must be > 0; got {kappa}")
    if not 0.0 <= float(mu) <= 1.0:
        raise ValueError(f"mu must be in [0, 1]; got {mu}")
    if not 0.0 <= float(beta) < 1.0:
        raise ValueError(f"beta must be in [0, 1); got {beta}")
    if alpha < 0.0:
        raise ValueError(f"alpha must be >= 0; got {alpha}")
    if gamma < 0.0:
        raise ValueError(f"gamma must be >= 0; got {gamma}")

    _ = (beta, alpha, gamma)

    adjacency = _read_adjacency_safely(adj_path)
    graph = nx.from_pandas_adjacency(adjacency)
    graph.remove_edges_from(nx.selfloop_edges(graph))

    if graph.number_of_nodes() < int(m):
        raise ValueError(
            "The initial network must contain at least m nodes; "
            f"nodes={graph.number_of_nodes()}, m={m}"
        )

    graph_nodes = [int(node) for node in graph.nodes()]
    if graph_nodes != list(range(len(graph_nodes))):

        return _simulate_holme_kim_baseline_generic(
            T=T,
            lam=lam,
            m=m,
            eta=eta,
            r=r,
            c=c,
            kappa=kappa,
            mu=mu,
            beta=beta,
            alpha=alpha,
            gamma=gamma,
            adj_path=adj_path,
            strat_path=strat_path,
            seed=seed,
            record_degree_distribution=record_degree_distribution,
            degree_snapshot_ts=degree_snapshot_ts,
        )

    rng = random.Random(seed)
    initial_strategies = _read_initial_strategies(strat_path, graph)

    initial_n = int(graph.number_of_nodes())
    max_nodes = initial_n + int(T)

    state = _FastDynamicGraphState(
        graph,
        max_nodes=max_nodes,
        m=int(m),
    )

    strategies = np.zeros(max_nodes, dtype=np.int8)
    for node, strategy in initial_strategies.items():
        strategies[int(node)] = int(strategy)

    cooperator_count = int(sum(int(v) for v in initial_strategies.values()))

    series: Dict[str, List[float]] = {
        key: [] for key in SUMMARY_METRICS
    }

    degree_snapshot_set = set(int(t) for t in (degree_snapshot_ts or []))
    degree_distributions: Dict[int, Dict[int, int]] = {}

    structure_stats = _IncrementalStructureStats(
        graph,
        max_nodes=max_nodes,
    )

    for time_step in range(int(T) + 1):
        new_node: Optional[int] = None


        if time_step >= 1 and rng.random() < float(lam):
            current_cooperation_ratio = (
                float(cooperator_count) / float(state.n)
                if state.n > 0
                else float("nan")
            )

            new_node = _add_one_node_holme_kim_growth_fast(
                graph,
                state,
                m=int(m),
                eta=float(eta),
                rng=rng,
            )

            new_strategy = (
                1
                if rng.random() < float(current_cooperation_ratio)
                else 0
            )
            strategies[new_node] = new_strategy
            cooperator_count += int(new_strategy)

        node_count = int(state.n)
        cooperation_ratio = (
            float(cooperator_count) / float(node_count)
            if node_count > 0
            else float("nan")
        )
        avg_degree = (
            2.0 * float(state.edge_count) / float(node_count)
            if node_count > 0
            else float("nan")
        )

        structure = structure_stats.update_and_get(
            graph,
            new_node_hint=new_node,
            current_edges_hint=int(state.edge_count),
        )

        series["coop_ratio"].append(float(cooperation_ratio))
        series["avg_degree"].append(float(avg_degree))
        series["num_nodes"].append(float(node_count))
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

        if record_degree_distribution and time_step in degree_snapshot_set:
            degree_distributions[int(time_step)] = (
                state.degree_distribution()
            )

        if time_step >= int(T):
            break

        payoffs = _public_goods_game_cached_edges(
            state,
            strategies,
            r=float(r),
            c=float(c),
        )

        strategies, cooperator_count = _fermi_update_cached_neighbors(
            state,
            strategies,
            payoffs,
            kappa=float(kappa),
            mu=float(mu),
            rng=rng,
            cooperator_count=int(cooperator_count),
        )

    return {
        "series": {key: list(values) for key, values in series.items()},
        "coop_ratio": list(series["coop_ratio"]),
        "degree_distributions": (
            dict(degree_distributions)
            if record_degree_distribution
            else {}
        ),
    }







def _one_holme_kim_run_task(kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Worker entry point for multiprocessing."""
    return simulate_holme_kim_baseline(**kwargs)


def monte_carlo_holme_kim_baseline(
    *,
    num_runs: int,
    T: int,
    lam: float,
    m: int,
    eta: float,
    r: float,
    c: float,
    kappa: float,
    mu: float,
    beta: float,
    alpha: float,
    gamma: float,
    adj_path: str,
    strat_path: str,
    out_dir: str,
    seed: Optional[int] = None,
    n_jobs: int = 1,
    record_degree_distribution: bool = False,
    degree_snapshot_ts: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Run Monte Carlo simulations and export summary outputs."""
    if int(num_runs) <= 0:
        raise ValueError(f"num_runs must be > 0; got {num_runs}")

    _ensure_dir(out_dir)

    task_kwargs: List[Dict[str, Any]] = []
    for run_idx in range(int(num_runs)):
        run_seed = None if seed is None else int(seed) + 7919 * run_idx
        task_kwargs.append(
            {
                "T": T,
                "lam": lam,
                "m": m,
                "eta": eta,
                "r": r,
                "c": c,
                "kappa": kappa,
                "mu": mu,
                "beta": beta,
                "alpha": alpha,
                "gamma": gamma,
                "adj_path": adj_path,
                "strat_path": strat_path,
                "seed": run_seed,
                "record_degree_distribution": record_degree_distribution,
                "degree_snapshot_ts": degree_snapshot_ts,
            }
        )

    worker_count = max(1, min(int(n_jobs or 1), int(num_runs)))

    if worker_count > 1:
        ordered_results: List[Optional[Dict[str, Any]]] = [
            None
        ] * int(num_runs)

        with ProcessPoolExecutor(max_workers=worker_count) as executor:
            future_to_run = {
                executor.submit(_one_holme_kim_run_task, kwargs): run_idx
                for run_idx, kwargs in enumerate(task_kwargs)
            }
            for future in as_completed(future_to_run):
                run_idx = future_to_run[future]
                ordered_results[run_idx] = future.result()
    else:
        ordered_results = [
            simulate_holme_kim_baseline(**kwargs) for kwargs in task_kwargs
        ]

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
        "eta": float(eta),
        "expected_tf_trials_per_new_node": float((int(m) - 1) * eta),
    }



simulate_evolution = simulate_holme_kim_baseline
monte_carlo_simulation = monte_carlo_holme_kim_baseline
