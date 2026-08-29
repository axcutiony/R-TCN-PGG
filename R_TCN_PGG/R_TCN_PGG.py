from __future__ import annotations

import os
import math
import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, List, Any, Optional, Tuple

import numpy as np
import pandas as pd
import networkx as nx



def _reputation_bound(alpha: float, beta: float) -> float:
    """Return the reputation bound A = alpha / (1 - beta)."""
    if alpha <= 0.0:
        return 0.0
    return float(alpha / (1.0 - beta))


def _sample_trunc_norm_0_1(low: float, high: float, size: int, rng: np.random.Generator) -> np.ndarray:
    """Sample values from N(0,1) truncated to [low, high] by rejection sampling."""
    if size <= 0:
        return np.array([], dtype=float)
    if low >= high:
        return np.full(int(size), float(low), dtype=float)

    out = np.empty(int(size), dtype=float)
    filled = 0
    while filled < int(size):
        batch = max(64, 2 * (int(size) - filled))
        draw = rng.normal(0.0, 1.0, size=batch)
        good = draw[(draw >= low) & (draw <= high)]
        if good.size == 0:
            continue
        take = min(int(good.size), int(size) - filled)
        out[filled : filled + take] = good[:take]
        filled += take
    return out


def _sample_one_trunc_norm_0_1(low: float, high: float, rng: np.random.Generator) -> float:
    """Sample one value from N(0,1) truncated to [low, high]."""
    if low >= high:
        return float(low)
    while True:
        x = float(rng.normal(0.0, 1.0))
        if low <= x <= high:
            return x




METRIC_FILE_MAP = {
    "coop_ratio": "cooperation_ratio.csv",
    "avg_reputation": "average_reputation.csv",
    "avg_degree": "average_degree.csv",
    "num_nodes": "num_nodes.csv",
    "triangle_count": "triangle_count.csv",
    "global_clustering": "global_clustering_coefficient.csv",
    "local_clustering": "average_local_clustering_coefficient.csv",
    "triangle_participation": "triangle_participation.csv",
    "avg_path_length": "average_path_length.csv",
    "avg_triangles_per_node": "average_triangles_per_node.csv",
}

SUMMARY_METRICS = list(METRIC_FILE_MAP.keys())

LEGACY_METRIC_FILES = ("circle_count.csv", "circle_density.csv")



def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _format_param_label(param_name: str, value, label_format: str | None = None) -> str:
    if label_format:
        return label_format.format(param=param_name, value=value)
    vtxt = f"{value:.1f}" if (param_name == "rho0" and isinstance(value, float)) else str(value)
    return f"{param_name}={vtxt}"


def _build_path_from_template(base_dir: str, template: str, net: str, value) -> str:
    rel = template.format(value=value, net=net)
    return os.path.join(base_dir, rel)


def _merge_runs_timeseries(timeseries_per_run: List[List[float]]) -> pd.DataFrame:
    """Align Monte Carlo time series and append the across-run mean."""
    if not timeseries_per_run:
        return pd.DataFrame({"t": []})
    t_max = max(len(ts) for ts in timeseries_per_run)
    data = {"t": np.arange(t_max, dtype=int)}
    run_cols = []
    for i, ts in enumerate(timeseries_per_run):
        col = f"run{i}"
        arr = np.full(t_max, np.nan, dtype=float)
        arr[: len(ts)] = ts
        data[col] = arr
        run_cols.append(col)
    df = pd.DataFrame(data)
    df["average"] = df[run_cols].mean(axis=1, skipna=True)
    return df


def _export_macro_model_details(all_runs_series: Dict[str, List[List[float]]], out_dir: str) -> None:
    """Export macro-level time series as CSV files."""
    model_dir = os.path.join(out_dir, "model_details")
    _ensure_dir(model_dir)

    for legacy_name in LEGACY_METRIC_FILES:
        legacy_path = os.path.join(model_dir, legacy_name)
        if os.path.exists(legacy_path):
            os.remove(legacy_path)

    for key, fname in METRIC_FILE_MAP.items():
        if key not in all_runs_series or not all_runs_series[key]:
            continue
        df = _merge_runs_timeseries(all_runs_series[key])
        df.to_csv(os.path.join(model_dir, fname), index=False)


def _export_degree_distributions(
    results: List[Optional[Dict[str, Any]]],
    out_dir: str,
    degree_snapshot_ts: Optional[List[int]],
) -> None:
    """Export degree-count and degree-probability snapshots for all Monte Carlo runs."""
    snapshot_ts = sorted(set(int(t) for t in (degree_snapshot_ts or [])))
    if not snapshot_ts:
        return

    degree_root = os.path.join(out_dir, "degree_distribution")
    _ensure_dir(degree_root)

    for fname in os.listdir(degree_root):
        if fname.startswith("degree_distribution_t=") and fname.endswith(".csv"):
            os.remove(os.path.join(degree_root, fname))

    for t in snapshot_ts:
        all_degrees: set[int] = set()
        for res in results:
            if res is None:
                continue
            counts = res.get("degree_distributions", {}).get(int(t), {})
            all_degrees.update(int(k) for k in counts.keys())

        if not all_degrees:
            continue

        degrees = sorted(all_degrees)
        data: Dict[str, Any] = {"degree": degrees}
        count_cols: List[str] = []
        prob_cols: List[str] = []

        for run_idx, res in enumerate(results):
            count_col = f"run{run_idx}_count"
            prob_col = f"run{run_idx}_probability"
            count_cols.append(count_col)
            prob_cols.append(prob_col)

            if res is None:
                counts = {}
            else:
                counts = res.get("degree_distributions", {}).get(int(t), {})

            total_nodes = int(sum(int(v) for v in counts.values()))
            count_values = [float(counts.get(int(k), 0)) for k in degrees]
            if total_nodes > 0:
                prob_values = [v / float(total_nodes) for v in count_values]
            else:
                prob_values = [float("nan")] * len(degrees)

            data[count_col] = count_values
            data[prob_col] = prob_values

        df = pd.DataFrame(data)
        if count_cols:
            df["average_count"] = df[count_cols].mean(axis=1, skipna=True)
        if prob_cols:
            df["average_probability"] = df[prob_cols].mean(axis=1, skipna=True)

        ordered_cols = ["degree"] + count_cols
        if "average_count" in df.columns:
            ordered_cols.append("average_count")
        ordered_cols += prob_cols
        if "average_probability" in df.columns:
            ordered_cols.append("average_probability")
        df = df[ordered_cols]

        df.to_csv(
            os.path.join(degree_root, f"degree_distribution_t={int(t)}.csv"),
            index=False,
        )



def _read_adjacency_safely(adj_path: str) -> pd.DataFrame:
    """Read an adjacency matrix and return a symmetric, loop-free binary matrix."""
    adj_df = pd.read_csv(adj_path, header=0)
    try:
        adj_df.columns = [int(c) for c in adj_df.columns]
        if adj_df.shape[0] != adj_df.shape[1]:
            raise ValueError
        adj_df.index = adj_df.columns
    except Exception:
        adj_df = pd.read_csv(adj_path, index_col=0)
        try:
            adj_df.index = adj_df.index.astype(int)
            adj_df.columns = adj_df.columns.astype(int)
        except Exception:
            pass
        adj_df = adj_df.loc[adj_df.index, adj_df.index]

    vals = adj_df.values.copy()
    np.fill_diagonal(vals, 0)
    vals = ((vals + vals.T) > 0).astype(int)
    return pd.DataFrame(vals, index=adj_df.index, columns=adj_df.columns)



def public_goods_game_fast(G: nx.Graph, strategies: Dict[int, int], r: float, c: float) -> Dict[int, float]:
    """Compute total public-goods-game payoffs for all nodes."""
    nodes = list(G.nodes())
    if not nodes:
        return {}

    n = len(nodes)
    min_id, max_id = min(nodes), max(nodes)
    contiguous = (min_id == 0 and max_id == n - 1 and n == (max_id - min_id + 1))

    if contiguous:
        N = max_id + 1
        s = np.zeros(N, dtype=np.float64)
        for u in nodes:
            s[u] = strategies.get(u, 0)

        edges = np.fromiter((x for uv in G.edges() for x in uv), dtype=np.int64)
        m_edges = int(edges.size // 2)
        if m_edges == 0:
            deg = np.zeros(N, dtype=np.int32)
            neigh_coop = np.zeros(N, dtype=np.float64)
            neigh_share = np.zeros(N, dtype=np.float64)
        else:
            u = edges[0::2]
            v = edges[1::2]

            deg = np.zeros(N, dtype=np.int32)
            np.add.at(deg, u, 1)
            np.add.at(deg, v, 1)

            neigh_coop = np.zeros(N, dtype=np.float64)
            np.add.at(neigh_coop, u, s[v])
            np.add.at(neigh_coop, v, s[u])

            neigh_share = np.zeros(N, dtype=np.float64)

        gsize = deg + 1
        num_coop = s + neigh_coop
        share = (r * c) * num_coop / np.maximum(gsize, 1)

        if m_edges > 0:
            np.add.at(neigh_share, u, share[v])
            np.add.at(neigh_share, v, share[u])

        payoff = share + neigh_share - c * gsize * s
        return {u: float(payoff[u]) for u in nodes}

    idx = {u: i for i, u in enumerate(nodes)}
    N = n
    s = np.zeros(N, dtype=np.float64)
    for u in nodes:
        s[idx[u]] = strategies.get(u, 0)

    e = np.array([(idx[u], idx[v]) for u, v in G.edges()], dtype=np.int64)
    m_edges = int(e.shape[0]) if e.ndim == 2 else 0
    if m_edges == 0:
        deg = np.zeros(N, dtype=np.int32)
        neigh_coop = np.zeros(N, dtype=np.float64)
        neigh_share = np.zeros(N, dtype=np.float64)
    else:
        u = e[:, 0]
        v = e[:, 1]

        deg = np.zeros(N, dtype=np.int32)
        np.add.at(deg, u, 1)
        np.add.at(deg, v, 1)

        neigh_coop = np.zeros(N, dtype=np.float64)
        np.add.at(neigh_coop, u, s[v])
        np.add.at(neigh_coop, v, s[u])

        neigh_share = np.zeros(N, dtype=np.float64)

    gsize = deg + 1
    num_coop = s + neigh_coop
    share = (r * c) * num_coop / np.maximum(gsize, 1)
    if m_edges > 0:
        np.add.at(neigh_share, u, share[v])
        np.add.at(neigh_share, v, share[u])

    payoff = share + neigh_share - c * gsize * s
    return {u: float(payoff[idx[u]]) for u in nodes}



def fermi_update_independent(
    G: nx.Graph,
    strategies: Dict[int, int],
    payoffs: Dict[int, float],
    kappa: float,
    mu: float,
) -> Dict[int, int]:
    """Apply synchronous Fermi imitation to independently activated nodes."""
    if mu <= 0.0:
        return dict(strategies)
    if kappa <= 0:
        raise ValueError(f"kappa must be > 0; received {kappa}.")

    new_strategies = dict(strategies)
    for i in G.nodes():
        if random.random() >= mu:
            continue
        neigh = list(G.neighbors(i))
        if not neigh:
            continue
        j = random.choice(neigh)
        ui = float(payoffs.get(i, 0.0))
        uj = float(payoffs.get(j, 0.0))
        x = (ui - uj) / kappa
        try:
            p = 1.0 / (1.0 + math.exp(x))
        except OverflowError:
            p = 0.0 if x > 0 else 1.0
        if random.random() < p:
            new_strategies[int(i)] = int(strategies.get(int(j), 0))
    return new_strategies



def update_reputation(
    reputation: Dict[int, float],
    strategies_next: Dict[int, int],
    beta: float,
    alpha: float,
) -> Dict[int, float]:
    """Update reputation using R(t+1)=beta*R(t)+alpha*(2*S(t+1)-1)."""
    rep_next = dict(reputation)
    for i in list(rep_next.keys()):
        rep_next[i] = beta * float(rep_next[i]) + alpha * (2 * int(strategies_next.get(i, 0)) - 1)
    return rep_next



def _softmax_choice(candidates: List[int], reputation: Dict[int, float], gamma: float) -> int:
    xs = np.array([float(reputation.get(u, 0.0)) for u in candidates], dtype=np.float64)
    m = float(np.max(xs))
    logits = gamma * (xs - m)
    w = np.exp(logits)
    sw = float(np.sum(w))
    if (not np.isfinite(sw)) or sw <= 0.0:
        return int(random.choice(candidates))
    p = w / sw
    return int(np.random.choice(candidates, p=p))


def add_one_node_circle_growth(
    G: nx.Graph,
    reputation: Dict[int, float],
    m: int,
    gamma: float,
    eta: float,
) -> int:
    """Add one node and attach it using reputation-biased triadic-closure growth."""
    if not (0.0 <= float(eta) <= 1.0):
        raise ValueError(f"eta must be in [0, 1]; received {eta}.")

    if G.number_of_nodes() <= 0:
        new_node = 0
    else:
        cached_next = G.graph.get("_circle_growth_next_node_id")
        if cached_next is None or int(cached_next) in G:
            new_node = int(max(G.nodes())) + 1
        else:
            new_node = int(cached_next)
    G.graph["_circle_growth_next_node_id"] = int(new_node) + 1
    G.add_node(new_node)

    if m <= 0 or G.number_of_nodes() == 1:
        return int(new_node)

    connections: set[int] = set()

    candidates = list(set(G.nodes()) - {new_node})
    if not candidates:
        return int(new_node)

    j = _softmax_choice(candidates, reputation, gamma)
    G.add_edge(new_node, j)
    connections.add(int(j))
    last_connected = int(j)

    attempts = 0
    max_attempts = max(10, 2 * G.number_of_nodes())
    while len(connections) < m and attempts < max_attempts:
        attempts += 1

        candidates_global = list(set(G.nodes()) - connections - {new_node})
        if not candidates_global:
            break

        cand_neigh = set(G.neighbors(last_connected)) - connections - {new_node}

        if cand_neigh:
            if eta >= 1.0:
                choose_local = True
            elif eta <= 0.0:
                choose_local = False
            else:
                choose_local = (random.random() < float(eta))

            if choose_local:
                j = _softmax_choice(list(cand_neigh), reputation, gamma)
            else:
                j = _softmax_choice(candidates_global, reputation, gamma)
        else:
            j = _softmax_choice(candidates_global, reputation, gamma)

        j = int(j)
        if j in connections or j == new_node:
            continue

        G.add_edge(new_node, j)
        connections.add(j)
        last_connected = j

    return int(new_node)



def _fermi_prob(uj_minus_ui: float, kappa: float) -> float:
    """Return the Fermi imitation probability."""
    if kappa <= 0:
        raise ValueError(f"kappa must be > 0; received {kappa}.")
    x = -(float(uj_minus_ui)) / kappa
    try:
        return 1.0 / (1.0 + math.exp(x))
    except OverflowError:
        return 0.0 if x > 0 else 1.0


def expected_delta_cooperators_strategies(
    G: nx.Graph,
    strategies: Dict[int, int],
    payoffs: Dict[int, float],
    *,
    kappa: float,
    mu: float,
) -> float:
    """Compute the conditional expected change in the number of cooperators from strategy updating."""
    if mu <= 0.0:
        return 0.0

    delta_c = 0.0
    for i in G.nodes():
        deg = int(G.degree(i))
        if deg <= 0:
            continue
        i = int(i)
        si = int(strategies.get(i, 0))
        ui = float(payoffs.get(i, 0.0))

        ssum = 0.0
        for j in G.neighbors(i):
            j = int(j)
            sj = int(strategies.get(j, 0))
            if sj == si:
                continue
            uj = float(payoffs.get(j, 0.0))
            p = _fermi_prob(uj - ui, kappa)
            ssum += p * (sj - si)

        delta_c += (mu / float(deg)) * ssum

    return float(delta_c)



def compute_coop_ratio(G: nx.Graph, strategies: Dict[int, int]) -> float:
    n = G.number_of_nodes()
    if n == 0:
        return float("nan")
    return float(sum(int(strategies.get(v, 0)) for v in G.nodes()) / n)


def compute_avg_degree(G: nx.Graph) -> float:
    n = G.number_of_nodes()
    if n == 0:
        return float("nan")
    return float(2.0 * G.number_of_edges() / n)


class _IncrementalStructureStats:
    """Maintain exact incremental triangle, clustering, and shortest-path statistics during node-addition growth."""

    def __init__(self, G: nx.Graph, max_nodes: int, path_block_size: int = 256):
        self.n = int(G.number_of_nodes())
        self.max_nodes = max(int(max_nodes), self.n)
        self.path_block_size = max(32, int(path_block_size))

        self.node_to_idx: Dict[int, int] = {
            int(u): idx for idx, u in enumerate(G.nodes())
        }
        self.idx_to_node: List[int] = [int(u) for u in G.nodes()]

        self.degree = np.zeros(self.max_nodes, dtype=np.int32)
        self.triangles = np.zeros(self.max_nodes, dtype=np.int64)
        self.local_coeff = np.zeros(self.max_nodes, dtype=np.float64)

        tri0 = nx.triangles(G) if self.n > 0 else {}

        self.sum_ti = 0                         # sum_i T_i = 3T
        self.connected_triples = 0             # sum_i C(k_i, 2)
        self.participating_nodes = 0            # # {i: T_i > 0}
        self.local_sum = 0.0                    # sum_i C_i

        for u, deg in G.degree():
            u_int = int(u)
            idx = self.node_to_idx[u_int]
            k = int(deg)
            ti = int(tri0.get(u, 0))

            self.degree[idx] = k
            self.triangles[idx] = ti
            self.sum_ti += ti
            self.connected_triples += k * (k - 1) // 2

            if k >= 2:
                ci = 2.0 * ti / float(k * (k - 1))
            else:
                ci = 0.0
            self.local_coeff[idx] = ci
            self.local_sum += ci

            if ti > 0:
                self.participating_nodes += 1

        if self.max_nodes < np.iinfo(np.uint16).max:
            self.dist_dtype = np.uint16
            self.INF = int(np.iinfo(np.uint16).max)
            self.calc_dtype = np.uint32
        else:
            self.dist_dtype = np.uint32
            self.INF = int(np.iinfo(np.uint32).max)
            self.calc_dtype = np.uint64

        self.dist = np.full(
            (self.max_nodes, self.max_nodes),
            self.INF,
            dtype=self.dist_dtype,
        )

        self.ordered_reachable_pairs = 0
        self.ordered_distance_sum = 0

        if self.n > 0:
            for source, lengths in nx.all_pairs_shortest_path_length(G):
                si = self.node_to_idx[int(source)]
                self.dist[si, si] = 0
                for target, d in lengths.items():
                    ti = self.node_to_idx[int(target)]
                    self.dist[si, ti] = int(d)
                    if si != ti:
                        self.ordered_reachable_pairs += 1
                        self.ordered_distance_sum += int(d)

        self.is_connected = (
            self.n <= 1
            or self.ordered_reachable_pairs == self.n * (self.n - 1)
        )
        self._last_num_edges = int(G.number_of_edges())
        self._cached_metrics: Optional[Dict[str, float]] = None

    @staticmethod
    def _local_clustering_value(k: int, ti: int) -> float:
        if k < 2:
            return 0.0
        return 2.0 * float(ti) / float(k * (k - 1))

    def _find_added_node(self, G: nx.Graph) -> Optional[int]:
        """Locate the newly added node under one-node-per-step growth."""
        if G.number_of_nodes() != self.n + 1:
            return None

        if self.idx_to_node:
            candidate = int(self.idx_to_node[-1]) + 1
            if candidate in G and candidate not in self.node_to_idx:
                return candidate

        if G.number_of_nodes() > 0:
            candidate = int(max(G.nodes()))
            if candidate not in self.node_to_idx:
                return candidate

        for u in G.nodes():
            ui = int(u)
            if ui not in self.node_to_idx:
                return ui
        return None

    def _update_triangle_metrics_for_new_node(self, G: nx.Graph, new_node: int) -> None:
        """Update triangle and clustering statistics after one node is added."""
        old_n = self.n
        new_idx = old_n
        new_node = int(new_node)

        neighbors = [int(u) for u in G.neighbors(new_node)]
        old_neighbor_indices = [self.node_to_idx[u] for u in neighbors]
        d_new = len(neighbors)

        delta_tri_old: Dict[int, int] = {idx: 0 for idx in old_neighbor_indices}
        new_triangles = 0

        for a_pos in range(d_new):
            a = neighbors[a_pos]
            a_idx = old_neighbor_indices[a_pos]
            for b_pos in range(a_pos + 1, d_new):
                b = neighbors[b_pos]
                if G.has_edge(a, b):
                    b_idx = old_neighbor_indices[b_pos]
                    new_triangles += 1
                    delta_tri_old[a_idx] += 1
                    delta_tri_old[b_idx] += 1

        for idx in old_neighbor_indices:
            old_k = int(self.degree[idx])
            old_ti = int(self.triangles[idx])
            old_ci = float(self.local_coeff[idx])

            new_k = old_k + 1
            add_ti = int(delta_tri_old.get(idx, 0))
            new_ti = old_ti + add_ti
            new_ci = self._local_clustering_value(new_k, new_ti)

            # C(k+1,2)-C(k,2)=k
            self.connected_triples += old_k
            self.degree[idx] = new_k
            self.triangles[idx] = new_ti
            self.local_coeff[idx] = new_ci
            self.local_sum += new_ci - old_ci

            if old_ti == 0 and new_ti > 0:
                self.participating_nodes += 1

        self.node_to_idx[new_node] = new_idx
        self.idx_to_node.append(new_node)
        self.degree[new_idx] = d_new
        self.triangles[new_idx] = int(new_triangles)

        new_ci = self._local_clustering_value(d_new, int(new_triangles))
        self.local_coeff[new_idx] = new_ci
        self.local_sum += new_ci

        self.connected_triples += d_new * (d_new - 1) // 2
        self.sum_ti += 3 * int(new_triangles)

        if new_triangles > 0:
            self.participating_nodes += 1

    def _initialise_from_graph_again(self, G: nx.Graph) -> None:
        """Rebuild all incremental statistics from the current graph as a fallback."""
        rebuilt = _IncrementalStructureStats(
            G,
            max_nodes=self.max_nodes,
            path_block_size=self.path_block_size,
        )
        self.__dict__.update(rebuilt.__dict__)

    def _new_node_distances(self, neighbor_indices: List[int], old_n: int) -> np.ndarray:
        """Compute exact shortest-path distances from a newly added node to all existing nodes."""
        if not neighbor_indices:
            return np.full(old_n, self.INF, dtype=self.dist_dtype)

        old_view = self.dist[:old_n, :old_n]

        if self.is_connected:
            if len(neighbor_indices) == 1:
                base = old_view[neighbor_indices[0], :].copy()
            else:
                base = np.min(old_view[np.asarray(neighbor_indices, dtype=np.intp), :], axis=0)
            return (base + np.array(1, dtype=self.dist_dtype)).astype(self.dist_dtype, copy=False)

        best = np.full(old_n, self.INF, dtype=self.calc_dtype)
        for idx in neighbor_indices:
            row = old_view[idx, :].astype(self.calc_dtype, copy=False)
            cand = np.where(row == self.INF, self.INF, row + 1)
            np.minimum(best, cand, out=best)

        best = np.minimum(best, self.INF)
        return best.astype(self.dist_dtype, copy=False)

    def _old_pair_distances_cannot_improve(
        self,
        neighbor_indices: List[int],
        old_n: int,
    ) -> bool:
        """Check whether adding the new node cannot shorten any existing-node pair distance."""
        if len(neighbor_indices) <= 1:
            return True
        if not self.is_connected:
            return False

        idx = np.asarray(neighbor_indices, dtype=np.intp)
        pair_dist = self.dist[np.ix_(idx, idx)]
        return bool(np.all(pair_dist <= 2))

    def _update_path_metrics_for_new_node(self, G: nx.Graph, new_node: int) -> None:
        """Update exact all-pairs shortest-path statistics after one node is added."""
        old_n = self.n
        new_idx = old_n
        neighbors = [int(u) for u in G.neighbors(new_node)]
        neighbor_indices = [self.node_to_idx[u] for u in neighbors]

        dnew = self._new_node_distances(neighbor_indices, old_n)
        old_dist = self.dist[:old_n, :old_n]

        connected_fast_path = self.is_connected and bool(neighbor_indices)
        skip_old_pair_update = (
            connected_fast_path
            and self._old_pair_distances_cannot_improve(neighbor_indices, old_n)
        )

        if connected_fast_path and not skip_old_pair_update:
            dnew_calc = dnew.astype(self.calc_dtype, copy=False)

            for r0 in range(0, old_n, self.path_block_size):
                r1 = min(old_n, r0 + self.path_block_size)
                current = old_dist[r0:r1, :]

                before_sum = int(np.sum(current, dtype=np.uint64))

                candidate = (
                    dnew_calc[r0:r1, None]
                    + dnew_calc[None, :]
                ).astype(self.dist_dtype, copy=False)

                np.minimum(current, candidate, out=current)

                after_sum = int(np.sum(current, dtype=np.uint64))
                self.ordered_distance_sum += after_sum - before_sum

        elif not connected_fast_path:
            dnew_calc = dnew.astype(self.calc_dtype, copy=False)

            for r0 in range(0, old_n, self.path_block_size):
                r1 = min(old_n, r0 + self.path_block_size)
                current = old_dist[r0:r1, :]

                left = dnew_calc[r0:r1, None]
                right = dnew_calc[None, :]
                candidate = left + right
                candidate = np.where(candidate >= self.INF, self.INF, candidate)

                improve = candidate < current
                if np.any(improve):
                    rows, cols = np.nonzero(improve)
                    old_vals = current[rows, cols].astype(self.calc_dtype, copy=False)
                    new_vals = candidate[rows, cols].astype(self.calc_dtype, copy=False)

                    old_finite = old_vals < self.INF
                    newly_reachable = ~old_finite

                    if np.any(old_finite):
                        self.ordered_distance_sum += (
                            int(np.sum(new_vals[old_finite], dtype=np.uint64))
                            - int(np.sum(old_vals[old_finite], dtype=np.uint64))
                        )

                    if np.any(newly_reachable):
                        self.ordered_reachable_pairs += int(np.count_nonzero(newly_reachable))
                        self.ordered_distance_sum += int(
                            np.sum(new_vals[newly_reachable], dtype=np.uint64)
                        )

                    current[rows, cols] = new_vals.astype(self.dist_dtype, copy=False)

        self.dist[new_idx, new_idx] = 0
        self.dist[new_idx, :old_n] = dnew
        self.dist[:old_n, new_idx] = dnew

        finite_new = dnew < self.INF
        finite_count = int(np.count_nonzero(finite_new))
        if finite_count > 0:
            finite_sum = int(np.sum(dnew[finite_new], dtype=np.uint64))
            self.ordered_reachable_pairs += 2 * finite_count
            self.ordered_distance_sum += 2 * finite_sum

        new_n = old_n + 1
        self.is_connected = (
            new_n <= 1
            or self.ordered_reachable_pairs == new_n * (new_n - 1)
        )

    def update_and_get(self, G: nx.Graph) -> Dict[str, float]:
        """Synchronize the incremental statistics with the current graph and return structural metrics."""
        current_n = int(G.number_of_nodes())

        if current_n == self.n:
            return self.current_metrics()

        if current_n == self.n + 1:
            new_node = self._find_added_node(G)
            if new_node is not None:
                self._update_triangle_metrics_for_new_node(G, new_node)
                self._update_path_metrics_for_new_node(G, new_node)
                self.n = current_n
                self._last_num_edges += int(G.degree(new_node))
                self._cached_metrics = None
                return self.current_metrics()

        self._initialise_from_graph_again(G)
        return self.current_metrics()

    def current_metrics(self) -> Dict[str, float]:
        if self._cached_metrics is not None:
            return self._cached_metrics

        n = int(self.n)
        if n <= 0:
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
        local_sum_for_output = 0.0
        for idx in range(n):
            local_sum_for_output += float(self.local_coeff[idx])
        local_clustering = float(local_sum_for_output / float(n))
        triangle_participation = float(self.participating_nodes / float(n))
        avg_triangles_per_node = float(self.sum_ti / float(n))

        required_ordered_pairs = n * (n - 1)
        if n <= 1:
            avg_path_length = 0.0
        elif self.ordered_reachable_pairs != required_ordered_pairs:
            avg_path_length = float("nan")
        else:
            avg_path_length = float(
                self.ordered_distance_sum / float(required_ordered_pairs)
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


def compute_triangle_structure_metrics(G: nx.Graph) -> Dict[str, float]:
    """Compute triangle-based structural metrics directly from the graph."""
    n = int(G.number_of_nodes())
    if n == 0:
        return {
            "triangle_count": 0.0,
            "global_clustering": 0.0,
            "local_clustering": 0.0,
            "triangle_participation": 0.0,
            "avg_triangles_per_node": 0.0,
        }

    tri_per_node = nx.triangles(G)
    sum_ti = int(sum(int(v) for v in tri_per_node.values()))
    triangle_count = float(sum_ti / 3.0)

    connected_triples = 0.0
    local_sum = 0.0
    participating_nodes = 0

    for i, degree in G.degree():
        k_i = int(degree)
        t_i = int(tri_per_node.get(i, 0))
        connected_triples += k_i * (k_i - 1) / 2.0
        if k_i >= 2:
            local_sum += 2.0 * t_i / (k_i * (k_i - 1))
        if t_i > 0:
            participating_nodes += 1

    global_clustering = (
        3.0 * triangle_count / connected_triples
        if connected_triples > 0.0
        else 0.0
    )

    return {
        "triangle_count": triangle_count,
        "global_clustering": float(global_clustering),
        "local_clustering": float(local_sum / float(n)),
        "triangle_participation": float(participating_nodes / float(n)),
        "avg_triangles_per_node": float(sum_ti / float(n)),
    }


def compute_avg_path_length(G: nx.Graph) -> float:
    """Compute average shortest-path length for a connected graph."""
    n = int(G.number_of_nodes())
    if n <= 1:
        return 0.0
    if not nx.is_connected(G):
        return float("nan")
    return float(nx.average_shortest_path_length(G))


def degree_count_dict(G: nx.Graph) -> Dict[int, int]:
    """Return degree frequencies as {degree: node_count}."""
    return dict(Counter(int(d) for _, d in G.degree()))


def list_triangles(G: nx.Graph) -> List[Tuple[int, int, int]]:
    """List all unique undirected triangles."""
    nodes = sorted(int(u) for u in G.nodes())
    neigh = {u: set(int(x) for x in G.neighbors(u)) for u in nodes}
    tris: List[Tuple[int, int, int]] = []
    for u in nodes:
        for v in (x for x in neigh[u] if x > u):
            common = neigh[u] & neigh[v]
            for w in (x for x in common if x > v):
                tris.append((u, v, w))
    return tris


def triangles_created_by_new_node(G: nx.Graph, new_node: int) -> List[Tuple[int, int, int]]:
    """Return triangles created by adding the specified new node."""
    new_node = int(new_node)
    neigh = sorted(int(x) for x in G.neighbors(new_node))
    tris: List[Tuple[int, int, int]] = []
    for i in range(len(neigh)):
        a = neigh[i]
        for j in range(i + 1, len(neigh)):
            b = neigh[j]
            if G.has_edge(a, b):
                u, v, w = sorted((new_node, a, b))
                tris.append((u, v, w))
    return tris



def _to_adj_df(G: nx.Graph) -> pd.DataFrame:
    nodes = sorted(int(n) for n in G.nodes())
    A = nx.to_pandas_adjacency(G.subgraph(nodes), dtype=int)
    A.index = A.index.astype(int)
    A.columns = A.columns.astype(int)
    return A


def _export_micro_snapshot(micro_root: str, t: int, G: nx.Graph, strategies: Dict[int, int], reputation: Dict[int, float]) -> None:
    """Export adjacency, strategy, and reputation snapshots for one time step."""
    moment_dir = os.path.join(micro_root, f"t={int(t)}")
    _ensure_dir(moment_dir)

    _to_adj_df(G).to_csv(os.path.join(moment_dir, "adjacency_matrix.csv"), index=False)

    nodes = sorted(int(n) for n in G.nodes())
    pd.DataFrame({
        "node": nodes,
        "strategy": [int(strategies.get(n, 0)) for n in nodes],
    }).to_csv(os.path.join(moment_dir, "strategies.csv"), index=False)

    pd.DataFrame({
        "node": nodes,
        "reputation": [float(reputation.get(n, 0.0)) for n in nodes],
    }).to_csv(os.path.join(moment_dir, "reputation.csv"), index=False)



def simulate_evolution(
    *,
    T: int,
    lam: float,
    m: int,
    r: float,
    c: float,
    kappa: float,
    beta: float,
    mu: float,
    alpha: float,
    gamma: float,
    eta: float,
    adj_path: str,
    strat_path: str,
    seed: Optional[int] = None,
    record_micro: bool = False,
    micro_snapshot_ts: Optional[List[int]] = None,
    micro_target_run: int = 0,
    out_dir: Optional[str] = None,
    run_idx: Optional[int] = None,
    record_degree_distribution: bool = False,
    degree_snapshot_ts: Optional[List[int]] = None,
    record_theory_coop: bool = False,
    record_structure: Optional[bool] = None,
    record_game: Optional[bool] = None,
    record_other_macro: Optional[bool] = None,
    **_ignored,
) -> Dict[str, Any]:
    """Run one R-TCN-PGG simulation and return the requested time-series outputs."""

    if seed is not None:
        random.seed(int(seed))
        np.random.seed(int(seed))

    if not (0.0 <= lam <= 1.0):
        raise ValueError(f"lam must be in [0, 1]; received {lam}.")
    if gamma < 0:
        raise ValueError(f"gamma must be >= 0; received {gamma}.")
    if not (0.0 <= eta <= 1.0):
        raise ValueError(f"eta must be in [0, 1]; received {eta}.")
    if not (0.0 <= beta < 1.0):
        raise ValueError(f"beta must be in [0, 1); received {beta}.")
    if alpha < 0:
        raise ValueError(f"alpha must be >= 0; received {alpha}.")
    if kappa <= 0:
        raise ValueError(f"kappa must be > 0; received {kappa}.")
    if not (0.0 <= mu <= 1.0):
        raise ValueError(f"mu must be in [0, 1]; received {mu}.")

    adj_df = _read_adjacency_safely(adj_path)
    G = nx.from_pandas_adjacency(adj_df)
    G.remove_edges_from(nx.selfloop_edges(G))

    strat_df = pd.read_csv(strat_path)
    if not {"node", "strategy"}.issubset(strat_df.columns):
        raise ValueError(f"Strategy file must contain columns 'node' and 'strategy': {strat_path}")
    strategies: Dict[int, int] = {int(k): int(v) for k, v in strat_df.set_index("node")["strategy"].to_dict().items()}

    strategies = {int(u): int(strategies.get(int(u), 0)) for u in G.nodes()}

    
    A = _reputation_bound(alpha, beta)
    rep_low, rep_high = -A, A

    rng = np.random.default_rng(int(seed)) if (seed is not None) else np.random.default_rng()

    nodes0 = [int(u) for u in G.nodes()]
    rep0 = rng.normal(0.0, 1.0, size=len(nodes0))
    rep0 = np.clip(rep0, rep_low, rep_high)
    reputation: Dict[int, float] = {nodes0[i]: float(rep0[i]) for i in range(len(nodes0))}

    do_micro = bool(record_micro) and (out_dir is not None) and (run_idx is not None) and (int(run_idx) == int(micro_target_run))
    micro_snapshot_ts_set = set(int(x) for x in (micro_snapshot_ts or []))
    micro_root = None
    growth_triangles_rows: List[Dict[str, int]] = []

    if do_micro:
        micro_root = os.path.join(out_dir, "micro", f"run{micro_target_run}")
        _ensure_dir(micro_root)

        init_tris = list_triangles(G)
        pd.DataFrame(init_tris, columns=["u", "v", "w"]).to_csv(
            os.path.join(micro_root, "initial_triangles.csv"), index=False
        )

    degree_snapshot_ts_set = set(int(x) for x in (degree_snapshot_ts or []))
    degree_distributions: Dict[int, Dict[int, int]] = {}

    structure_stats_tracker = _IncrementalStructureStats(
        G,
        max_nodes=int(G.number_of_nodes()) + int(T),
    )

    edge_count = int(G.number_of_edges())

    series: Dict[str, List[float]] = {k: [] for k in SUMMARY_METRICS}

    theory_coop_ratio: List[float] = []

    # ============================================================
    # ============================================================

    for t in range(int(T) + 1):
        coop_ratio_after_growth: Optional[float] = None

        if t >= 1:
            if random.random() < lam:
                old_nodes = int(G.number_of_nodes())
                old_cooperators = sum(int(strategies.get(v, 0)) for v in G.nodes())
                rho_t = float(old_cooperators / old_nodes) if old_nodes > 0 else float("nan")

                new_node = add_one_node_circle_growth(G, reputation, m=m, gamma=gamma, eta=eta)
                edge_count += int(G.degree(new_node))

                new_strategy = 1 if random.random() < float(rho_t) else 0
                strategies[int(new_node)] = int(new_strategy)
                reputation[int(new_node)] = float(np.clip(rng.normal(0.0, 1.0), rep_low, rep_high))
                coop_ratio_after_growth = float(
                    (old_cooperators + int(new_strategy)) / float(old_nodes + 1)
                )

                if do_micro:
                    tris_new = triangles_created_by_new_node(G, int(new_node))
                    for (u, v, w) in tris_new:
                        growth_triangles_rows.append({
                            "t": int(t),
                            "new_node": int(new_node),
                            "u": int(u),
                            "v": int(v),
                            "w": int(w),
                        })

        coop_ratio = (
            float(coop_ratio_after_growth)
            if coop_ratio_after_growth is not None
            else compute_coop_ratio(G, strategies)
        )
        avg_rep = float(np.mean([float(reputation.get(int(u), 0.0)) for u in G.nodes()])) if G.number_of_nodes() > 0 else float("nan")
        n_nodes_int = int(G.number_of_nodes())
        avg_deg = (2.0 * float(edge_count) / float(n_nodes_int)) if n_nodes_int > 0 else float("nan")
        n_nodes = float(n_nodes_int)

        structure_metrics = structure_stats_tracker.update_and_get(G)

        series["coop_ratio"].append(float(coop_ratio))
        series["avg_reputation"].append(float(avg_rep))
        series["avg_degree"].append(float(avg_deg))
        series["num_nodes"].append(float(n_nodes))
        series["triangle_count"].append(float(structure_metrics["triangle_count"]))
        series["global_clustering"].append(float(structure_metrics["global_clustering"]))
        series["local_clustering"].append(float(structure_metrics["local_clustering"]))
        series["triangle_participation"].append(float(structure_metrics["triangle_participation"]))
        series["avg_path_length"].append(float(structure_metrics["avg_path_length"]))
        series["avg_triangles_per_node"].append(float(structure_metrics["avg_triangles_per_node"]))

        if record_degree_distribution and (t in degree_snapshot_ts_set):
            degree_distributions[int(t)] = degree_count_dict(G)

        if do_micro and (t in micro_snapshot_ts_set) and (micro_root is not None):
            _export_micro_snapshot(micro_root, t, G, strategies, reputation)

        if t >= int(T):
            break

        pay_t = public_goods_game_fast(G, strategies, r, c)

        if record_theory_coop:
            if not theory_coop_ratio:
                theory_coop_ratio.append(float(coop_ratio))

            delta_c = expected_delta_cooperators_strategies(G, strategies, pay_t, kappa=kappa, mu=mu)

            N_t = int(G.number_of_nodes())
            if N_t > 0:
                lam_eff = 0.0 if t == 0 else float(lam)
                factor = (N_t - lam_eff + 1.0) / (float(N_t) * float(N_t + 1))
                rho_th_next = float(coop_ratio) + factor * float(delta_c)
            else:
                rho_th_next = float("nan")
            theory_coop_ratio.append(float(rho_th_next))

        strategies_next = fermi_update_independent(G, strategies, pay_t, kappa=kappa, mu=mu)

        reputation_next = update_reputation(reputation, strategies_next, beta=beta, alpha=alpha)

        strategies = strategies_next
        reputation = reputation_next

    if do_micro and micro_root is not None:
        pd.DataFrame(growth_triangles_rows).to_csv(
            os.path.join(micro_root, "growth_triangles.csv"), index=False
        )

    deg_cnt = Counter(int(d) for _, d in G.degree())
    return {
        "series": {k: list(v) for k, v in series.items()},
        "theory_coop_ratio": list(theory_coop_ratio) if record_theory_coop else [],
        "degree_distributions": dict(degree_distributions) if record_degree_distribution else {},
        "final_num_nodes": int(G.number_of_nodes()),
        "final_degree_counts": dict(deg_cnt),
    }



def _one_run_task(kwargs: Dict[str, Any]) -> Dict[str, Any]:
    return simulate_evolution(**kwargs)


def monte_carlo_simulation(
    *,
    num_runs: int,
    T: int,
    lam: float,
    m: int,
    r: float,
    c: float,
    kappa: float,
    beta: float,
    mu: float,
    alpha: float,
    gamma: float,
    eta: float,
    adj_path: str,
    strat_path: str,
    out_dir: str,
    seed: Optional[int] = None,
    n_jobs: int = 1,
    record_micro: bool = False,
    micro_snapshot_ts: Optional[List[int]] = None,
    micro_target_run: int = 0,
    record_degree_distribution: bool = False,
    degree_snapshot_ts: Optional[List[int]] = None,
    record_theory_coop: bool = False,
    **_ignored,
) -> Dict[str, Any]:
    """Run repeated R-TCN-PGG simulations and export aggregated outputs."""

    _ensure_dir(out_dir)
    macro_root = os.path.join(out_dir, "macro")
    _ensure_dir(macro_root)

    if record_theory_coop:
        theory_root = os.path.join(out_dir, "theory")
        _ensure_dir(theory_root)

    all_runs_series: Dict[str, List[List[float]]] = {k: [] for k in SUMMARY_METRICS}
    theory_runs: List[List[float]] = []

    task_kwargs: List[Dict[str, Any]] = []
    for run_idx in range(int(num_runs)):
        run_seed = None
        if seed is not None:
            run_seed = int(seed) + 7919 * int(run_idx)
        task_kwargs.append(dict(
            T=T,
            lam=lam,
            m=m,
            r=r,
            c=c,
            kappa=kappa,
            beta=beta,
            mu=mu,
            alpha=alpha,
            gamma=gamma,
            eta=eta,
            adj_path=adj_path,
            strat_path=strat_path,
            seed=run_seed,
            record_micro=record_micro,
            micro_snapshot_ts=micro_snapshot_ts,
            micro_target_run=micro_target_run,
            record_degree_distribution=record_degree_distribution,
            degree_snapshot_ts=degree_snapshot_ts,
            record_theory_coop=record_theory_coop,
            out_dir=out_dir,
            run_idx=run_idx,
        ))

    real_jobs = max(1, min(int(n_jobs or 1), int(num_runs)))
    if real_jobs > 1:
        with ProcessPoolExecutor(max_workers=real_jobs) as ex:
            futures = {ex.submit(_one_run_task, kw): i for i, kw in enumerate(task_kwargs)}
            results: List[Optional[Dict[str, Any]]] = [None] * int(num_runs)
            for fut in as_completed(futures):
                idx = futures[fut]
                results[idx] = fut.result()
    else:
        results = [simulate_evolution(**kw) for kw in task_kwargs]

    for res in results:
        if res is None:
            continue
        series = res["series"]
        for key in SUMMARY_METRICS:
            all_runs_series[key].append(series.get(key, []))
        if record_theory_coop:
            theory_runs.append(list(res.get("theory_coop_ratio", [])))

    _export_macro_model_details(all_runs_series, macro_root)

    if record_degree_distribution:
        _export_degree_distributions(results, out_dir, degree_snapshot_ts)

    if record_theory_coop:
        theory_root = os.path.join(out_dir, "theory")
        df_th = _merge_runs_timeseries(theory_runs)
        df_th.to_csv(os.path.join(theory_root, "theory_detials.csv"), index=False)

        mc_runs = all_runs_series.get("coop_ratio", [])
        diff_runs: List[List[float]] = []
        for th, mc in zip(theory_runs, mc_runs):
            t_max = max(len(th), len(mc))
            th_arr = np.full(t_max, np.nan, dtype=float)
            mc_arr = np.full(t_max, np.nan, dtype=float)
            th_arr[: len(th)] = np.asarray(th, dtype=float)
            mc_arr[: len(mc)] = np.asarray(mc, dtype=float)
            diff_runs.append(list(th_arr - mc_arr))
        df_diff = _merge_runs_timeseries(diff_runs)
        df_diff.to_csv(os.path.join(theory_root, "diff_details.csv"), index=False)

    return {
        "all_runs_series": all_runs_series,
    }



def summarize_param_to_csv_and_excel(
    out_dir_net: str,
    param_name: str,
    param_labels: List[str],
    metrics_keys: Optional[List[str]] = None,
    make_excel: bool = True,
    macro_subdir: str = os.path.join("macro", "model_details"),
    summary_dir_name: Optional[str] = None,
) -> None:
    """Merge average time series across parameter settings and optionally write an Excel workbook."""
    metrics_keys = metrics_keys or SUMMARY_METRICS
    summary_dir = os.path.join(out_dir_net, summary_dir_name or f"{param_name}_summary")
    _ensure_dir(summary_dir)

    for legacy_name in LEGACY_METRIC_FILES:
        legacy_path = os.path.join(summary_dir, legacy_name)
        if os.path.exists(legacy_path):
            os.remove(legacy_path)

    merged_tables: Dict[str, pd.DataFrame] = {}
    for metric_key in metrics_keys:
        if metric_key not in METRIC_FILE_MAP:
            continue
        fname = METRIC_FILE_MAP[metric_key]
        merged_df = None
        for label in param_labels:
            fpath = os.path.join(out_dir_net, label, macro_subdir, fname)
            if not os.path.exists(fpath):
                continue
            df = pd.read_csv(fpath, usecols=["t", "average"]).rename(columns={"average": label})
            merged_df = df if merged_df is None else pd.merge(merged_df, df, on="t", how="outer")
        if merged_df is not None:
            merged_df = merged_df.sort_values("t").reset_index(drop=True)
            merged_tables[metric_key] = merged_df
            merged_df.to_csv(os.path.join(summary_dir, fname), index=False)

    theory_coop_merged: Optional[pd.DataFrame] = None
    for label in param_labels:
        fpath = os.path.join(out_dir_net, label, "theory", "theory_detials.csv")
        if not os.path.exists(fpath):
            continue
        df = pd.read_csv(fpath, usecols=["t", "average"]).rename(columns={"average": label})
        theory_coop_merged = df if theory_coop_merged is None else pd.merge(theory_coop_merged, df, on="t", how="outer")
    if theory_coop_merged is not None:
        theory_coop_merged = theory_coop_merged.sort_values("t").reset_index(drop=True)
        theory_coop_merged.to_csv(os.path.join(summary_dir, "theory_coop.csv"), index=False)

    theory_diff_merged: Optional[pd.DataFrame] = None
    for label in param_labels:
        fpath = os.path.join(out_dir_net, label, "theory", "diff_details.csv")
        if not os.path.exists(fpath):
            continue
        df = pd.read_csv(fpath, usecols=["t", "average"]).rename(columns={"average": label})
        theory_diff_merged = df if theory_diff_merged is None else pd.merge(theory_diff_merged, df, on="t", how="outer")
    if theory_diff_merged is not None:
        theory_diff_merged = theory_diff_merged.sort_values("t").reset_index(drop=True)
        theory_diff_merged.to_csv(os.path.join(summary_dir, "theory_diff.csv"), index=False)

    if make_excel and (merged_tables or theory_coop_merged is not None or theory_diff_merged is not None):
        xlsx_path = os.path.join(summary_dir, f"{param_name}_summary.xlsx")
        writer = None
        for engine in ("openpyxl", "xlsxwriter"):
            try:
                writer = pd.ExcelWriter(xlsx_path, engine=engine)
                break
            except Exception:
                writer = None
        if writer is None:
            print(f"[WARN] openpyxl/xlsxwriter is not installed; skipping Excel export: {xlsx_path}")
            return
        with writer:
            for metric_key, df in merged_tables.items():
                sheet_name = METRIC_FILE_MAP[metric_key].replace(".csv", "")[:31]
                df.to_excel(writer, sheet_name=sheet_name, index=False)
            if theory_coop_merged is not None:
                theory_coop_merged.to_excel(writer, sheet_name="theory_coop"[:31], index=False)
            if theory_diff_merged is not None:
                theory_diff_merged.to_excel(writer, sheet_name="theory_diff"[:31], index=False)


def run_param_sweep(
    *,
    param_name: str,
    param_values: list,
    networks: List[dict],
    base_data_dir: str,
    root_out: str,
    fixed_sim_args: dict,
    label_format: str | None = None,
    per_value_kwargs_injector=None,
    metrics_keys: Optional[List[str]] = None,
    also_excel: bool = True,
) -> None:
    """Run a generic parameter sweep over the configured initial networks."""
    root_out_dir = root_out.format(param=param_name) if "{" in root_out else root_out
    _ensure_dir(root_out_dir)
    if metrics_keys is None:
        metrics_keys = SUMMARY_METRICS

    def _default_injector(v):
        return {param_name: v}

    injector = per_value_kwargs_injector or _default_injector

    for net in networks:
        net_name = net["name"]
        out_dir_net = os.path.join(root_out_dir, net_name)
        _ensure_dir(out_dir_net)

        labels: List[str] = []
        for value in param_values:
            label = _format_param_label(param_name, value, label_format=label_format)
            labels.append(label)

            adj_path = _build_path_from_template(base_data_dir, net["adj_template"], net_name, value)
            strat_path = _build_path_from_template(base_data_dir, net["strat_template"], net_name, value)

            out_dir = os.path.join(out_dir_net, label)
            _ensure_dir(out_dir)

            sim_kwargs = dict(fixed_sim_args)
            sim_kwargs.update(injector(value))
            sim_kwargs.update({"adj_path": adj_path, "strat_path": strat_path, "out_dir": out_dir})

            monte_carlo_simulation(**sim_kwargs)

        summarize_param_to_csv_and_excel(
            out_dir_net,
            param_name,
            labels,
            metrics_keys=metrics_keys,
            make_excel=also_excel,
            macro_subdir=os.path.join("macro", "model_details"),
            summary_dir_name=f"{param_name}_summary",
        )
