"""R-TCN-PGG simulation utilities with a transient edge-rewiring control."""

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

try:
    from numba import njit
    NUMBA_AVAILABLE = True
except Exception:
    njit = None
    NUMBA_AVAILABLE = False


def _reputation_bound(alpha: float, beta: float) -> float:

    if alpha <= 0.0:
        return 0.0
    return float(alpha / (1.0 - beta))


def _sample_trunc_norm_0_1(low: float, high: float, size: int, rng: np.random.Generator) -> np.ndarray:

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

        m_edges = G.number_of_edges()
        if m_edges == 0:
            deg = np.zeros(N, dtype=np.int32)
            neigh_coop = np.zeros(N, dtype=np.float64)
            neigh_share = np.zeros(N, dtype=np.float64)
        else:
            edges = np.fromiter((x for uv in G.edges() for x in uv), dtype=np.int64, count=2 * m_edges)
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

    m_edges = G.number_of_edges()
    if m_edges == 0:
        deg = np.zeros(N, dtype=np.int32)
        neigh_coop = np.zeros(N, dtype=np.float64)
        neigh_share = np.zeros(N, dtype=np.float64)
    else:
        e = np.array([(idx[u], idx[v]) for u, v in G.edges()], dtype=np.int64)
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

    if mu <= 0.0:
        return dict(strategies)
    if kappa <= 0:
        raise ValueError(f"kappa must be > 0; received {kappa}")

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

    if not (0.0 <= float(eta) <= 1.0):
        raise ValueError(f"eta must be in [0, 1]; received {eta}")

    new_node = (max(G.nodes()) + 1) if G.number_of_nodes() > 0 else 0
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


def _pick_rewire_target(
    H: nx.Graph,
    anchor: int,
    old_neighbor: int,
    nodes: List[int],
    rng_rewire: random.Random,
) -> Optional[int]:

    n = len(nodes)
    if n <= 2:
        return None

    anchor = int(anchor)
    old_neighbor = int(old_neighbor)

    anchor_adj = H._adj[anchor]
    anchor_degree = len(anchor_adj)
    if anchor_degree >= n - 1:
        return None

    max_tries = min(max(16, 2 * anchor_degree + 8), max(16, 2 * n))
    for _ in range(max_tries):
        w = int(nodes[rng_rewire.randrange(n)])
        if w == anchor or w == old_neighbor:
            continue
        if w in anchor_adj:
            continue
        return w

    candidates = [
        int(w)
        for w in nodes
        if int(w) != anchor
        and int(w) != old_neighbor
        and int(w) not in anchor_adj
    ]
    if not candidates:
        return None
    return int(candidates[rng_rewire.randrange(len(candidates))])


def make_rewired_pgg_network(
    G_base: nx.Graph,
    theta: float,
    rng_rewire: random.Random,
) -> nx.Graph:
    """Create the temporary same-N/same-E rewired network used in the current round."""

    theta = float(theta)
    if not (0.0 <= theta <= 1.0):
        raise ValueError(f"theta must be in [0, 1]; received {theta}")

    if theta <= 0.0 or G_base.number_of_edges() <= 0 or G_base.number_of_nodes() <= 2:
        return G_base

    nodes = [int(u) for u in G_base.nodes()]
    original_edges = [(int(u), int(v)) for u, v in G_base.edges()]

    H = nx.Graph()
    H.add_nodes_from(nodes)
    H.add_edges_from(original_edges)

    for u, v in original_edges:

        if theta < 1.0 and rng_rewire.random() >= theta:
            continue

        if v not in H._adj[u]:
            continue

        if rng_rewire.random() < 0.5:
            endpoint_orders = ((u, v), (v, u))
        else:
            endpoint_orders = ((v, u), (u, v))

        rewired = False
        for anchor, old_neighbor in endpoint_orders:
            new_target = _pick_rewire_target(
                H,
                anchor=int(anchor),
                old_neighbor=int(old_neighbor),
                nodes=nodes,
                rng_rewire=rng_rewire,
            )
            if new_target is None:
                continue

            H.remove_edge(int(anchor), int(old_neighbor))
            H.add_edge(int(anchor), int(new_target))
            rewired = True
            break

        if not rewired:
            continue

    return H


def _fermi_prob(uj_minus_ui: float, kappa: float) -> float:

    if kappa <= 0:
        raise ValueError(f"kappa must be > 0; received {kappa}")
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

        self.sum_ti = 0
        self.connected_triples = 0
        self.participating_nodes = 0
        self.local_sum = 0.0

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

        if G.number_of_nodes() != self.n + 1:
            return None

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

        rebuilt = _IncrementalStructureStats(
            G,
            max_nodes=self.max_nodes,
            path_block_size=self.path_block_size,
        )
        self.__dict__.update(rebuilt.__dict__)

    def _new_node_distances(self, neighbor_indices: List[int], old_n: int) -> np.ndarray:

        if not neighbor_indices:
            return np.full(old_n, self.INF, dtype=self.dist_dtype)

        best = np.full(old_n, self.INF, dtype=self.calc_dtype)
        old_view = self.dist[:old_n, :old_n]

        for idx in neighbor_indices:
            row = old_view[idx, :].astype(self.calc_dtype, copy=False)
            cand = np.where(
                row == self.INF,
                self.INF,
                row + 1,
            )
            np.minimum(best, cand, out=best)

        best = np.minimum(best, self.INF)
        return best.astype(self.dist_dtype, copy=False)

    def _update_path_metrics_for_new_node(self, G: nx.Graph, new_node: int) -> None:

        old_n = self.n
        new_idx = old_n
        neighbors = [int(u) for u in G.neighbors(new_node)]
        neighbor_indices = [self.node_to_idx[u] for u in neighbors]

        dnew = self._new_node_distances(neighbor_indices, old_n)
        old_dist = self.dist[:old_n, :old_n]

        connected_fast_path = self.is_connected and bool(neighbor_indices)

        if connected_fast_path:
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

        else:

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

        current_n = int(G.number_of_nodes())
        current_e = int(G.number_of_edges())

        if current_n == self.n and current_e == self._last_num_edges:

            return self.current_metrics()

        if current_n == self.n + 1:
            new_node = self._find_added_node(G)
            if new_node is not None:

                self._update_triangle_metrics_for_new_node(G, new_node)
                self._update_path_metrics_for_new_node(G, new_node)
                self.n = current_n
                self._last_num_edges = current_e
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

        if n <= 1 or self.ordered_reachable_pairs <= 0:
            avg_path_length = 0.0
        else:
            avg_path_length = float(
                self.ordered_distance_sum / float(self.ordered_reachable_pairs)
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


def _graph_to_sorted_csr(G: nx.Graph) -> Tuple[np.ndarray, np.ndarray]:

    n = int(G.number_of_nodes())
    indptr = np.empty(n + 1, dtype=np.int64)
    indptr[0] = 0
    if n == 0:
        return indptr, np.empty(0, dtype=np.int32)

    nodes = list(G.nodes())
    contiguous = all(int(u) == i for i, u in enumerate(nodes))

    if contiguous:
        for i in range(n):
            indptr[i + 1] = indptr[i] + len(G._adj[i])
        indices = np.empty(int(indptr[-1]), dtype=np.int32)
        for i in range(n):
            start = int(indptr[i])
            end = int(indptr[i + 1])
            if end > start:
                arr = np.fromiter(G._adj[i].keys(), dtype=np.int32, count=end - start)
                arr.sort()
                indices[start:end] = arr
        return indptr, indices

    node_to_idx = {u: i for i, u in enumerate(nodes)}
    for i, u in enumerate(nodes):
        indptr[i + 1] = indptr[i] + len(G._adj[u])
    indices = np.empty(int(indptr[-1]), dtype=np.int32)
    for i, u in enumerate(nodes):
        start = int(indptr[i])
        end = int(indptr[i + 1])
        if end > start:
            arr = np.fromiter(
                (node_to_idx[v] for v in G._adj[u].keys()),
                dtype=np.int32,
                count=end - start,
            )
            arr.sort()
            indices[start:end] = arr
    return indptr, indices

if NUMBA_AVAILABLE:
    @njit(cache=True)
    def _numba_triangle_metrics(
        n: int,
        indptr: np.ndarray,
        indices: np.ndarray,
    ) -> Tuple[float, float, float, float, float]:

        if n <= 0:
            return 0.0, 0.0, 0.0, 0.0, 0.0

        tri_per_node = np.zeros(n, dtype=np.int64)
        triangle_count_int = 0

        for u in range(n):
            su = int(indptr[u])
            eu = int(indptr[u + 1])
            for pos in range(su, eu):
                v = int(indices[pos])
                if v <= u:
                    continue

                sv = int(indptr[v])
                ev = int(indptr[v + 1])
                i = su
                j = sv
                while i < eu and j < ev:
                    a = int(indices[i])
                    b = int(indices[j])
                    if a == b:
                        w = a
                        if w > v:
                            tri_per_node[u] += 1
                            tri_per_node[v] += 1
                            tri_per_node[w] += 1
                            triangle_count_int += 1
                        i += 1
                        j += 1
                    elif a < b:
                        i += 1
                    else:
                        j += 1

        connected_triples = 0
        local_sum = 0.0
        participating_nodes = 0
        sum_ti = 0

        for u in range(n):
            k = int(indptr[u + 1] - indptr[u])
            ti = int(tri_per_node[u])
            sum_ti += ti
            connected_triples += k * (k - 1) // 2
            if k >= 2:
                local_sum += 2.0 * float(ti) / float(k * (k - 1))
            if ti > 0:
                participating_nodes += 1

        triangle_count = float(triangle_count_int)
        global_clustering = (
            3.0 * triangle_count / float(connected_triples)
            if connected_triples > 0
            else 0.0
        )
        local_clustering = local_sum / float(n)
        triangle_participation = float(participating_nodes) / float(n)
        avg_triangles_per_node = float(sum_ti) / float(n)

        return (
            triangle_count,
            global_clustering,
            local_clustering,
            triangle_participation,
            avg_triangles_per_node,
        )

    @njit(cache=True)
    def _numba_ordered_reachable_pair_count(
        n: int,
        indptr: np.ndarray,
        indices: np.ndarray,
    ) -> np.int64:

        if n <= 1:
            return np.int64(0)

        visited = np.zeros(n, dtype=np.uint8)
        queue = np.empty(n, dtype=np.int32)
        ordered_pairs = np.int64(0)

        for start in range(n):
            if visited[start] != 0:
                continue

            head = 0
            tail = 1
            queue[0] = start
            visited[start] = 1

            while head < tail:
                u = int(queue[head])
                head += 1
                for p in range(int(indptr[u]), int(indptr[u + 1])):
                    v = int(indices[p])
                    if visited[v] == 0:
                        visited[v] = 1
                        queue[tail] = v
                        tail += 1

            size = np.int64(tail)
            ordered_pairs += size * (size - np.int64(1))

        return ordered_pairs

    @njit(cache=True)
    def _numba_average_path_length(
        n: int,
        indptr: np.ndarray,
        indices: np.ndarray,
    ) -> float:

        if n <= 1:
            return 0.0

        ordered_reachable_pairs = _numba_ordered_reachable_pair_count(
            n, indptr, indices
        )
        if ordered_reachable_pairs <= 0:
            return 0.0

        seen = np.zeros(n, dtype=np.int32)
        dist = np.empty(n, dtype=np.int32)
        queue = np.empty(n, dtype=np.int32)

        mark = 0
        ordered_distance_sum = np.int64(0)

        for source in range(n):

            if int(indptr[source + 1] - indptr[source]) <= 0:
                continue

            mark += 1
            head = 0
            tail = 1
            queue[0] = source
            seen[source] = mark
            dist[source] = 0

            while head < tail:
                u = int(queue[head])
                head += 1
                next_d = int(dist[u]) + 1

                for p in range(int(indptr[u]), int(indptr[u + 1])):
                    v = int(indices[p])
                    if seen[v] != mark:
                        seen[v] = mark
                        dist[v] = next_d
                        queue[tail] = v
                        tail += 1

                        ordered_distance_sum += np.int64(next_d)

        return (
            float(ordered_distance_sum)
            / float(ordered_reachable_pairs)
        )

    @njit(cache=True)
    def _numba_average_path_length_sampled(
        n: int,
        indptr: np.ndarray,
        indices: np.ndarray,
        sources: np.ndarray,
    ) -> float:

        if n <= 1:
            return 0.0

        s = int(sources.size)
        if s <= 0:
            return 0.0
        if s >= n:
            return _numba_average_path_length(n, indptr, indices)

        ordered_reachable_pairs = _numba_ordered_reachable_pair_count(
            n, indptr, indices
        )
        if ordered_reachable_pairs <= 0:
            return 0.0

        seen = np.zeros(n, dtype=np.int32)
        dist = np.empty(n, dtype=np.int32)
        queue = np.empty(n, dtype=np.int32)

        mark = 0
        sampled_distance_sum = np.int64(0)

        for q in range(s):
            source = int(sources[q])

            if int(indptr[source + 1] - indptr[source]) <= 0:
                continue

            mark += 1
            head = 0
            tail = 1
            queue[0] = source
            seen[source] = mark
            dist[source] = 0

            while head < tail:
                u = int(queue[head])
                head += 1
                next_d = int(dist[u]) + 1

                for p in range(int(indptr[u]), int(indptr[u + 1])):
                    v = int(indices[p])
                    if seen[v] != mark:
                        seen[v] = mark
                        dist[v] = next_d
                        queue[tail] = v
                        tail += 1
                        sampled_distance_sum += np.int64(next_d)

        estimated_ordered_distance_sum = (
            float(n) / float(s)
        ) * float(sampled_distance_sum)

        return (
            estimated_ordered_distance_sum
            / float(ordered_reachable_pairs)
        )


def _warmup_numba_structure_kernels() -> None:

    if not NUMBA_AVAILABLE:
        return
    indptr = np.array([0, 1, 3, 4], dtype=np.int64)
    indices = np.array([1, 0, 2, 1], dtype=np.int32)
    sources = np.array([0, 2], dtype=np.int32)
    _numba_triangle_metrics(3, indptr, indices)
    _numba_ordered_reachable_pair_count(3, indptr, indices)
    _numba_average_path_length(3, indptr, indices)
    _numba_average_path_length_sampled(3, indptr, indices, sources)


def _sampled_avg_path_length_networkx(
    G: nx.Graph,
    sample_indices: np.ndarray,
) -> float:

    n = int(G.number_of_nodes())
    if n <= 1:
        return 0.0

    ordered_reachable_pairs = 0
    for comp in nx.connected_components(G):
        nc = int(len(comp))
        ordered_reachable_pairs += nc * (nc - 1)

    if ordered_reachable_pairs <= 0:
        return 0.0

    nodes = list(G.nodes())
    sampled_distance_sum = 0.0
    for idx in sample_indices:
        source = nodes[int(idx)]
        lengths = nx.single_source_shortest_path_length(G, source)
        sampled_distance_sum += float(sum(int(d) for d in lengths.values()))

    s = int(len(sample_indices))
    if s <= 0:
        return 0.0

    estimated_ordered_distance_sum = (
        float(n) / float(s)
    ) * sampled_distance_sum

    return float(
        estimated_ordered_distance_sum
        / float(ordered_reachable_pairs)
    )


def compute_structure_metrics_fast(
    G: nx.Graph,
    *,
    path_length_mode: str = "exact",
    path_sample_size: int = 256,
    rng_path: Optional[np.random.Generator] = None,
) -> Dict[str, float]:
    """Compute structural metrics with exact or sampled average path length."""

    n = int(G.number_of_nodes())
    if n <= 0:
        return {
            "triangle_count": 0.0,
            "global_clustering": 0.0,
            "local_clustering": 0.0,
            "triangle_participation": 0.0,
            "avg_path_length": 0.0,
            "avg_triangles_per_node": 0.0,
        }

    mode = str(path_length_mode).strip().lower()
    if mode not in {"exact", "sampled"}:
        raise ValueError(
            f'path_length_mode must be "exact" or "sampled"; received {path_length_mode!r}'
        )

    sample_size = int(path_sample_size)
    if sample_size <= 0:
        raise ValueError(
            f"path_sample_size must be a positive integer; received {path_sample_size}"
        )

    use_sampling = (mode == "sampled" and sample_size < n)

    if use_sampling:
        if rng_path is None:

            rng_path = np.random.default_rng(0)
        sample_indices = np.asarray(
            rng_path.choice(n, size=sample_size, replace=False),
            dtype=np.int32,
        )
    else:
        sample_indices = np.empty(0, dtype=np.int32)

    if not NUMBA_AVAILABLE:
        metrics = compute_triangle_structure_metrics(G)
        if use_sampling:
            metrics["avg_path_length"] = _sampled_avg_path_length_networkx(
                G, sample_indices
            )
        else:
            metrics["avg_path_length"] = compute_avg_path_length(G)
        return metrics

    indptr, indices = _graph_to_sorted_csr(G)
    (
        triangle_count,
        global_clustering,
        local_clustering,
        triangle_participation,
        avg_triangles_per_node,
    ) = _numba_triangle_metrics(n, indptr, indices)

    if use_sampling:
        avg_path_length = _numba_average_path_length_sampled(
            n, indptr, indices, sample_indices
        )
    else:
        avg_path_length = _numba_average_path_length(
            n, indptr, indices
        )

    return {
        "triangle_count": float(triangle_count),
        "global_clustering": float(global_clustering),
        "local_clustering": float(local_clustering),
        "triangle_participation": float(triangle_participation),
        "avg_path_length": float(avg_path_length),
        "avg_triangles_per_node": float(avg_triangles_per_node),
    }


def compute_triangle_structure_metrics(G: nx.Graph) -> Dict[str, float]:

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

    n = int(G.number_of_nodes())
    if n <= 1:
        return 0.0

    if nx.is_connected(G):
        return float(nx.average_shortest_path_length(G))

    weighted_distance_sum = 0.0
    ordered_reachable_pairs = 0

    for component_nodes in nx.connected_components(G):
        nc = len(component_nodes)
        if nc <= 1:
            continue

        H = G.subgraph(component_nodes)
        component_apl = float(nx.average_shortest_path_length(H))
        component_pairs = int(nc * (nc - 1))

        weighted_distance_sum += component_apl * float(component_pairs)
        ordered_reachable_pairs += component_pairs

    if ordered_reachable_pairs <= 0:
        return 0.0

    return float(weighted_distance_sum / float(ordered_reachable_pairs))


def degree_count_dict(G: nx.Graph) -> Dict[int, int]:

    return dict(Counter(int(d) for _, d in G.degree()))


def list_triangles(G: nx.Graph) -> List[Tuple[int, int, int]]:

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
    theta: float,
    adj_path: str,
    strat_path: str,
    seed: Optional[int] = None,

    path_length_mode: str = "exact",
    path_sample_size: int = 256,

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

    if seed is not None:
        random.seed(int(seed))
        np.random.seed(int(seed))

    # Rewiring uses an independent random stream.
    rewire_seed = None if seed is None else int(seed) + 104729
    rng_rewire = random.Random(rewire_seed)

    path_seed = None if seed is None else int(seed) + 32452843
    rng_path = np.random.default_rng(path_seed)

    if not (0.0 <= lam <= 1.0):
        raise ValueError(f"lam must be in [0, 1]; received {lam}")
    if gamma < 0:
        raise ValueError(f"gamma must be >= 0; received {gamma}")
    if not (0.0 <= eta <= 1.0):
        raise ValueError(f"eta must be in [0, 1]; received {eta}")
    if not (0.0 <= theta <= 1.0):
        raise ValueError(f"theta must be in [0, 1]; received {theta}")

    path_length_mode = str(path_length_mode).strip().lower()
    if path_length_mode not in {"exact", "sampled"}:
        raise ValueError(
            f'path_length_mode must be "exact" or "sampled"; received {path_length_mode!r}'
        )
    path_sample_size = int(path_sample_size)
    if path_sample_size <= 0:
        raise ValueError(
            f"path_sample_size must be a positive integer; received {path_sample_size}"
        )

    if not (0.0 <= beta < 1.0):
        raise ValueError(f"beta must be in [0, 1); received {beta}")
    if alpha < 0:
        raise ValueError(f"alpha must be >= 0; received {alpha}")
    if kappa <= 0:
        raise ValueError(f"kappa must be > 0; received {kappa}")
    if not (0.0 <= mu <= 1.0):
        raise ValueError(f"mu must be in [0, 1]; received {mu}")

    adj_df = _read_adjacency_safely(adj_path)
    G = nx.from_pandas_adjacency(adj_df)
    G.remove_edges_from(nx.selfloop_edges(G))

    strat_df = pd.read_csv(strat_path)
    if not {"node", "strategy"}.issubset(strat_df.columns):
        raise ValueError(f"Strategy file must contain the required node and strategy columns: {strat_path}")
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

    series: Dict[str, List[float]] = {k: [] for k in SUMMARY_METRICS}

    theory_coop_ratio: List[float] = []

    structure_tracker: Optional[_IncrementalStructureStats] = None
    if theta <= 0.0:
        max_nodes_for_stats = int(G.number_of_nodes()) + max(0, int(T))
        structure_tracker = _IncrementalStructureStats(
            G,
            max_nodes=max_nodes_for_stats,
        )

    for t in range(int(T) + 1):

        if t >= 1:
            if random.random() < lam:

                rho_t = compute_coop_ratio(G, strategies)

                new_node = add_one_node_circle_growth(G, reputation, m=m, gamma=gamma, eta=eta)

                strategies[int(new_node)] = 1 if random.random() < float(rho_t) else 0
                reputation[int(new_node)] = float(np.clip(rng.normal(0.0, 1.0), rep_low, rep_high))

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

        # Rewiring is transient; G remains the persistent network for the next round.
        if t >= 1 and theta > 0.0:
            G_pgg = make_rewired_pgg_network(G, theta=theta, rng_rewire=rng_rewire)
        else:
            G_pgg = G

        coop_ratio = compute_coop_ratio(G_pgg, strategies)
        avg_rep = (
            float(np.mean([float(reputation.get(int(u), 0.0)) for u in G_pgg.nodes()]))
            if G_pgg.number_of_nodes() > 0
            else float("nan")
        )
        avg_deg = compute_avg_degree(G_pgg)
        n_nodes = float(G_pgg.number_of_nodes())

        if structure_tracker is not None:
            structure_metrics = structure_tracker.update_and_get(G_pgg)
        else:
            structure_metrics = compute_structure_metrics_fast(
                G_pgg,
                path_length_mode=path_length_mode,
                path_sample_size=path_sample_size,
                rng_path=rng_path,
            )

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
            degree_distributions[int(t)] = degree_count_dict(G_pgg)

        if do_micro and (t in micro_snapshot_ts_set) and (micro_root is not None):
            _export_micro_snapshot(micro_root, t, G_pgg, strategies, reputation)

        final_stat_graph = G_pgg

        if t >= int(T):
            break

        pay_t = None
        if record_theory_coop:

            if not theory_coop_ratio:
                theory_coop_ratio.append(float(coop_ratio))

            pay_t = public_goods_game_fast(G_pgg, strategies, r, c)
            delta_c = expected_delta_cooperators_strategies(G_pgg, strategies, pay_t, kappa=kappa, mu=mu)

            N_t = int(G_pgg.number_of_nodes())
            if N_t > 0:
                lam_eff = 0.0 if t == 0 else float(lam)
                factor = (N_t - lam_eff + 1.0) / (float(N_t) * float(N_t + 1))
                rho_th_next = float(coop_ratio) + factor * float(delta_c)
            else:
                rho_th_next = float("nan")
            theory_coop_ratio.append(float(rho_th_next))

        if pay_t is None:
            pay_t = public_goods_game_fast(G_pgg, strategies, r, c)
        strategies_next = fermi_update_independent(G_pgg, strategies, pay_t, kappa=kappa, mu=mu)

        reputation_next = update_reputation(reputation, strategies_next, beta=beta, alpha=alpha)

        strategies = strategies_next
        reputation = reputation_next

    if do_micro and micro_root is not None:
        pd.DataFrame(growth_triangles_rows).to_csv(
            os.path.join(micro_root, "growth_triangles.csv"), index=False
        )

    deg_cnt = Counter(int(d) for _, d in final_stat_graph.degree())
    return {
        "series": {k: list(v) for k, v in series.items()},
        "theory_coop_ratio": list(theory_coop_ratio) if record_theory_coop else [],
        "degree_distributions": dict(degree_distributions) if record_degree_distribution else {},
        "final_num_nodes": int(final_stat_graph.number_of_nodes()),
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
    theta: float,
    adj_path: str,
    strat_path: str,
    out_dir: str,
    seed: Optional[int] = None,
    n_jobs: int = 1,

    path_length_mode: str = "exact",
    path_sample_size: int = 256,

    record_micro: bool = False,
    micro_snapshot_ts: Optional[List[int]] = None,
    micro_target_run: int = 0,

    record_degree_distribution: bool = False,
    degree_snapshot_ts: Optional[List[int]] = None,

    record_theory_coop: bool = False,
    **_ignored,
) -> Dict[str, Any]:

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
            theta=theta,
            path_length_mode=path_length_mode,
            path_sample_size=path_sample_size,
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

    if theta > 0.0 and NUMBA_AVAILABLE:
        _warmup_numba_structure_kernels()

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
