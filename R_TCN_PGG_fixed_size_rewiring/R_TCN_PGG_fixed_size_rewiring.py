from __future__ import annotations

import os
import math
import random
import warnings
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
    NUMBA_AVAILABLE = False
    def njit(*args, **kwargs):
        def decorate(function):
            return function
        return decorate

# These offsets isolate auxiliary processes from the original base RNG sequence.
SEED_OFFSETS = {
    "rewiring": 104729,
    "pgg_strategy": 49979687,
    "path_estimation": 32452843,
    "path_pilot": 67867967,
}
LAYERS = ("G_base", "G_pgg")
METRIC_FILE_MAP = {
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
SUMMARY_METRICS = list(METRIC_FILE_MAP)
LEGACY_METRIC_FILES = ("circle_count.csv", "circle_density.csv", "average_reputation.csv")

def _reputation_bound(alpha: float, beta: float) -> float:
    """Return the reputation bound alpha / (1 - beta)."""
    if alpha <= 0.0:
        return 0.0
    return float(alpha / (1.0 - beta))

def _ensure_dir(path: str) -> None:
    """Create a directory if needed."""
    os.makedirs(path, exist_ok=True)

def _format_param_label(param_name: str, value, label_format: str | None=None) -> str:
    """Format a parameter-value label."""
    if label_format:
        return label_format.format(param=param_name, value=value)
    vtxt = f'{value:.1f}' if param_name == 'rho0' and isinstance(value, float) else str(value)
    return f'{param_name}={vtxt}'

def _build_path_from_template(base_dir: str, template: str, net: str, value) -> str:
    """Resolve an input-file template."""
    rel = template.format(value=value, net=net)
    return os.path.join(base_dir, rel)

def _merge_runs_timeseries(timeseries_per_run: List[List[float]]) -> pd.DataFrame:
    """Align runs as t, run0, ..., average."""
    if not timeseries_per_run:
        return pd.DataFrame({'t': []})
    t_max = max((len(ts) for ts in timeseries_per_run))
    data = {'t': np.arange(t_max, dtype=int)}
    run_cols = []
    for i, ts in enumerate(timeseries_per_run):
        col = f'run{i}'
        arr = np.full(t_max, np.nan, dtype=float)
        arr[:len(ts)] = ts
        data[col] = arr
        run_cols.append(col)
    df = pd.DataFrame(data)
    df['average'] = df[run_cols].mean(axis=1, skipna=True)
    return df

def _export_macro_model_details(all_runs_series: Dict[str, List[List[float]]], out_dir: str) -> None:
    """Export per-run macro trajectories and their means."""
    model_dir = os.path.join(out_dir, 'model_details')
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

def _export_degree_distributions(results: List[Optional[Dict[str, Any]]], out_dir: str, degree_snapshot_ts: Optional[List[int]]) -> None:
    """Export degree counts and probabilities at selected times."""
    snapshot_ts = sorted(set((int(t) for t in degree_snapshot_ts or [])))
    if not snapshot_ts:
        return
    degree_root = os.path.join(out_dir, 'degree_distribution')
    _ensure_dir(degree_root)
    for fname in os.listdir(degree_root):
        if fname.startswith('degree_distribution_t=') and fname.endswith('.csv'):
            os.remove(os.path.join(degree_root, fname))
    for t in snapshot_ts:
        all_degrees: set[int] = set()
        for res in results:
            if res is None:
                continue
            counts = res.get('degree_distributions', {}).get(int(t), {})
            all_degrees.update((int(k) for k in counts.keys()))
        if not all_degrees:
            continue
        degrees = sorted(all_degrees)
        data: Dict[str, Any] = {'degree': degrees}
        count_cols: List[str] = []
        prob_cols: List[str] = []
        for run_idx, res in enumerate(results):
            count_col = f'run{run_idx}_count'
            prob_col = f'run{run_idx}_probability'
            count_cols.append(count_col)
            prob_cols.append(prob_col)
            if res is None:
                counts = {}
            else:
                counts = res.get('degree_distributions', {}).get(int(t), {})
            total_nodes = int(sum((int(v) for v in counts.values())))
            count_values = [float(counts.get(int(k), 0)) for k in degrees]
            if total_nodes > 0:
                prob_values = [v / float(total_nodes) for v in count_values]
            else:
                prob_values = [float('nan')] * len(degrees)
            data[count_col] = count_values
            data[prob_col] = prob_values
        df = pd.DataFrame(data)
        if count_cols:
            df['average_count'] = df[count_cols].mean(axis=1, skipna=True)
        if prob_cols:
            df['average_probability'] = df[prob_cols].mean(axis=1, skipna=True)
        ordered_cols = ['degree'] + count_cols
        if 'average_count' in df.columns:
            ordered_cols.append('average_count')
        ordered_cols += prob_cols
        if 'average_probability' in df.columns:
            ordered_cols.append('average_probability')
        df = df[ordered_cols]
        df.to_csv(os.path.join(degree_root, f'degree_distribution_t={int(t)}.csv'), index=False)

def _read_adjacency_safely(adj_path: str) -> pd.DataFrame:
    """Read a symmetric, loop-free, binary adjacency matrix."""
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
    vals = (vals + vals.T > 0).astype(int)
    return pd.DataFrame(vals, index=adj_df.index, columns=adj_df.columns)

def _public_goods_game_numpy(G: nx.Graph, strategies: Dict[int, int], r: float, c: float) -> Dict[int, float]:
    """Compute accumulated PGG payoffs; cooperators pay c in every group."""
    nodes = list(G.nodes())
    if not nodes:
        return {}
    n = len(nodes)
    min_id, max_id = (min(nodes), max(nodes))
    contiguous = min_id == 0 and max_id == n - 1 and (n == max_id - min_id + 1)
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
        share = r * c * num_coop / np.maximum(gsize, 1)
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
    share = r * c * num_coop / np.maximum(gsize, 1)
    if m_edges > 0:
        np.add.at(neigh_share, u, share[v])
        np.add.at(neigh_share, v, share[u])
    payoff = share + neigh_share - c * gsize * s
    return {u: float(payoff[idx[u]]) for u in nodes}


@njit(cache=True)
def _sorted_csr_from_edges(n, edge_u, edge_v):
    indptr = np.zeros(n + 1, dtype=np.int64)
    for q in range(len(edge_u)):
        indptr[edge_u[q] + 1] += 1
        indptr[edge_v[q] + 1] += 1
    for i in range(n):
        indptr[i + 1] += indptr[i]
    indices = np.empty(2 * len(edge_u), dtype=np.int32)
    positions = indptr[:-1].copy()
    for q in range(len(edge_u)):
        u, v = edge_u[q], edge_v[q]
        indices[positions[u]] = v
        positions[u] += 1
        indices[positions[v]] = u
        positions[v] += 1
    for i in range(n):
        indices[indptr[i]:indptr[i + 1]].sort()
    return indptr, indices


class _GraphArrays:
    """Reuse one snapshot's edge arrays without changing neighbor iteration order."""

    def __init__(self, G):
        self.nodes = [int(u) for u in G.nodes()]
        self.n = len(self.nodes)
        self.edges = [(int(u), int(v)) for u, v in G.edges()]
        if all(u == i for i, u in enumerate(self.nodes)):
            indexed_edges = self.edges
        else:
            index = {u: i for i, u in enumerate(self.nodes)}
            indexed_edges = [(index[u], index[v]) for u, v in self.edges]
        edges = np.asarray(indexed_edges, dtype=np.int32).reshape(-1, 2)
        self.edge_u = np.ascontiguousarray(edges[:, 0])
        self.edge_v = np.ascontiguousarray(edges[:, 1])
        self._csr = None

    def csr(self):
        if self._csr is None:
            self._csr = _sorted_csr_from_edges(self.n, self.edge_u, self.edge_v)
        return self._csr


@njit(cache=True)
def _pgg_payoff_arrays(n, edge_u, edge_v, strategies, r, c):
    """Retain the original two-pass accumulation order; do not use fastmath."""
    degree = np.zeros(n, dtype=np.int32)
    neighbor_coop = np.zeros(n, dtype=np.float64)
    for q in range(len(edge_u)):
        u, v = edge_u[q], edge_v[q]
        degree[u] += 1
        neighbor_coop[u] += strategies[v]
    for q in range(len(edge_u)):
        u, v = edge_u[q], edge_v[q]
        degree[v] += 1
        neighbor_coop[v] += strategies[u]
    share = np.empty(n, dtype=np.float64)
    for i in range(n):
        share[i] = r * c * (strategies[i] + neighbor_coop[i]) / (degree[i] + 1)
    neighbor_share = np.zeros(n, dtype=np.float64)
    for q in range(len(edge_u)):
        neighbor_share[edge_u[q]] += share[edge_v[q]]
    for q in range(len(edge_u)):
        neighbor_share[edge_v[q]] += share[edge_u[q]]
    payoff = np.empty(n, dtype=np.float64)
    for i in range(n):
        payoff[i] = share[i] + neighbor_share[i] - c * (degree[i] + 1) * strategies[i]
    return payoff


def public_goods_game_fast(G, strategies, r, c, *, _arrays=None):
    """Compute the original PGG payoffs, optionally reusing a snapshot."""
    if not NUMBA_AVAILABLE:
        return _public_goods_game_numpy(G, strategies, r, c)
    arrays = _GraphArrays(G) if _arrays is None else _arrays
    s = np.fromiter((strategies.get(u, 0) for u in arrays.nodes),
                    dtype=np.float64, count=arrays.n)
    values = _pgg_payoff_arrays(arrays.n, arrays.edge_u, arrays.edge_v, s, float(r), float(c))
    return dict(zip(arrays.nodes, values.tolist()))


@njit(cache=True)
def _ordered_float_sum(values, n):
    total = 0.0
    for i in range(n):
        total += values[i]
    return total


@njit(cache=True)
def _relax_old_distances(dist, dnew, n, infinity):
    """Relax symmetric old-node distances and return exact ordered-pair deltas."""
    delta_sum = np.int64(0)
    delta_pairs = np.int64(0)
    for i in range(n):
        di = np.int64(dnew[i])
        if di >= infinity:
            continue
        for j in range(i + 1, n):
            candidate = di + np.int64(dnew[j])
            old = np.int64(dist[i, j])
            if candidate < old:
                dist[i, j] = candidate
                dist[j, i] = candidate
                if old < infinity:
                    delta_sum += 2 * (candidate - old)
                else:
                    delta_sum += 2 * candidate
                    delta_pairs += 2
    return delta_sum, delta_pairs


def fermi_update_independent(G: nx.Graph, strategies: Dict[int, int], payoffs: Dict[int, float], kappa: float, mu: float, rng: Optional[random.Random] = None) -> Dict[int, int]:
    """Synchronously update strategies with independent probability mu."""
    if mu <= 0.0:
        return dict(strategies)
    if kappa <= 0:
        raise ValueError(f'kappa must be positive; got {kappa}.')
    rr = random if rng is None else rng
    new_strategies = dict(strategies)
    for i in G.nodes():
        if rr.random() >= mu:
            continue
        neigh = list(G.neighbors(i))
        if not neigh:
            continue
        j = rr.choice(neigh)
        ui = float(payoffs.get(i, 0.0))
        uj = float(payoffs.get(j, 0.0))
        x = (ui - uj) / kappa
        try:
            p = 1.0 / (1.0 + math.exp(x))
        except OverflowError:
            p = 0.0 if x > 0 else 1.0
        if rr.random() < p:
            new_strategies[int(i)] = int(strategies.get(int(j), 0))
    return new_strategies

def update_reputation(reputation: Dict[int, float], strategies_next: Dict[int, int], beta: float, alpha: float) -> Dict[int, float]:
    """Update base reputation from the newly updated base strategies."""
    return {i: beta * float(value) + alpha * (2 * int(strategies_next.get(i, 0)) - 1)
            for i, value in reputation.items()}

def _softmax_choice(candidates: List[int], reputation: Dict[int, float], gamma: float) -> int:
    """Choose a candidate with probability proportional to exp(gamma * R)."""
    xs = np.array([float(reputation.get(u, 0.0)) for u in candidates], dtype=np.float64)
    m = float(np.max(xs))
    logits = gamma * (xs - m)
    w = np.exp(logits)
    sw = float(np.sum(w))
    if not np.isfinite(sw) or sw <= 0.0:
        return int(random.choice(candidates))
    p = w / sw
    return int(np.random.choice(candidates, p=p))

def add_one_node_circle_growth(G: nx.Graph, reputation: Dict[int, float], m: int, gamma: float, eta: float) -> int:
    """Add one node using reputation-biased global / triadic attachment."""
    if not 0.0 <= float(eta) <= 1.0:
        raise ValueError(f'eta must be in [0, 1]; got {eta}.')
    new_node = max(G.nodes()) + 1 if G.number_of_nodes() > 0 else 0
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
        if len(connections) >= G.number_of_nodes() - 1:
            break
        cand_neigh = set(G.neighbors(last_connected)) - connections - {new_node}
        if cand_neigh:
            if eta >= 1.0:
                choose_local = True
            elif eta <= 0.0:
                choose_local = False
            else:
                choose_local = random.random() < float(eta)
            if choose_local:
                j = _softmax_choice(list(cand_neigh), reputation, gamma)
            else:
                candidates_global = list(set(G.nodes()) - connections - {new_node})
                j = _softmax_choice(candidates_global, reputation, gamma)
        else:
            candidates_global = list(set(G.nodes()) - connections - {new_node})
            j = _softmax_choice(candidates_global, reputation, gamma)
        j = int(j)
        if j in connections or j == new_node:
            continue
        G.add_edge(new_node, j)
        connections.add(j)
        last_connected = j
    return int(new_node)

def _pick_rewire_target(H: nx.Graph, anchor: int, old_neighbor: int, nodes: List[int], rng_rewire: random.Random) -> Optional[int]:
    """Uniformly sample a current non-neighbor, excluding self and the old endpoint."""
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
    candidates = [int(w) for w in nodes if int(w) != anchor and int(w) != old_neighbor and (int(w) not in anchor_adj)]
    if not candidates:
        return None
    return int(candidates[rng_rewire.randrange(len(candidates))])

def make_rewired_pgg_network(G_base: nx.Graph, theta: float, rng_rewire: random.Random,
                             *, _arrays=None, _validated: bool = False) -> nx.Graph:
    """Rewire a fresh simple graph; preserve edge, neighbor, and RNG order."""
    if not _validated:
        if G_base.is_directed() or G_base.is_multigraph():
            raise ValueError("Expected a simple undirected graph.")
        if nx.number_of_selfloops(G_base) or any(d == 0 for _, d in G_base.degree()):
            raise ValueError("The input graph must have no self-loops or isolated nodes.")
    theta = float(theta)
    if not 0.0 <= theta <= 1.0:
        raise ValueError(f'theta must be in [0, 1]; got {theta}.')
    if theta <= 0.0 or G_base.number_of_nodes() <= 2:
        return G_base
    arrays = _GraphArrays(G_base) if _arrays is None else _arrays
    nodes, original_edges = arrays.nodes, arrays.edges
    if not original_edges:
        return G_base
    H = nx.Graph()
    H.add_nodes_from(nodes)
    adjacency = H._adj
    # H is fresh: no adjacency-dependent cache exists while these dicts change.
    # Insert both directions in the same order as add_edges_from(original_edges).
    for u, v in original_edges:
        data = {}
        adjacency[u][v] = data
        adjacency[v][u] = data
    draw = rng_rewire.random
    for u, v in original_edges:
        if theta < 1.0 and draw() >= theta:
            continue
        if v not in adjacency[u]:
            continue
        orders = ((u, v), (v, u)) if draw() < 0.5 else ((v, u), (u, v))
        for anchor, old_neighbor in orders:
            if len(adjacency[old_neighbor]) <= 1:
                continue
            target = _pick_rewire_target(H, anchor, old_neighbor, nodes, rng_rewire)
            if target is None:
                continue
            del adjacency[anchor][old_neighbor]
            del adjacency[old_neighbor][anchor]
            data = {}
            adjacency[anchor][target] = data
            adjacency[target][anchor] = data
            break
    return H

def _fermi_prob(uj_minus_ui: float, kappa: float) -> float:
    """Return the Fermi imitation probability."""
    if kappa <= 0:
        raise ValueError(f'kappa must be positive; got {kappa}.')
    x = -float(uj_minus_ui) / kappa
    try:
        return 1.0 / (1.0 + math.exp(x))
    except OverflowError:
        return 0.0 if x > 0 else 1.0

def expected_delta_cooperators_strategies(G: nx.Graph, strategies: Dict[int, int], payoffs: Dict[int, float], *, kappa: float, mu: float) -> float:
    """Return the original conditional expected change in cooperator count."""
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
        delta_c += mu / float(deg) * ssum
    return float(delta_c)

def compute_coop_ratio(G: nx.Graph, strategies: Dict[int, int]) -> float:
    """Return the fraction of cooperators among all current nodes."""
    n = G.number_of_nodes()
    if n == 0:
        return float('nan')
    return float(sum((int(strategies.get(v, 0)) for v in G.nodes())) / n)

def compute_avg_degree(G: nx.Graph) -> float:
    """Return 2E/N."""
    n = G.number_of_nodes()
    if n == 0:
        return float('nan')
    return float(2.0 * G.number_of_edges() / n)

class _IncrementalStructureStats:
    """Maintain exact structure statistics for node-addition-only growth."""

    def __init__(self, G: nx.Graph, max_nodes: int, path_block_size: int=256):
        self.n = int(G.number_of_nodes())
        self.max_nodes = max(int(max_nodes), self.n)
        self.path_block_size = max(32, int(path_block_size))
        self.node_to_idx: Dict[int, int] = {int(u): idx for idx, u in enumerate(G.nodes())}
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
        self.dist = np.full((self.max_nodes, self.max_nodes), self.INF, dtype=self.dist_dtype)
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
        self.is_connected = self.n <= 1 or self.ordered_reachable_pairs == self.n * (self.n - 1)
        self._last_num_edges = int(G.number_of_edges())
        self._cached_metrics: Optional[Dict[str, float]] = None

    @staticmethod
    def _local_clustering_value(k: int, ti: int) -> float:
        """Compute one local clustering coefficient."""
        if k < 2:
            return 0.0
        return 2.0 * float(ti) / float(k * (k - 1))

    def _find_added_node(self, G: nx.Graph) -> Optional[int]:
        """Find the newly added node without changing the graph."""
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
        """Update exact triangle and clustering statistics locally."""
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
        """Rebuild the exact statistics after an unsupported structure change."""
        rebuilt = _IncrementalStructureStats(G, max_nodes=self.max_nodes, path_block_size=self.path_block_size)
        self.__dict__.update(rebuilt.__dict__)

    def _new_node_distances(self, neighbor_indices: List[int], old_n: int) -> np.ndarray:
        """Compute exact distances from the new node to all old nodes."""
        if not neighbor_indices:
            return np.full(old_n, self.INF, dtype=self.dist_dtype)
        best = np.full(old_n, self.INF, dtype=self.calc_dtype)
        old_view = self.dist[:old_n, :old_n]
        for idx in neighbor_indices:
            row = old_view[idx, :].astype(self.calc_dtype, copy=False)
            cand = np.where(row == self.INF, self.INF, row + 1)
            np.minimum(best, cand, out=best)
        best = np.minimum(best, self.INF)
        return best.astype(self.dist_dtype, copy=False)

    def _update_path_metrics_for_new_node(self, G: nx.Graph, new_node: int) -> None:
        """Update exact distances; skip old-pair relaxation when no shortcut is possible."""
        old_n = self.n
        new_idx = old_n
        neighbors = [int(u) for u in G.neighbors(new_node)]
        neighbor_indices = [self.node_to_idx[u] for u in neighbors]
        dnew = self._new_node_distances(neighbor_indices, old_n)
        # A path through the new node replaces a length-2 path between two
        # attachment neighbors. If all such old distances are <= 2, no old
        # distance can decrease. This is common for m=2, eta=1.
        no_old_shortcuts = all(
            int(self.dist[a, b]) <= 2
            for pos, a in enumerate(neighbor_indices)
            for b in neighbor_indices[pos + 1:]
        )
        if no_old_shortcuts:
            pass
        else:
            delta_sum, delta_pairs = _relax_old_distances(self.dist, dnew, old_n, self.INF)
            self.ordered_distance_sum += int(delta_sum)
            self.ordered_reachable_pairs += int(delta_pairs)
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
        self.is_connected = new_n <= 1 or self.ordered_reachable_pairs == new_n * (new_n - 1)

    def update_and_get(self, G: nx.Graph, *, num_edges=None) -> Dict[str, float]:
        """Synchronize the tracker with the current growing graph."""
        current_n = int(G.number_of_nodes())
        current_e = int(G.number_of_edges()) if num_edges is None else int(num_edges)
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
        """Return cached exact structure statistics."""
        if self._cached_metrics is not None:
            return self._cached_metrics
        n = int(self.n)
        if n <= 0:
            self._cached_metrics = {'triangle_count': 0.0, 'global_clustering': 0.0, 'local_clustering': 0.0, 'triangle_participation': 0.0, 'avg_path_length': 0.0, 'avg_triangles_per_node': 0.0}
            return self._cached_metrics
        triangle_count = float(self.sum_ti / 3.0)
        global_clustering = 3.0 * triangle_count / float(self.connected_triples) if self.connected_triples > 0 else 0.0
        local_sum_for_output = float(_ordered_float_sum(self.local_coeff, n))
        local_clustering = float(local_sum_for_output / float(n))
        triangle_participation = float(self.participating_nodes / float(n))
        avg_triangles_per_node = float(self.sum_ti / float(n))
        if n <= 1 or self.ordered_reachable_pairs <= 0:
            avg_path_length = 0.0
        else:
            avg_path_length = float(self.ordered_distance_sum / float(self.ordered_reachable_pairs))
        self._cached_metrics = {'triangle_count': triangle_count, 'global_clustering': float(global_clustering), 'local_clustering': local_clustering, 'triangle_participation': triangle_participation, 'avg_path_length': avg_path_length, 'avg_triangles_per_node': avg_triangles_per_node}
        return self._cached_metrics

def _graph_to_sorted_csr(G: nx.Graph) -> Tuple[np.ndarray, np.ndarray]:
    """Build sorted CSR in compiled loops without changing graph iteration order."""
    return _GraphArrays(G).csr()

def compute_triangle_structure_metrics(G: nx.Graph) -> Dict[str, float]:
    """Compute exact triangle metrics with NetworkX."""
    n = int(G.number_of_nodes())
    if n == 0:
        return {'triangle_count': 0.0, 'global_clustering': 0.0, 'local_clustering': 0.0, 'triangle_participation': 0.0, 'avg_triangles_per_node': 0.0}
    tri_per_node = nx.triangles(G)
    sum_ti = int(sum((int(v) for v in tri_per_node.values())))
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
    global_clustering = 3.0 * triangle_count / connected_triples if connected_triples > 0.0 else 0.0
    return {'triangle_count': triangle_count, 'global_clustering': float(global_clustering), 'local_clustering': float(local_sum / float(n)), 'triangle_participation': float(participating_nodes / float(n)), 'avg_triangles_per_node': float(sum_ti / float(n))}

def compute_avg_path_length(G: nx.Graph) -> float:
    """Compute the exact finite-distance mean, weighted by reachable pair counts."""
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
    """Return degree frequencies."""
    return dict(Counter((int(d) for _, d in G.degree())))

def list_triangles(G: nx.Graph) -> List[Tuple[int, int, int]]:
    """List unique undirected triangles."""
    nodes = sorted((int(u) for u in G.nodes()))
    neigh = {u: set((int(x) for x in G.neighbors(u))) for u in nodes}
    tris: List[Tuple[int, int, int]] = []
    for u in nodes:
        for v in (x for x in neigh[u] if x > u):
            common = neigh[u] & neigh[v]
            for w in (x for x in common if x > v):
                tris.append((u, v, w))
    return tris

def triangles_created_by_new_node(G: nx.Graph, new_node: int) -> List[Tuple[int, int, int]]:
    """List base triangles created by the latest node addition."""
    new_node = int(new_node)
    neigh = sorted((int(x) for x in G.neighbors(new_node)))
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
    """Build a node-sorted adjacency DataFrame."""
    nodes = sorted(int(n) for n in G.nodes())
    matrix = nx.to_numpy_array(G, nodelist=nodes, dtype=int)
    return pd.DataFrame(matrix, index=nodes, columns=nodes)

@njit(cache=True)
def _numba_triangle_metrics(n: int, indptr: np.ndarray, indices: np.ndarray) -> Tuple[float, float, float, float, float]:
    """Compute five exact triangle-related metrics from CSR adjacency."""
    if n <= 0:
        return (0.0, 0.0, 0.0, 0.0, 0.0)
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
    global_clustering = 3.0 * triangle_count / float(connected_triples) if connected_triples > 0 else 0.0
    local_clustering = local_sum / float(n)
    triangle_participation = float(participating_nodes) / float(n)
    avg_triangles_per_node = float(sum_ti) / float(n)
    return (triangle_count, global_clustering, local_clustering, triangle_participation, avg_triangles_per_node)

@njit(cache=True)
def _csr_components(n: int, indptr: np.ndarray, indices: np.ndarray):
    """Return nodes grouped by component and the component boundaries."""
    seen = np.zeros(n, dtype=np.uint8)
    queue = np.empty(n, dtype=np.int32)
    ordered = np.empty(n, dtype=np.int32)
    offsets = np.empty(n + 1, dtype=np.int64)
    offsets[0] = 0
    total = 0
    count = 0
    for start in range(n):
        if seen[start]:
            continue
        head, tail = 0, 1
        queue[0] = start
        seen[start] = 1
        while head < tail:
            u = queue[head]
            head += 1
            for p in range(indptr[u], indptr[u + 1]):
                v = indices[p]
                if not seen[v]:
                    seen[v] = 1
                    queue[tail] = v
                    tail += 1
        ordered[total:total + tail] = queue[:tail]
        total += tail
        count += 1
        offsets[count] = total
    return ordered, offsets[:count + 1]


@njit(cache=True)
def _bfs_source_sums(n: int, indptr: np.ndarray, indices: np.ndarray,
                     sources: np.ndarray, reach_sizes=None) -> np.ndarray:
    """Return exact reachable-distance sums for the requested source nodes."""
    totals = np.zeros(len(sources), dtype=np.float64)
    seen = np.zeros(n, dtype=np.int32)
    distances = np.empty(n, dtype=np.int32)
    queue = np.empty(n, dtype=np.int32)
    for q in range(len(sources)):
        source = sources[q]
        mark = q + 1
        head, tail = 0, 1
        queue[0] = source
        seen[source] = mark
        distances[source] = 0
        total = np.int64(0)
        reachable = n if reach_sizes is None else int(reach_sizes[source])
        # Distances are accumulated at discovery; stop when the component is fully discovered.
        while head < tail and tail < reachable:
            u = queue[head]
            head += 1
            next_distance = distances[u] + 1
            for p in range(indptr[u], indptr[u + 1]):
                v = indices[p]
                if seen[v] != mark:
                    seen[v] = mark
                    distances[v] = next_distance
                    queue[tail] = v
                    tail += 1
                    total += next_distance
        totals[q] = float(total)
    return totals


@njit(cache=True)
def _bfs_source_sums_bitparallel(n, indptr, indices, sources, reach_sizes):
    """Run exact BFS for 64 sources at once; use scalar BFS for long paths."""
    totals = np.zeros(len(sources), dtype=np.float64)
    num_planes = 1
    while (1 << num_planes) <= n:
        num_planes += 1
    for start in range(0, len(sources), 64):
        batch_size = min(64, len(sources) - start)
        if batch_size < 16:
            totals[start:start + batch_size] = _bfs_source_sums(
                n, indptr, indices, sources[start:start + batch_size], reach_sizes)
            continue
        frontier = np.zeros(n, dtype=np.uint64)
        seen = np.zeros(n, dtype=np.uint64)
        next_frontier = np.empty(n, dtype=np.uint64)
        for bit in range(batch_size):
            mask = np.uint64(1) << np.uint64(bit)
            source = sources[start + bit]
            frontier[source] |= mask
            seen[source] |= mask
        distance = 1
        layer_counts = np.zeros(num_planes, dtype=np.uint64)
        while True:
            # This limit selects an exact fallback, never a distance truncation.
            if distance > 16:
                totals[start:start + batch_size] = _bfs_source_sums(
                    n, indptr, indices, sources[start:start + batch_size], reach_sizes)
                break
            layer_counts[:] = 0
            any_new = np.uint64(0)
            for u in range(n):
                union = np.uint64(0)
                for p in range(indptr[u], indptr[u + 1]):
                    union |= frontier[indices[p]]
                fresh = union & ~seen[u]
                next_frontier[u] = fresh
                seen[u] |= fresh
                any_new |= fresh
                # Bit-sliced counters count discoveries independently per source.
                plane = 0
                while fresh != 0:
                    carry = layer_counts[plane] & fresh
                    layer_counts[plane] ^= fresh
                    fresh = carry
                    plane += 1
            if any_new == 0:
                break
            for plane in range(num_planes):
                mask = layer_counts[plane]
                weight = float(distance * (1 << plane))
                for bit in range(batch_size):
                    if (mask >> np.uint64(bit)) & np.uint64(1):
                        totals[start + bit] += weight
            frontier, next_frontier = next_frontier, frontier
            distance += 1
    return totals



@njit(cache=True)
def _source_eccentricity_up_to(n, indptr, indices, source, limit):
    seen = np.zeros(n, dtype=np.uint8)
    queue = np.empty(n, dtype=np.int32)
    queue[0] = source
    seen[source] = 1
    head, tail, depth = 0, 1, 0
    while head < tail:
        end = tail
        while head < end:
            u = queue[head]
            head += 1
            for p in range(indptr[u], indptr[u + 1]):
                v = indices[p]
                if not seen[v]:
                    seen[v] = 1
                    queue[tail] = v
                    tail += 1
        if tail == end:
            return depth
        depth += 1
        if depth > limit:
            return depth
    return depth


def _bfs_source_sums_accelerated(n, indptr, indices, sources, reach_sizes):
    if len(sources) < 32 or n < 64:
        return _bfs_source_sums(n, indptr, indices, sources, reach_sizes)
    if _source_eccentricity_up_to(n, indptr, indices, sources[0], 16) > 16:
        return _bfs_source_sums(n, indptr, indices, sources, reach_sizes)
    return _bfs_source_sums_bitparallel(n, indptr, indices, sources, reach_sizes)

def _warmup_numba_structure_kernels() -> None:
    """Compile deterministic kernels before launching MC workers."""
    if not NUMBA_AVAILABLE:
        return
    indptr = np.array([0, 1, 3, 4], dtype=np.int64)
    indices = np.array([1, 0, 2, 1], dtype=np.int32)
    sources = np.array([0, 2], dtype=np.int32)
    _numba_triangle_metrics(3, indptr, indices)
    _csr_components(3, indptr, indices)
    _bfs_source_sums(3, indptr, indices, sources)
    reach_sizes = np.full(3, 3, dtype=np.int32)
    _bfs_source_sums(3, indptr, indices, sources, reach_sizes)
    _bfs_source_sums_bitparallel(3, indptr, indices, sources, reach_sizes)
    _source_eccentricity_up_to(3, indptr, indices, np.int32(0), 16)
    edge_u = np.array([0, 1], dtype=np.int32)
    edge_v = np.array([1, 2], dtype=np.int32)
    _sorted_csr_from_edges(3, edge_u, edge_v)
    _pgg_payoff_arrays(3, edge_u, edge_v, np.ones(3), 3.5, 1.0)
    _ordered_float_sum(np.zeros(3), 3)
    _relax_old_distances(np.zeros((3, 3), dtype=np.uint16),
                        np.ones(3, dtype=np.uint16), 2, 65535)


class _PathLengthEstimator:
    """Component-stratified sampling with an independent pilot and exact audits."""

    def __init__(self, mode: str, sample_size: int,
                 rng_sample: np.random.Generator, rng_pilot: np.random.Generator,
                 relative_tolerance: float = 0.01, validation_interval: int = 1000):
        mode = str(mode).strip().lower()
        if mode not in {"exact", "sampled"}:
            raise ValueError('path_length_mode must be "exact" or "sampled".')
        if int(sample_size) < 1:
            raise ValueError("path_sample_size must be positive.")
        if not (0.0 < float(relative_tolerance) < 1.0):
            raise ValueError("path_relative_tolerance must be between 0 and 1.")
        if int(validation_interval) < 0:
            raise ValueError("path_validation_interval must be nonnegative.")
        self.mode = mode
        self.sample_size = int(sample_size)
        self.source_floor = int(sample_size)
        self.rng_sample = rng_sample
        self.rng_pilot = rng_pilot
        self.tolerance = float(relative_tolerance)
        self.validation_interval = int(validation_interval)

    def evaluate(self, G: nx.Graph, t: int, *, validate: bool = False,
                 csr=None) -> Tuple[float, Dict[str, Any]]:
        n = G.number_of_nodes()
        if csr is None:
            csr = _graph_to_sorted_csr(G)
        indptr, indices = csr
        nodes = list(G.nodes())
        if NUMBA_AVAILABLE:
            order, offsets = _csr_components(n, indptr, indices)
            components = [order[offsets[q]:offsets[q + 1]]
                          for q in range(len(offsets) - 1)]
        else:
            node_index = {u: i for i, u in enumerate(nodes)}
            components = [np.array([node_index[u] for u in comp], dtype=np.int32)
                          for comp in nx.connected_components(G)]
        sizes = np.array([len(comp) for comp in components], dtype=np.int64)
        reach_sizes = np.empty(n, dtype=np.int32)
        for component, size in zip(components, sizes):
            reach_sizes[component] = int(size)
        pair_counts = sizes * (sizes - 1)
        pair_total = int(pair_counts.sum())
        cache = np.full(n, np.nan, dtype=np.float64)
        bfs_sources_evaluated = 0

        def evaluate_sources(sources):
            nonlocal bfs_sources_evaluated
            sources = np.asarray(sources, dtype=np.int32)
            missing = sources[np.isnan(cache[sources])]
            if missing.size:
                if NUMBA_AVAILABLE:
                    cache[missing] = _bfs_source_sums_accelerated(n, indptr, indices, missing, reach_sizes)
                else:
                    cache[missing] = [float(sum(nx.single_source_shortest_path_length(
                        G, nodes[int(source)]).values())) for source in missing]
                bfs_sources_evaluated += int(missing.size)
            return cache[sources]

        def exact_value():
            evaluate_sources(np.arange(n, dtype=np.int32))
            return float(cache.sum() / pair_total) if pair_total else 0.0

        details = {
            "t": int(t), "num_nodes": int(n),
            "num_components": len(components),
            "ordered_reachable_pairs": pair_total,
            "method": "exact_bfs", "is_exact": True,
            "estimation_sources": n, "pilot_sources": 0,
            "bfs_sources_evaluated": 0,
            "sample_estimate": np.nan,
            "estimated_standard_error": 0.0,
            "estimated_relative_95_half_width": 0.0,
            "exact_reference": np.nan,
            "actual_relative_error_before_audit": np.nan,
            "audit_reason": "", "output_value": 0.0,
        }
        if not pair_total or self.mode == "exact" or n <= self.source_floor:
            value = exact_value()
            details.update(output_value=value, exact_reference=value,
                           bfs_sources_evaluated=bfs_sources_evaluated)
            return value, details

        weights = pair_counts.astype(float) / pair_total
        pilot_means = np.zeros(len(components), dtype=float)
        pilot_variances = np.zeros(len(components), dtype=float)
        pilot_count = 0
        # Small components are evaluated completely; large ones use a 64-source pilot.
        exact_stratum = sizes <= 64
        for q, component in enumerate(components):
            size = int(sizes[q])
            pilot = component if exact_stratum[q] else self.rng_pilot.choice(
                component, size=64, replace=False)
            sums = evaluate_sources(pilot)
            pilot_count += int(len(pilot))
            if size > 1:
                means = sums / (size - 1)
                pilot_means[q] = float(means.mean())
                if len(means) > 1 and not exact_stratum[q]:
                    pilot_variances[q] = float(means.var(ddof=1))

        pilot_value = float(np.dot(weights, pilot_means))
        counts = sizes.copy()
        large = np.flatnonzero(~exact_stratum)
        if large.size:
            available = max(2 * len(large), self.source_floor - int(sizes[exact_stratum].sum()))
            large_total = int(sizes[large].sum())
            counts[large] = np.minimum(sizes[large], np.maximum(
                2, np.ceil(available * sizes[large] / large_total).astype(np.int64)))

        def planned_variance():
            # Inflate pilot variance fourfold for conservative source allocation.
            return float(np.sum(weights ** 2 * 4.0 * pilot_variances *
                                (1.0 - counts / sizes) / counts))

        target_se = self.tolerance * max(pilot_value, np.finfo(float).eps) / 1.96
        while large.size and planned_variance() > target_se ** 2:
            if np.all(counts[large] == sizes[large]):
                break
            counts[large] = np.minimum(sizes[large], np.maximum(
                counts[large] + 1, np.ceil(1.5 * counts[large]).astype(np.int64)))

        value = 0.0
        variance = 0.0
        # The estimation sample is drawn independently of the pilot; overlap is
        # allowed and cached BFS sums are reused without excluding pilot nodes.
        for q, component in enumerate(components):
            size, count = int(sizes[q]), int(counts[q])
            selected = component if count == size else self.rng_sample.choice(
                component, size=count, replace=False)
            sums = evaluate_sources(selected)
            if size <= 1:
                continue
            means = sums / (size - 1)
            value += float(weights[q]) * float(means.mean())
            if count < size:
                variance += float(weights[q] ** 2) * (1.0 - count / size) * float(
                    means.var(ddof=1)) / count
        standard_error = math.sqrt(max(0.0, variance))
        half_width = 1.96 * standard_error / max(abs(value), np.finfo(float).eps)
        all_exact = bool(np.all(counts == sizes))
        details.update(
            method="exact_bfs" if all_exact else "stratified_sampled",
            is_exact=all_exact, estimation_sources=int(counts.sum()),
            pilot_sources=pilot_count, sample_estimate=float(value),
            estimated_standard_error=standard_error,
            estimated_relative_95_half_width=half_width,
        )

        scheduled = validate or (self.validation_interval > 0 and t % self.validation_interval == 0)
        # A large estimated uncertainty triggers a full check, not a silently
        # accepted low-precision result. This diagnostic is not a hard error bound.
        uncertain = half_width > self.tolerance
        if not all_exact and (scheduled or uncertain):
            reference = exact_value()
            relative_error = abs(value - reference) / max(abs(reference), np.finfo(float).eps)
            details.update(
                method="exact_audit", is_exact=True, exact_reference=reference,
                actual_relative_error_before_audit=relative_error,
                audit_reason="uncertainty" if uncertain else "scheduled",
            )
            if relative_error > self.tolerance or uncertain:
                self.source_floor = min(n, max(self.source_floor * 2, int(counts.sum())))
            value = reference
        elif all_exact:
            details["exact_reference"] = float(value)
        details.update(output_value=float(value), bfs_sources_evaluated=bfs_sources_evaluated)
        return float(value), details


def _temporary_structure_metrics(G: nx.Graph, estimator: _PathLengthEstimator,
                                 t: int, validate: bool = False, *, _arrays=None):
    csr = _graph_to_sorted_csr(G) if _arrays is None else _arrays.csr()
    if NUMBA_AVAILABLE:
        result = _numba_triangle_metrics(G.number_of_nodes(), *csr)
        metrics = dict(zip(("triangle_count", "global_clustering", "local_clustering",
                            "triangle_participation", "avg_triangles_per_node"),
                           map(float, result)))
    else:
        metrics = compute_triangle_structure_metrics(G)
    # Precision information is transient; it is never exported to disk.
    apl, precision_info = estimator.evaluate(G, t, validate=validate, csr=csr)
    metrics["avg_path_length"] = apl
    return metrics, precision_info


def compute_structure_metrics_fast(G: nx.Graph, *, path_length_mode: str = "exact",
                                   path_sample_size: int = 256,
                                   rng_path: Optional[np.random.Generator] = None) -> Dict[str, float]:
    """Standalone structure statistics; simulation reuses a persistent estimator."""
    estimator = _PathLengthEstimator(
        path_length_mode, path_sample_size,
        rng_path if rng_path is not None else np.random.default_rng(0),
        np.random.default_rng(67867967), validation_interval=0)
    metrics, _ = _temporary_structure_metrics(G, estimator, 1)
    return metrics


def _export_micro_snapshot(micro_root: str, t: int, G: nx.Graph,
                           strategies: Dict[int, int],
                           reputation: Optional[Dict[int, float]] = None) -> None:
    """Export this layer's graph and strategies; only base has reputation."""
    moment_dir = os.path.join(micro_root, f"t={int(t)}")
    _ensure_dir(moment_dir)
    _to_adj_df(G).to_csv(os.path.join(moment_dir, "adjacency_matrix.csv"), index=False)
    nodes = sorted(int(n) for n in G.nodes())
    pd.DataFrame({"node": nodes, "strategy": [strategies[n] for n in nodes]}).to_csv(
        os.path.join(moment_dir, "strategies.csv"), index=False)
    if reputation is not None:
        pd.DataFrame({"node": nodes, "reputation": [reputation[n] for n in nodes]}).to_csv(
            os.path.join(moment_dir, "reputation.csv"), index=False)
    else:
        old_file = os.path.join(moment_dir, "reputation.csv")
        if os.path.exists(old_file):
            os.remove(old_file)


def _validate_model_parameters(T, lam, m, r, c, kappa, beta, mu, alpha, gamma, eta, theta):
    if int(T) != T or T < 0:
        raise ValueError("T must be a nonnegative integer.")
    if int(m) != m or m < 1:
        raise ValueError("m must be a positive integer to avoid isolated newborn nodes.")
    for name, value in (("lam", lam), ("mu", mu), ("eta", eta), ("theta", theta)):
        if not (0.0 <= float(value) <= 1.0):
            raise ValueError(f"{name} must be in [0, 1].")
    if not (0.0 <= beta < 1.0):
        raise ValueError("beta must be in [0, 1).")
    if not math.isfinite(kappa) or kappa <= 0:
        raise ValueError("kappa must be finite and positive.")
    for name, value in (("r", r), ("c", c), ("alpha", alpha), ("gamma", gamma)):
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative.")


def simulate_evolution(
    *, T: int, lam: float, m: int, r: float, c: float, kappa: float,
    beta: float, mu: float, alpha: float, gamma: float, eta: float, theta: float,
    adj_path: str, strat_path: str, seed: Optional[int] = None,
    path_length_mode: str = "exact", path_sample_size: int = 256,
    path_relative_tolerance: float = 0.01, path_validation_interval: int = 1000,
    record_micro: bool = False, micro_snapshot_ts: Optional[List[int]] = None,
    micro_target_run: int = 0, out_dir: Optional[str] = None,
    run_idx: Optional[int] = None,
    record_degree_distribution: bool = False,
    degree_snapshot_ts: Optional[List[int]] = None,
    record_theory_coop: bool = False,
    record_structure: Optional[bool] = None, record_game: Optional[bool] = None,
    record_other_macro: Optional[bool] = None,
    return_final_state: bool = False, **_ignored,
) -> Dict[str, Any]:
    """Run one paired experiment; only base strategy/reputation feeds growth.

    Returns each layer's metric trajectories, optional degree snapshots, and
    final degree counts. Seeds are retained in memory only. With
    ``return_final_state=True``, also return graph and state copies for tests.
    Optional micro exports are controlled by ``record_micro``.
    """
    _validate_model_parameters(T, lam, m, r, c, kappa, beta, mu, alpha, gamma, eta, theta)
    T, m = int(T), int(m)
    if seed is not None:
        # Preserve the original base model's random-call sequence.
        random.seed(int(seed))
        np.random.seed(int(seed))
    stream_seeds = {name: None if seed is None else int(seed) + offset
                    for name, offset in SEED_OFFSETS.items()}
    rng_rewire = random.Random(stream_seeds["rewiring"])
    rng_pgg = random.Random(stream_seeds["pgg_strategy"])
    estimator = _PathLengthEstimator(
        path_length_mode, path_sample_size,
        np.random.default_rng(stream_seeds["path_estimation"]),
        np.random.default_rng(stream_seeds["path_pilot"]),
        path_relative_tolerance, path_validation_interval)

    G_base = nx.from_pandas_adjacency(_read_adjacency_safely(adj_path))
    G_base.remove_edges_from(nx.selfloop_edges(G_base))
    if G_base.number_of_nodes() < 2:
        raise ValueError("The initial graph must contain at least two nodes.")
    isolated = list(nx.isolates(G_base))
    if isolated:
        raise ValueError(f"Initial graph contains isolated nodes: {isolated[:10]}")
    # Disconnected initial graphs with no isolates are allowed.
    strat_df = pd.read_csv(strat_path)
    if not {"node", "strategy"}.issubset(strat_df.columns):
        raise ValueError(f"Strategy file requires node and strategy columns: {strat_path}")
    if not strat_df["strategy"].isin([0, 1]).all():
        raise ValueError("Strategies must be binary: 0 or 1.")
    input_strategies = {int(k): int(v) for k, v in
                        strat_df.set_index("node")["strategy"].to_dict().items()}
    strategies_base = {int(u): int(input_strategies.get(int(u), 0)) for u in G_base.nodes()}
    strategies_pgg = dict(strategies_base)

    bound = _reputation_bound(alpha, beta)
    rng_reputation = np.random.default_rng(int(seed)) if seed is not None else np.random.default_rng()
    nodes0 = [int(u) for u in G_base.nodes()]
    rep0 = np.clip(rng_reputation.normal(0.0, 1.0, size=len(nodes0)), -bound, bound)
    reputation_base = {u: float(rep0[q]) for q, u in enumerate(nodes0)}

    series = {layer: {key: [] for key in SUMMARY_METRICS} for layer in LAYERS}
    degree_distributions = {layer: {} for layer in LAYERS}
    theory = {layer: [] for layer in LAYERS}
    degree_times = {int(t) for t in (degree_snapshot_ts or [])}
    micro_times = {int(t) for t in (micro_snapshot_ts or [])}
    do_micro = bool(record_micro) and out_dir is not None and run_idx is not None and int(run_idx) == int(micro_target_run)
    micro_roots = {}
    growth_triangles = []
    if do_micro:
        initial_triangles = pd.DataFrame(list_triangles(G_base), columns=["u", "v", "w"])
        for layer in LAYERS:
            micro_roots[layer] = os.path.join(out_dir, layer, "micro", f"run{micro_target_run}")
            _ensure_dir(micro_roots[layer])
            initial_triangles.to_csv(os.path.join(micro_roots[layer], "initial_triangles.csv"), index=False)

    tracker = _IncrementalStructureStats(G_base, max_nodes=len(nodes0) + T)
    G_pgg = G_base
    base_arrays = _GraphArrays(G_base)
    for t in range(T + 1):
        if t >= 1 and random.random() < lam:
            # Both entry probabilities are measured BEFORE adding the shared node.
            rho_base_before = compute_coop_ratio(G_base, strategies_base)
            rho_pgg_before = compute_coop_ratio(G_base, strategies_pgg)
            new_node = add_one_node_circle_growth(G_base, reputation_base, m=m, gamma=gamma, eta=eta)
            strategies_base[new_node] = int(random.random() < rho_base_before)
            reputation_base[new_node] = float(np.clip(rng_reputation.normal(0.0, 1.0), -bound, bound))
            strategies_pgg[new_node] = int(rng_pgg.random() < rho_pgg_before)
            base_arrays = _GraphArrays(G_base)
            if do_micro:
                for u, v, w in triangles_created_by_new_node(G_base, new_node):
                    growth_triangles.append({"t": t, "new_node": new_node, "u": u, "v": v, "w": w})

        G_pgg = (make_rewired_pgg_network(G_base, theta, rng_rewire,
                                          _arrays=base_arrays, _validated=True)
                 if t >= 1 and theta > 0.0 else G_base)
        pgg_arrays = base_arrays if G_pgg is G_base else _GraphArrays(G_pgg)
        base_metrics = tracker.update_and_get(G_base, num_edges=len(base_arrays.edges))
        if G_pgg is G_base:
            # Reuse topology statistics only; never copy the base strategies here.
            pgg_metrics = dict(base_metrics)
        else:
            pgg_metrics, _ = _temporary_structure_metrics(
                G_pgg, estimator, t, validate=(t == T or t in degree_times), _arrays=pgg_arrays)

        states = {"G_base": (G_base, strategies_base), "G_pgg": (G_pgg, strategies_pgg)}
        metrics_by_layer = {"G_base": base_metrics, "G_pgg": pgg_metrics}
        for layer, (graph, strategies) in states.items():
            values = {
                "coop_ratio": compute_coop_ratio(graph, strategies),
                "avg_degree": float(2.0 * len(base_arrays.edges) / base_arrays.n),
                "num_nodes": float(graph.number_of_nodes()),
                **metrics_by_layer[layer],
            }
            for key in SUMMARY_METRICS:
                series[layer][key].append(float(values[key]))
            if record_degree_distribution and t in degree_times:
                degree_distributions[layer][t] = degree_count_dict(graph)
            if record_theory_coop and t == 0:
                theory[layer].append(values["coop_ratio"])
            if do_micro and t in micro_times:
                _export_micro_snapshot(micro_roots[layer], t, graph, strategies,
                                       reputation_base if layer == "G_base" else None)
                if layer == "G_pgg":
                    pd.DataFrame(list_triangles(graph), columns=["u", "v", "w"]).to_csv(
                        os.path.join(micro_roots[layer], f"t={t}", "triangles.csv"), index=False)

        # Record after growth/rewiring and before the current PGG. At T, stop here.
        if t == T:
            break
        pay_base = public_goods_game_fast(G_base, strategies_base, r, c, _arrays=base_arrays)
        pay_pgg = public_goods_game_fast(G_pgg, strategies_pgg, r, c, _arrays=pgg_arrays)
        if record_theory_coop:
            # Preserve the original optional formula, evaluated per layer.
            for layer, (graph, strategies) in states.items():
                payoff = pay_base if layer == "G_base" else pay_pgg
                delta = expected_delta_cooperators_strategies(graph, strategies, payoff, kappa=kappa, mu=mu)
                n = graph.number_of_nodes()
                lam_eff = 0.0 if t == 0 else float(lam)
                factor = (n - lam_eff + 1.0) / (n * (n + 1.0))
                theory[layer].append(series[layer]["coop_ratio"][-1] + factor * delta)

        strategies_base_next = fermi_update_independent(
            G_base, strategies_base, pay_base, kappa=kappa, mu=mu)
        strategies_pgg_next = fermi_update_independent(
            G_pgg, strategies_pgg, pay_pgg, kappa=kappa, mu=mu, rng=rng_pgg)
        reputation_base = update_reputation(reputation_base, strategies_base_next, beta=beta, alpha=alpha)
        strategies_base = strategies_base_next
        strategies_pgg = strategies_pgg_next

    if do_micro:
        pd.DataFrame(growth_triangles, columns=["t", "new_node", "u", "v", "w"]).to_csv(
            os.path.join(micro_roots["G_base"], "growth_triangles.csv"), index=False)
    result = {"seed": seed, "stream_seeds": stream_seeds}
    for layer, graph in (("G_base", G_base), ("G_pgg", G_pgg)):
        result[layer] = {
            "series": series[layer], "theory_coop_ratio": theory[layer],
            "degree_distributions": degree_distributions[layer],
            "final_num_nodes": graph.number_of_nodes(),
            "final_degree_counts": degree_count_dict(graph),
        }
    if return_final_state:
        result["final_state"] = {
            "G_base": G_base.copy(), "G_pgg": G_pgg.copy(),
            "strategies_base": dict(strategies_base),
            "strategies_pgg": dict(strategies_pgg),
            "reputation_base": dict(reputation_base),
        }
    return result


def _one_run_task(kwargs: Dict[str, Any]) -> Dict[str, Any]:
    return simulate_evolution(**kwargs)


def _export_theory(layer_results, layer_root):
    theory_runs = [result["theory_coop_ratio"] for result in layer_results]
    theory_root = os.path.join(layer_root, "theory")
    _ensure_dir(theory_root)
    _merge_runs_timeseries(theory_runs).to_csv(os.path.join(theory_root, "theory_detials.csv"), index=False)
    differences = [(np.asarray(th, dtype=float) - np.asarray(res["series"]["coop_ratio"], dtype=float)).tolist()
                   for th, res in zip(theory_runs, layer_results)]
    _merge_runs_timeseries(differences).to_csv(os.path.join(theory_root, "diff_details.csv"), index=False)


def monte_carlo_simulation(
    *, num_runs: int, T: int, lam: float, m: int, r: float, c: float,
    kappa: float, beta: float, mu: float, alpha: float, gamma: float, eta: float,
    theta: float, adj_path: str, strat_path: str, out_dir: str,
    seed: Optional[int] = None, n_jobs: int = 1,
    path_length_mode: str = "exact", path_sample_size: int = 256,
    path_relative_tolerance: float = 0.01, path_validation_interval: int = 1000,
    record_micro: bool = False, micro_snapshot_ts: Optional[List[int]] = None,
    micro_target_run: int = 0, record_degree_distribution: bool = False,
    degree_snapshot_ts: Optional[List[int]] = None,
    record_theory_coop: bool = False, **_ignored,
) -> Dict[str, Any]:
    """Run independent paired experiments using ``seed + 7919 * run_idx``.

    Each run generates its own base trajectory; a single fixed base trajectory
    is not shared across runs. Export macro metrics and explicitly enabled
    degree, micro, or theory outputs. No auxiliary audit or metadata files
    are written.
    """
    if int(num_runs) != num_runs or num_runs < 1:
        raise ValueError("num_runs must be a positive integer.")
    if not os.path.isfile(adj_path) or not os.path.isfile(strat_path):
        raise FileNotFoundError(f"Missing input CSV: {adj_path} or {strat_path}")
    _ensure_dir(out_dir)
    fixed = dict(
        T=T, lam=lam, m=m, r=r, c=c, kappa=kappa, beta=beta, mu=mu,
        alpha=alpha, gamma=gamma, eta=eta, theta=theta,
        adj_path=adj_path, strat_path=strat_path,
        path_length_mode=path_length_mode, path_sample_size=path_sample_size,
        path_relative_tolerance=path_relative_tolerance,
        path_validation_interval=path_validation_interval,
        record_micro=record_micro, micro_snapshot_ts=micro_snapshot_ts,
        micro_target_run=micro_target_run,
        record_degree_distribution=record_degree_distribution,
        degree_snapshot_ts=degree_snapshot_ts, record_theory_coop=record_theory_coop,
        out_dir=out_dir,
    )
    tasks = [dict(fixed, run_idx=i, seed=None if seed is None else int(seed) + 7919 * i)
             for i in range(int(num_runs))]
    real_jobs = max(1, min(int(n_jobs or 1), int(num_runs)))
    if NUMBA_AVAILABLE:
        _warmup_numba_structure_kernels()
    else:
        warnings.warn("Numba is unavailable. Results remain valid, but path calculations will be slower.", RuntimeWarning)
    results = [None] * int(num_runs)
    if real_jobs > 1:
        with ProcessPoolExecutor(max_workers=real_jobs) as executor:
            futures = {executor.submit(_one_run_task, kw): i for i, kw in enumerate(tasks)}
            for future in as_completed(futures):
                i = futures[future]
                results[i] = future.result()
                print(f"[MC] run{i} complete; seed={tasks[i]['seed']}", flush=True)
    else:
        for i, kw in enumerate(tasks):
            results[i] = simulate_evolution(**kw)
            print(f"[MC] run{i} complete; seed={kw['seed']}", flush=True)

    merged = {}
    for layer in LAYERS:
        layer_root = os.path.join(out_dir, layer)
        layer_results = [res[layer] for res in results]
        all_runs_series = {key: [res["series"][key] for res in layer_results]
                           for key in SUMMARY_METRICS}
        _export_macro_model_details(all_runs_series, os.path.join(layer_root, "macro"))
        if record_degree_distribution:
            _export_degree_distributions(layer_results, layer_root, degree_snapshot_ts)
        if record_theory_coop:
            _export_theory(layer_results, layer_root)
        merged[layer] = {"all_runs_series": all_runs_series}

    return merged


def summarize_param_to_csv_and_excel(
    out_dir_net: str, param_name: str, param_labels: List[str],
    metrics_keys: Optional[List[str]] = None, make_excel: bool = True,
    macro_subdir: str = os.path.join("macro", "model_details"),
    summary_dir_name: Optional[str] = None,
    layer: str = "G_pgg",
) -> None:
    """Summarize one layer across parameter values without mixing the layers."""
    metrics_keys = metrics_keys or SUMMARY_METRICS
    summary_dir = os.path.join(out_dir_net, summary_dir_name or f"{param_name}_summary", layer)
    _ensure_dir(summary_dir)
    for name in LEGACY_METRIC_FILES:
        old_path = os.path.join(summary_dir, name)
        if os.path.exists(old_path):
            os.remove(old_path)
    tables = {}
    for key in metrics_keys:
        if key not in METRIC_FILE_MAP:
            continue
        filename = METRIC_FILE_MAP[key]
        frames = []
        for label in param_labels:
            path = os.path.join(out_dir_net, label, layer, macro_subdir, filename)
            if not os.path.exists(path):
                continue
            frame = pd.read_csv(path, usecols=["t", "average"]).set_index("t")
            frames.append(frame.rename(columns={"average": label}))
        if frames:
            tables[key] = pd.concat(frames, axis=1).sort_index().reset_index()
            tables[key].to_csv(os.path.join(summary_dir, filename), index=False)
    for key, filename in (("theory_coop", "theory_detials.csv"), ("theory_diff", "diff_details.csv")):
        frames = []
        for label in param_labels:
            path = os.path.join(out_dir_net, label, layer, "theory", filename)
            if os.path.isfile(path):
                frames.append(pd.read_csv(path, usecols=["t", "average"]).set_index("t").rename(columns={"average": label}))
        if frames:
            tables[key] = pd.concat(frames, axis=1).sort_index().reset_index()
            tables[key].to_csv(os.path.join(summary_dir, f"{key}.csv"), index=False)
    if make_excel and tables:
        path = os.path.join(summary_dir, f"{param_name}_summary.xlsx")
        writer = None
        for engine in ("openpyxl", "xlsxwriter"):
            try:
                writer = pd.ExcelWriter(path, engine=engine)
                break
            except ImportError:
                continue
        if writer is None:
            warnings.warn(f"Excel engine unavailable; CSV summaries were saved: {summary_dir}", RuntimeWarning)
            return
        with writer:
            for key, frame in tables.items():
                sheet_name = METRIC_FILE_MAP.get(key, key).replace(".csv", "")[:31]
                frame.to_excel(writer, sheet_name=sheet_name, index=False)
                if engine == "openpyxl":
                    sheet = writer.sheets[sheet_name]
                    sheet.freeze_panes = "B2"
                    sheet.auto_filter.ref = sheet.dimensions
                    sheet.column_dimensions["A"].width = 12


def run_param_sweep(
    *, param_name: str, param_values: list, networks: List[dict],
    base_data_dir: str, root_out: str, fixed_sim_args: dict,
    label_format: Optional[str] = None, per_value_kwargs_injector=None,
    metrics_keys: Optional[List[str]] = None, also_excel: bool = True,
) -> None:
    """Run the configured parameter sweep and export separate layer summaries."""
    root = root_out.format(param=param_name) if "{" in root_out else root_out
    _ensure_dir(root)
    injector = per_value_kwargs_injector or (lambda value: {param_name: value})
    for network in networks:
        name = network["name"]
        network_root = os.path.join(root, name)
        _ensure_dir(network_root)
        labels = []
        for value in param_values:
            label = _format_param_label(param_name, value, label_format)
            if label in labels:
                raise ValueError(f"Duplicate output label: {label}")
            labels.append(label)
            args = dict(fixed_sim_args)
            args.update(injector(value))
            args.update(
                adj_path=_build_path_from_template(base_data_dir, network["adj_template"], name, value),
                strat_path=_build_path_from_template(base_data_dir, network["strat_template"], name, value),
                out_dir=os.path.join(network_root, label))
            print(f"[SWEEP] {name}: {label}", flush=True)
            monte_carlo_simulation(**args)
        for layer in LAYERS:
            summarize_param_to_csv_and_excel(network_root, param_name, labels,
                                             metrics_keys=metrics_keys, make_excel=also_excel,
                                             layer=layer)
