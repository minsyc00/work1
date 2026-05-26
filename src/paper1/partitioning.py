from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .graph_builder import GraphData


@dataclass(frozen=True)
class PartitionResult:
    # Mapping node -> subgraph id in [0, k-1]
    phi: np.ndarray
    # Tree edges for each subgraph (spanning tree)
    tree_edges: List[List[Tuple[int, int]]]
    # Node sets for each subgraph
    node_sets: List[Set[int]]
    # Total weights for each subgraph
    subgraph_weights: np.ndarray


def partition_graph(graph: GraphData, *, k: int, seed: int = 0) -> PartitionResult:
    if not graph.subregions:
        raise ValueError("Empty graph")
    if k <= 0:
        raise ValueError("k must be positive")
    n = len(graph.subregions)
    if k > n:
        raise ValueError("k cannot exceed number of nodes")

    rng = np.random.default_rng(seed)
    w = graph.node_weights
    centers = graph.centers
    adj = graph.adjacency_list()
    total_w = float(np.sum(w))
    avg_w = total_w / k
    min_node_w = float(np.min(w))

    # --- Algorithm 1: Subgraph Initialization (strict control flow) ---
    # (Paper) Initialize each subgraph S[j] using weighted k-means centroids,
    # then expand with a boundary-edge driven candidate set Γ_j until all nodes
    # are assigned.

    # Select initial seed nodes (S0[j]) via weighted k-means (as described in text).
    centroids = _weighted_kmeans_init(centers, w, k, rng=rng)
    centroids = _weighted_kmeans(centers, w, centroids, rng=rng, iters=25)

    init_nodes: List[int] = []
    used: Set[int] = set()
    for j in range(k):
        dists = np.linalg.norm(centers - centroids[j], axis=1)
        order = np.argsort(dists)
        picked: Optional[int] = None
        for cand in order:
            cand_i = int(cand)
            if cand_i not in used:
                picked = cand_i
                used.add(cand_i)
                break
        if picked is None:
            # Deterministic fallback for degenerate cases.
            remaining = [idx for idx in range(n) if idx not in used]
            picked = int(rng.choice(remaining))
            used.add(picked)
        init_nodes.append(picked)

    node_sets: List[Set[int]] = [set([v0]) for v0 in init_nodes]
    # Subgraph weights W[j].
    sub_weights = np.array([float(w[list(s)[0]]) for s in node_sets], dtype=float)
    # Node-to-subgraph label φ[u].
    phi = -np.ones((n,), dtype=int)
    for sj in range(k):
        phi[list(node_sets[sj])[0]] = sj

    # Maintain internal edge sets E[j] (used only for traceability / strictness).
    sub_edges: List[Set[Tuple[int, int]]] = [set() for _ in range(k)]
    for sj in range(k):
        for u in node_sets[sj]:
            for v in adj[u]:
                if v in node_sets[sj]:
                    a, b = (min(int(u), int(v)), max(int(u), int(v)))
                    sub_edges[sj].add((a, b))

    unassigned: Set[int] = set(range(n)) - used

    # Expansion Phase: while |φ| < |V| do for j=1..k do ... (Algorithm 1).
    while len(used) < n:
        for j in range(k):
            if len(used) >= n:
                break

            # Boundary edge set B_j : edges (u,v) with u in S[j], v unassigned.
            boundary_edges: List[Tuple[int, int]] = []
            for u in node_sets[j]:
                for v in adj[u]:
                    v_i = int(v)
                    if v_i in unassigned:
                        boundary_edges.append((int(u), v_i))

            # Candidate node set Γ_j is the set of boundary endpoints in unassigned.
            gamma = {v for (_u, v) in boundary_edges}
            if not gamma:
                continue

            # Select u* based on eq.(7):
            # u* = arg min_{u∈Γ_j} |W[j] + w(u) - avg_w|.
            best_u: Optional[int] = None
            best_cost: Optional[float] = None
            for u in gamma:
                cost = abs((sub_weights[j] + float(w[u])) - avg_w)
                if best_cost is None or cost < best_cost:
                    best_cost = cost
                    best_u = int(u)
            if best_u is None:
                continue

            # Update node set S[j].
            node_sets[j].add(best_u)
            used.add(best_u)
            unassigned.remove(best_u)

            # Update subgraph weight W[j].
            sub_weights[j] += float(w[best_u])

            # Update label φ[u*] <- j.
            phi[best_u] = j

            # Update internal edge set E[j]:
            # add (best_u, v) for v in current neighbors of best_u already in S[j].
            for v in adj[best_u]:
                v_i = int(v)
                if v_i in node_sets[j]:
                    a, b = (min(best_u, v_i), max(best_u, v_i))
                    sub_edges[j].add((a, b))

    # At this point, {S[j]} partition V and φ is complete.
    # Algorithm 2 will refine the partition; we keep node_sets and φ.

    # --- Algorithm 2: Subgraph Balancing via Node Migration and Swap (strict structure) ---
    # This section follows the control flow described in Algorithm 2 and
    # uses eq.(10)(11)(12) to select migration/swaps with connectivity constraints.

    def is_connected(nodes: Set[int]) -> bool:
        if not nodes:
            return False
        start = next(iter(nodes))
        visited = {start}
        stack = [start]
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if v in nodes and v not in visited:
                    visited.add(v)
                    stack.append(v)
        return visited == nodes

    def imbalance_objective(node_sets_local: List[Set[int]]) -> float:
        weights_local = np.array(
            [np.sum(w[list(s)]) if s else 0.0 for s in node_sets_local], dtype=float
        )
        diffs = weights_local - avg_w
        return float(np.sum(diffs * diffs))

    def boundary_edge_set(si_nodes: Set[int]) -> List[Tuple[int, int, int]]:
        """Return boundary edges as (u, v, sv) where u in Si, v not in Si, sv=phi[v]."""
        edges: List[Tuple[int, int, int]] = []
        for u in si_nodes:
            for v in adj[u]:
                v_i = int(v)
                if v_i not in si_nodes:
                    edges.append((int(u), v_i, int(phi[v_i])))
        return edges

    def select_migration_subset(i: int, j: int, Ecand_ij: Set[Tuple[int, int]]) -> Optional[Set[int]]:
        """Find M* as moved node subset from Si to Sj minimizing eq.(11) under connectivity constraints.

        Ecand_ij: set of candidate pairs (u,v) with u in Si and v in Sj (phi[v]=j).
        We search over subsets of candidate u endpoints.
        """
        if not Ecand_ij:
            return None
        moved_candidates = sorted(list({u for (u, _v) in Ecand_ij}))

        # Limit search to keep runtime bounded; paper’s algorithm has pruning via boundary B.
        # In our strict-structure implementation we still enumerate exactly for small candidate sets.
        max_enum = 10
        if len(moved_candidates) > max_enum:
            moved_candidates = moved_candidates[:max_enum]

        # Objective depends on sum of moved weights only, but feasibility depends on connectivity.
        target = (subgraph_weights[i] - subgraph_weights[j]) / 2.0

        best_subset: Optional[Set[int]] = None
        best_obj: Optional[float] = None

        # Enumerate subsets up to size 3 for tractability on larger graphs.
        def iter_subsets(nodes_list: List[int]) -> List[Tuple[int, ...]]:
            from itertools import combinations

            out: List[Tuple[int, ...]] = []
            for rsz in range(1, min(4, len(nodes_list) + 1)):
                out.extend(list(combinations(nodes_list, rsz)))
            return out

        for subset in iter_subsets(moved_candidates):
            moved = set(map(int, subset))
            if len(moved) == 0:
                continue

            # Connectivity constraints:
            # Si \ moved is connected
            remaining_i = set(node_sets[i]) - moved
            if not is_connected(remaining_i):
                continue
            # Sj U moved is connected
            new_j = set(node_sets[j]) | moved
            if not is_connected(new_j):
                continue

            sum_moved_w = float(np.sum(w[list(moved)]))
            # eq.(11) objective: (W(Si)-W(Sj) - 2*sum_{(u,v)∈M} w(u))^2
            obj = (float(subgraph_weights[i] - subgraph_weights[j]) - 2.0 * sum_moved_w) ** 2
            if best_obj is None or obj < best_obj:
                best_obj = obj
                best_subset = moved

        return best_subset

    def select_swap_subset(i: int, j: int) -> Optional[Tuple[Set[int], Set[int]]]:
        """Find U/V for swap (eq.(12)) using boundary + immediate neighbor restriction."""
        # Candidate nodes are boundary nodes and their immediate neighbors within each subgraph.
        cand_i_boundary = _boundary_nodes(node_sets[i], adj, phi, i)
        cand_j_boundary = _boundary_nodes(node_sets[j], adj, phi, j)

        cand_i: Set[int] = set(cand_i_boundary)
        cand_j: Set[int] = set(cand_j_boundary)

        for u in list(cand_i_boundary):
            for v in adj[u]:
                v_i = int(v)
                if v_i in node_sets[i]:
                    cand_i.add(v_i)
        for u in list(cand_j_boundary):
            for v in adj[u]:
                v_i = int(v)
                if v_i in node_sets[j]:
                    cand_j.add(v_i)

        cand_i_list = sorted(list(cand_i))
        cand_j_list = sorted(list(cand_j))

        if not cand_i_list or not cand_j_list:
            return None

        # Limit enumeration.
        max_enum = 8
        cand_i_list = cand_i_list[:max_enum]
        cand_j_list = cand_j_list[:max_enum]

        def iter_subsets(nodes_list: List[int]) -> List[Tuple[int, ...]]:
            from itertools import combinations

            out: List[Tuple[int, ...]] = []
            for rsz in range(1, min(3, len(nodes_list) + 1)):
                out.extend(list(combinations(nodes_list, rsz)))
            return out

        best_pair: Optional[Tuple[Set[int], Set[int]]] = None
        best_obj: Optional[float] = None

        for Ui in iter_subsets(cand_i_list):
            U = set(map(int, Ui))
            new_i = (set(node_sets[i]) - U)
            if not new_i:
                continue
            for Vj in iter_subsets(cand_j_list):
                V = set(map(int, Vj))
                if not V:
                    continue

                new_i2 = new_i | V
                new_j = (set(node_sets[j]) - V) | U

                if not is_connected(new_i2) or not is_connected(new_j):
                    continue

                sum_u = float(np.sum(w[list(U)]))
                sum_v = float(np.sum(w[list(V)]))
                # eq.(12): |(Wi-Wj) - 2(sumU-sumV)| (with abs)
                obj = abs(float(subgraph_weights[i] - subgraph_weights[j]) - 2.0 * (sum_u - sum_v))
                if best_obj is None or obj < best_obj:
                    best_obj = obj
                    best_pair = (U, V)

        return best_pair

    eps = min_node_w
    max_iter = 200
    iteration = 0
    while iteration <= max_iter:
        iteration += 1
        S_prev = [set(s) for s in node_sets]

        subgraph_weights = np.array([np.sum(w[list(s)]) if s else 0.0 for s in node_sets], dtype=float)

        # Main loop: for i=1..k do ...
        for i in range(k):
            avg_val = avg_w
            if subgraph_weights[i] <= avg_val + eps:
                continue

            # Boundary edges B_i
            Bi = boundary_edge_set(node_sets[i])
            if not Bi:
                continue

            # Candidate edge set Ecand by eq.(10), using the directional overload-to-neighbor gap Wi - Wj.
            # Ecand = argmax_{(u,v)∈Bi} |W(Sphi(u)) - W(Sphi(v))|
            max_diff = None
            for (_u, _v, sv) in Bi:
                diff = float(subgraph_weights[i] - subgraph_weights[sv])
                max_diff = diff if max_diff is None else max(max_diff, diff)

            assert max_diff is not None
            if max_diff <= 1e-12:
                continue
            Ecand_edges = {
                (u, v)
                for (u, v, sv) in Bi
                if float(subgraph_weights[i] - subgraph_weights[sv]) >= max_diff - 1e-12
            }

            # Try migration first (eq.(11))
            migrated = False
            target_subs = sorted(list({int(phi[v]) for (_u, v) in Ecand_edges}))
            for j in target_subs:
                # Collect candidate pairs for this specific j.
                Ecand_ij = {(u, v) for (u, v) in Ecand_edges if int(phi[v]) == j}
                moved_subset = select_migration_subset(i, j, Ecand_ij)
                if not moved_subset:
                    continue

                # Apply temporarily and accept if global imbalance decreases.
                node_sets_tmp = [set(s) for s in node_sets]
                node_sets_tmp[i] = node_sets_tmp[i] - moved_subset
                node_sets_tmp[j] = node_sets_tmp[j] | moved_subset

                if not is_connected(node_sets_tmp[i]) or not is_connected(node_sets_tmp[j]):
                    continue

                obj_before = imbalance_objective(node_sets)
                obj_after = imbalance_objective(node_sets_tmp)
                if obj_after + 1e-12 < obj_before:
                    # Commit
                    node_sets = node_sets_tmp
                    for u in moved_subset:
                        phi[u] = j
                    migrated = True
                    break

            if migrated:
                continue

            # If no migration applied, attempt swap (eq.(12)) for some target j.
            # We choose the most promising j among target_subs by local objective.
            best_swap: Optional[Tuple[int, Set[int], Set[int]]] = None
            obj_best: Optional[float] = None
            for j in target_subs:
                swap_pair = select_swap_subset(i, j)
                if swap_pair is None:
                    continue
                U, V = swap_pair
                node_sets_tmp = [set(s) for s in node_sets]
                node_sets_tmp[i] = (node_sets_tmp[i] - U) | V
                node_sets_tmp[j] = (node_sets_tmp[j] - V) | U
                if not is_connected(node_sets_tmp[i]) or not is_connected(node_sets_tmp[j]):
                    continue
                obj_before = imbalance_objective(node_sets)
                obj_after = imbalance_objective(node_sets_tmp)
                if obj_after + 1e-12 < obj_before:
                    if obj_best is None or obj_after < obj_best:
                        obj_best = obj_after
                        best_swap = (j, U, V)

            if best_swap is not None:
                j, U, V = best_swap
                node_sets[i] = (node_sets[i] - U) | V
                node_sets[j] = (node_sets[j] - V) | U
                for u in U:
                    phi[u] = j
                for v in V:
                    phi[v] = i

        # If S == S_prev, finalize by returning current partition.
        if all(S_prev[idx] == node_sets[idx] for idx in range(k)):
            break

    # Build tree edges (spanning tree) for each subgraph assignment.
    # Ensure each subgraph node set is connected; if not, repair by moving
    # extra connected components to neighboring subgraphs.
    node_sets = _repair_disconnected_subgraphs(node_sets, adj, phi, k=k, w=w, avg_w=avg_w)
    sub_weights = np.array([np.sum(w[list(s)]) if s else 0.0 for s in node_sets], dtype=float)

    def induced_subgraph_mst(nodes_local: Set[int]) -> List[Tuple[int, int]]:
        ids = sorted(int(v) for v in nodes_local)
        if len(ids) <= 1:
            return []

        parent: Dict[int, int] = {v: v for v in ids}
        rank: Dict[int, int] = {v: 0 for v in ids}

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> bool:
            ra, rb = find(a), find(b)
            if ra == rb:
                return False
            if rank[ra] < rank[rb]:
                parent[ra] = rb
            elif rank[ra] > rank[rb]:
                parent[rb] = ra
            else:
                parent[rb] = ra
                rank[ra] += 1
            return True

        weighted_edges: List[Tuple[float, int, int]] = []
        for edge_idx, (u, v) in enumerate(graph.edges):
            if u in nodes_local and v in nodes_local:
                a, b = (int(u), int(v)) if int(u) <= int(v) else (int(v), int(u))
                weighted_edges.append((float(graph.edge_weights[edge_idx]), a, b))
        weighted_edges.sort(key=lambda t: (t[0], t[1], t[2]))

        mst: List[Tuple[int, int]] = []
        for _w_e, u, v in weighted_edges:
            if union(u, v):
                mst.append((u, v))
                if len(mst) == len(ids) - 1:
                    break
        return mst

    tree_edges: List[List[Tuple[int, int]]] = [[] for _ in range(k)]
    for i in range(k):
        nodes = list(node_sets[i])
        if not nodes:
            continue
        edges_i = induced_subgraph_mst(node_sets[i])
        if len(node_sets[i]) > 1 and len(edges_i) < len(node_sets[i]) - 1:
            root = nodes[0]
            parent = {root: None}
            stack = [root]
            while stack:
                u = stack.pop()
                for v in adj[u]:
                    if v in node_sets[i] and v not in parent:
                        parent[v] = u
                        stack.append(v)
            edges_i = []
            for v, p in parent.items():
                if p is None:
                    continue
                a, b = (int(p), int(v))
                if a == b:
                    continue
                edges_i.append((a, b))
        tree_edges[i] = edges_i

    return PartitionResult(
        phi=phi,
        tree_edges=tree_edges,
        node_sets=node_sets,
        subgraph_weights=sub_weights,
    )


def _repair_disconnected_subgraphs(
    node_sets: List[Set[int]],
    adj: List[List[int]],
    phi: np.ndarray,
    *,
    k: int,
    w: np.ndarray,
    avg_w: float,
) -> List[Set[int]]:
    """Repair connectivity of subgraphs by moving smaller components.

    Heuristic: if a subgraph splits into multiple connected components,
    keep the largest component and reassign the others to a neighboring
    subgraph that preserves connectivity.
    """
    rng = np.random.default_rng(0)

    def induced_components(nodes: Set[int]) -> List[Set[int]]:
        if not nodes:
            return []
        comps: List[Set[int]] = []
        unvisited = set(nodes)
        while unvisited:
            start = next(iter(unvisited))
            stack = [start]
            comp = set()
            unvisited.remove(start)
            while stack:
                u = stack.pop()
                comp.add(u)
                for v in adj[u]:
                    if v in nodes and v in unvisited:
                        unvisited.remove(v)
                        stack.append(v)
            comps.append(comp)
        return comps

    def is_connected(nodes: Set[int]) -> bool:
        if not nodes:
            return False
        start = next(iter(nodes))
        visited = {start}
        stack = [start]
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if v in nodes and v not in visited:
                    visited.add(v)
                    stack.append(v)
        return visited == nodes

    # Repair one subgraph at a time.
    for sid in range(k):
        comps = induced_components(node_sets[sid])
        if len(comps) <= 1:
            continue

        comps = sorted(comps, key=lambda c: float(np.sum(w[list(c)])), reverse=True)
        keep_comp = comps[0]
        extra_comps = comps[1:]

        # Remove extra components from current subgraph.
        nodes_to_move: List[int] = []
        for comp in extra_comps:
            nodes_to_move.extend(list(comp))
            node_sets[sid].difference_update(comp)

        for u in nodes_to_move:
            phi[u] = -1

        # Reassign each extra component to a neighboring subgraph.
        for comp in extra_comps:
            # Candidate target subgraphs are those adjacent to this component.
            neighbor_subs: set[int] = set()
            for u in comp:
                for v in adj[u]:
                    sj = int(phi[v])
                    if sj >= 0 and sj != sid:
                        neighbor_subs.add(sj)
            if not neighbor_subs:
                # Fallback: pick a random subgraph.
                target = int(rng.integers(0, k))
            else:
                # Choose target that minimizes objective after move (approx).
                best_target = None
                best_obj = None
                for sj in neighbor_subs:
                    if sj == sid:
                        continue
                    # Connectivity check for target after adding comp.
                    target_nodes_new = set(node_sets[sj]) | set(comp)
                    if not is_connected(target_nodes_new):
                        continue
                    # Connectivity of leftover sid is already satisfied (keep largest).
                    weights = np.array(
                        [np.sum(w[list(s)]) if s else 0.0 for s in node_sets], dtype=float
                    )
                    weights[sid] = np.sum(w[list(node_sets[sid])]) if node_sets[sid] else 0.0
                    weights[sj] = np.sum(w[list(target_nodes_new)]) if target_nodes_new else 0.0
                    diffs = weights - avg_w
                    obj = float(np.sum(diffs * diffs))
                    if best_obj is None or obj < best_obj:
                        best_obj = obj
                        best_target = sj

                target = int(best_target) if best_target is not None else int(next(iter(neighbor_subs)))

            # Apply assignment.
            node_sets[target].update(comp)
            for u in comp:
                phi[u] = target

        # Final connectivity check; if still broken, do nothing (smoke test will flag).
    return node_sets


def _weighted_kmeans_init(
    X: np.ndarray, w: np.ndarray, k: int, *, rng: np.random.Generator
) -> np.ndarray:
    # Choose first centroid by weight-biased sampling; remaining by k-means++ style.
    n = X.shape[0]
    w = np.maximum(w, 0.0)
    prob = w / np.sum(w)
    first = int(rng.choice(n, p=prob))
    centroids = [X[first]]

    for _ in range(1, k):
        # Distance squared to closest centroid.
        D2 = np.min([np.sum((X - c) ** 2, axis=1) for c in centroids], axis=0)
        # Weighted k-means++: also multiply by node weight.
        score = prob * D2
        if np.allclose(score, 0.0):
            cand = int(rng.choice(n))
        else:
            score = score / np.sum(score)
            cand = int(rng.choice(n, p=score))
        centroids.append(X[cand])
    return np.stack(centroids, axis=0)


def _weighted_kmeans(
    X: np.ndarray, w: np.ndarray, centroids: np.ndarray, *, rng: np.random.Generator, iters: int
) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    w = np.asarray(w, dtype=float).reshape(-1)
    k = centroids.shape[0]
    for _ in range(iters):
        # Assign to nearest centroid.
        dists = np.linalg.norm(X[:, None, :] - centroids[None, :, :], axis=2)
        labels = np.argmin(dists, axis=1)
        new_centroids = centroids.copy()
        for i in range(k):
            mask = labels == i
            if not np.any(mask):
                # Reinitialize empty cluster.
                new_centroids[i] = X[int(rng.integers(0, X.shape[0]))]
                continue
            ww = w[mask]
            pts = X[mask]
            s = np.sum(ww)
            if s <= 0:
                new_centroids[i] = np.mean(pts, axis=0)
            else:
                new_centroids[i] = (pts * ww[:, None]).sum(axis=0) / s
        centroids = new_centroids
    return centroids


def _boundary_nodes(nodes: Set[int], adj: List[List[int]], phi: np.ndarray, sid: int) -> List[int]:
    boundary: List[int] = []
    for u in nodes:
        for v in adj[u]:
            if int(phi[v]) != sid:
                boundary.append(u)
                break
    return boundary

