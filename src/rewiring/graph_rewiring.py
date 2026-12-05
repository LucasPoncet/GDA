import numpy as np

def to_adjacency(edges, n):
    A = np.zeros((n, n))
    for (i, j) in edges.T:
        A[i, j] = 1.0
        A[j, i] = 1.0
    return A

def to_edge_index(A):
    edges = []
    n = A.shape[0]
    for i in range(n):
        for j in range(n):
            if A[i, j] == 1.0:
                edges.append((i, j))
    return np.array(edges, dtype=np.int64).reshape(-1, 2).T

def add_edge(A, edge):
    i, j = edge
    B = A.copy()
    B[i, j] = 1.0
    B[j, i] = 1.0
    return B

def edges(A):
    edges_list = []
    n = A.shape[0]
    for i in range(n):
        for j in range(i + 1, n):
            if A[i, j] != 0:
                edges_list.append((i, j))
    return edges_list

def non_edges(A):
    non_edges_list = []
    n = A.shape[0]
    for i in range(n):
        for j in range(i + 1, n):
            if A[i, j] == 0:
                non_edges_list.append((i, j))
    return non_edges_list

def forman_curvature(A, u, v):
    degree_u = 0
    degree_v = 0
    common_neighbors = 0
    for i in range(A.shape[0]):
        degree_u += A[u, i]
        degree_v += A[v, i]
        if A[u, i] != 0 and A[v, i] != 0:
            common_neighbors += 1
            
    return 4 - degree_u - degree_v + 3 * common_neighbors

def min_curvature(A):
    return min(forman_curvature(A, u, v) for (u, v) in edges(A))

def lambda1(A):
    n = A.shape[0]
    D_inv_sqrt = np.diag(1 / np.sqrt(A.sum(axis=1)))
    L = np.eye(n) - D_inv_sqrt @ A @ D_inv_sqrt
    return np.linalg.eigvalsh(L)[1]

def random_step(A, rng):
    """Add a non-edge drawn uniformly at random with the given generator"""
    candidates = non_edges(A)
    return candidates[rng.integers(len(candidates))]

def curvature_step(A, rng=None):
    """Add a triangle to the edge with the lowest curvature, choosing the addition that maximizes the graph's minimum curvature"""
    sorted_edges = sorted(edges(A), key=lambda e: forman_curvature(A, e[0], e[1]))
    for u, v in sorted_edges:
        candidates = []
        for j in range(A.shape[0]):
            if A[v, j] != 0 and j != u and A[u, j] == 0:
                candidates.append((u, j))
        for i in range(A.shape[0]):
            if A[u, i] != 0 and i != v and A[v, i] == 0:
                candidates.append((v, i))

        if candidates:
            best_edge = candidates[0]
            best_curvature = min_curvature(add_edge(A, best_edge))
            for edge in candidates[1:]:
                curvature = min_curvature(add_edge(A, edge))
                if curvature > best_curvature:
                    best_edge = edge
                    best_curvature = curvature
            return best_edge

def spectral_step(A, rng=None):
    """Add the non-edge whose addition gives the largest spectral gap"""
    best_edge = None
    best_value = -np.inf
    for edge in non_edges(A):
        value = lambda1(add_edge(A, edge))
        if value > best_value:
            best_edge = edge
            best_value = value

    return best_edge

def rewire(A, step, k, seed=0):
    """Add k edges to A each chosen by step(A, rng)"""
    rng = np.random.default_rng(seed)
    for _ in range(k):
        A = add_edge(A, step(A, rng))
    return A