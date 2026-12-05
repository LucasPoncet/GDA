import numpy as np
import torch

from src.data.synthetic import to_pyg
from src.graphs.clique_path import generate_clique_path_transfer_graph
from src.graphs.ring import generate_ring_transfer_graph
from src.graphs.tree import generate_tree_transfer_graph
from src.metrics.sensitivity import jacobian_sensitivity
from src.models.mpnn import MPNN
from src.rewiring.graph_rewiring import curvature_step, random_step, rewire, spectral_step, to_adjacency, to_edge_index

k = 2
n_seeds = 20
n_draws = 20

# All three graphs have source-target distance 8
tree_edges, tree_x, tree_y, _, _, _ = generate_tree_transfer_graph(4, class_index=0)
graphs = {
    "Ring": generate_ring_transfer_graph(16, class_index=0),
    "Clique path": generate_clique_path_transfer_graph(14, class_index=0),
    "Tree": (tree_edges, tree_x, tree_y, 15, 30, 8),
}

methods = {
    "None": None,
    "Random": random_step,
    "Curvature": curvature_step,
    "Spectral": spectral_step,
}

for name, (edges, x, y, readout, info, d) in graphs.items():
    A = to_adjacency(edges, x.shape[0])
    print(f"\n{name}")

    for method, step in methods.items():
        values = []

        if method == "Random":
            draws = n_draws
        else:
            draws = 1

        for draw in range(draws):
            B = A.copy()
            if step is not None:
                B = rewire(B, step, k, seed=draw)

            # Keep the original depth to compare only topology changes
            data = to_pyg(to_edge_index(B), x, y, readout, info, d)

            sensitivities = []
            for seed in range(n_seeds):
                torch.manual_seed(seed)
                model = MPNN(input_dim=x.shape[1], hidden_dim=64, num_layers=d, normalize=True)
                sensitivities.append(jacobian_sensitivity(model, data)[-1])

            values.append(np.median(sensitivities))

        line = f"{method}: {np.median(values)}"
        if method == "Random":
            q1, q3 = np.percentile(values, [25, 75])
            line += f"  (quartiles {q1} - {q3})"
        print(line)