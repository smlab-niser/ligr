"""
Baseline rewiring methods for comparison.
Implements REFine, DHGR, and Homophily Maximization.
"""
import torch
import numpy as np
from typing import Tuple, Set
from tqdm import tqdm
from .label_informativeness import compute_homophily


class REFine:
    """
    REFine: Rewiring for homophily with a reference graph.
    Based on Mendelman et al. (2025).

    Uses label-driven diffusion to construct reference graph,
    then randomly samples edges to add/remove.
    """

    def __init__(self, budget_ratio: float = 0.15, diffusion_steps: int = 3,
                 device: str = 'cpu', verbose: bool = True):
        """
        Initialize REFine.

        Args:
            budget_ratio: Fraction of edges to modify
            diffusion_steps: Number of diffusion iterations
            device: Device for computation
            verbose: Print progress
        """
        self.budget_ratio = budget_ratio
        self.diffusion_steps = diffusion_steps
        self.device = device
        self.verbose = verbose

    def rewire(self, edge_index: torch.Tensor, labels: torch.Tensor,
               num_nodes: int) -> torch.Tensor:
        """
        Rewire using REFine algorithm.

        Args:
            edge_index: Original edge indices [2, num_edges]
            labels: Node labels
            num_nodes: Number of nodes

        Returns:
            Rewired edge indices
        """
        edge_index = edge_index.to(self.device)
        labels = labels.to(self.device)

        # Build reference graph via label-driven diffusion
        ref_graph = self._build_reference_graph(edge_index, labels, num_nodes)

        # Sample edges to add from reference graph
        # edge_index.shape[1] counts both directions, so divide by 2 for undirected edges
        budget = int(self.budget_ratio * (edge_index.shape[1] // 2))

        edge_set = set(map(tuple, edge_index.t().cpu().numpy()))
        ref_edge_set = set(map(tuple, ref_graph.t().cpu().numpy()))

        # Candidate edges: in reference but not in original
        candidates = list(ref_edge_set - edge_set)

        if len(candidates) > budget:
            indices = np.random.choice(len(candidates), budget, replace=False)
            edges_to_add = [candidates[i] for i in indices]
        else:
            edges_to_add = candidates

        # Add edges
        num_added = 0
        if len(edges_to_add) > 0:
            # Convert list of tuples to tensor [num_edges, 2], then transpose to [2, num_edges]
            new_edges = torch.tensor(edges_to_add, dtype=edge_index.dtype,
                                    device=self.device)
            if new_edges.dim() == 1:
                # Handle single edge case: reshape [2] to [1, 2]
                new_edges = new_edges.unsqueeze(0)
            new_edges = new_edges.t()

            # Make undirected
            new_edges_rev = torch.stack([new_edges[1], new_edges[0]], dim=0)
            new_edges = torch.cat([new_edges, new_edges_rev], dim=1)

            edge_index = torch.cat([edge_index, new_edges], dim=1)
            edge_index = torch.unique(edge_index, dim=1)
            num_added = len(edges_to_add)

        if self.verbose:
            print(f"REFine: Added {num_added} edges")

        return edge_index

    def _build_reference_graph(self, edge_index: torch.Tensor, labels: torch.Tensor,
                               num_nodes: int) -> torch.Tensor:
        """
        Build reference graph using label-driven diffusion.
        """
        # Create adjacency matrix
        num_classes = labels.max().item() + 1

        # Initialize with identity (self-connections)
        A = torch.eye(num_nodes, device=self.device)

        # Add original edges
        A[edge_index[0], edge_index[1]] = 1.0

        # Normalize
        D = A.sum(dim=1, keepdim=True)
        A = A / (D + 1e-8)

        # Label propagation matrix (connect same-label nodes)
        L = torch.zeros(num_nodes, num_nodes, device=self.device)
        for c in range(num_classes):
            mask = (labels == c).float()
            L += torch.outer(mask, mask)

        L = L / (L.sum(dim=1, keepdim=True) + 1e-8)

        # Diffusion: combine structure and labels
        alpha = 0.5
        Z = A.clone()

        for _ in range(self.diffusion_steps):
            Z = alpha * torch.mm(A, Z) + (1 - alpha) * L

        # Threshold to create reference edges
        threshold = Z.mean() + Z.std()
        ref_edges = (Z > threshold).nonzero(as_tuple=False)

        # Remove self-loops
        mask = ref_edges[:, 0] != ref_edges[:, 1]
        ref_edges = ref_edges[mask].t()

        return ref_edges


class DHGR:
    """
    DHGR: Directed Heterophily Graph Rewiring.
    Based on Song et al. (2022) - "Make Heterophily Graphs Better".

    Compares neighborhood label/feature distributions and adds edges
    between similar nodes using heuristic similarity.
    """

    def __init__(self, budget_ratio: float = 0.15, k_hop: int = 2,
                 similarity_threshold: float = 0.5, device: str = 'cpu',
                 verbose: bool = True):
        """
        Initialize DHGR.

        Args:
            budget_ratio: Fraction of edges to add
            k_hop: Neighborhood hop for similarity computation
            similarity_threshold: Minimum similarity for edge addition
            device: Device for computation
            verbose: Print progress
        """
        self.budget_ratio = budget_ratio
        self.k_hop = k_hop
        self.similarity_threshold = similarity_threshold
        self.device = device
        self.verbose = verbose

    def rewire(self, edge_index: torch.Tensor, labels: torch.Tensor,
               num_nodes: int) -> torch.Tensor:
        """
        Rewire using DHGR algorithm.

        Args:
            edge_index: Original edge indices
            labels: Node labels
            num_nodes: Number of nodes

        Returns:
            Rewired edge indices
        """
        edge_index = edge_index.to(self.device)
        labels = labels.to(self.device)

        # Compute k-hop neighborhoods
        neighborhoods = self._compute_neighborhoods(edge_index, num_nodes)

        # Sample node pairs and compute similarity
        # edge_index.shape[1] counts both directions, so divide by 2 for undirected edges
        budget = int(self.budget_ratio * (edge_index.shape[1] // 2))
        edge_set = set(map(tuple, edge_index.t().cpu().numpy()))

        edges_to_add = []

        if self.verbose:
            print(f"DHGR: Computing similarities (budget: {budget})")

        # Sample candidate pairs
        num_samples = min(budget * 100, num_nodes * 50)
        for _ in range(num_samples):
            u = np.random.randint(0, num_nodes)
            v = np.random.randint(0, num_nodes)

            if u == v or (u, v) in edge_set:
                continue

            # Compute neighborhood similarity
            sim = self._compute_similarity(neighborhoods, labels, u, v)

            if sim > self.similarity_threshold:
                edges_to_add.append((u, v))

            if len(edges_to_add) >= budget:
                break

        # Add edges
        num_added = 0
        if len(edges_to_add) > 0:
            # Convert list of tuples to tensor [num_edges, 2], then transpose to [2, num_edges]
            new_edges = torch.tensor(edges_to_add, dtype=edge_index.dtype,
                                    device=self.device)
            if new_edges.dim() == 1:
                # Handle single edge case: reshape [2] to [1, 2]
                new_edges = new_edges.unsqueeze(0)
            new_edges = new_edges.t()

            # Make undirected
            new_edges_rev = torch.stack([new_edges[1], new_edges[0]], dim=0)
            new_edges = torch.cat([new_edges, new_edges_rev], dim=1)

            edge_index = torch.cat([edge_index, new_edges], dim=1)
            edge_index = torch.unique(edge_index, dim=1)
            num_added = len(edges_to_add)

        if self.verbose:
            print(f"DHGR: Added {num_added} edges")

        return edge_index

    def _compute_neighborhoods(self, edge_index: torch.Tensor,
                              num_nodes: int) -> dict:
        """
        Compute k-hop neighborhoods for all nodes.
        """
        neighborhoods = {i: set([i]) for i in range(num_nodes)}

        # Build adjacency list
        adj = {i: set() for i in range(num_nodes)}
        for i in range(edge_index.shape[1]):
            u, v = edge_index[0, i].item(), edge_index[1, i].item()
            adj[u].add(v)

        # Expand neighborhoods
        for _ in range(self.k_hop):
            new_neighborhoods = {}
            for node, neighbors in neighborhoods.items():
                expanded = set(neighbors)
                for n in neighbors:
                    expanded.update(adj[n])
                new_neighborhoods[node] = expanded
            neighborhoods = new_neighborhoods

        return neighborhoods

    def _compute_similarity(self, neighborhoods: dict, labels: torch.Tensor,
                           u: int, v: int) -> float:
        """
        Compute neighborhood label distribution similarity.
        """
        # Get label distributions in neighborhoods
        labels_u = [labels[n].item() for n in neighborhoods[u]]
        labels_v = [labels[n].item() for n in neighborhoods[v]]

        # Compute distribution overlap (Jaccard similarity on label sets)
        set_u = set(labels_u)
        set_v = set(labels_v)

        if len(set_u) == 0 or len(set_v) == 0:
            return 0.0

        intersection = len(set_u & set_v)
        union = len(set_u | set_v)

        return intersection / union if union > 0 else 0.0


class HomophilyMaximization:
    """
    Baseline that greedily maximizes edge homophily.
    Adds edges between same-label nodes and removes edges between different-label nodes.
    """

    def __init__(self, budget_ratio: float = 0.15, add_edges: bool = True,
                 delete_edges: bool = False, device: str = 'cpu', verbose: bool = True):
        """
        Initialize Homophily Maximization.

        Args:
            budget_ratio: Fraction of edges to modify
            add_edges: Whether to add edges
            delete_edges: Whether to delete edges
            device: Device for computation
            verbose: Print progress
        """
        self.budget_ratio = budget_ratio
        self.add_edges = add_edges
        self.delete_edges = delete_edges
        self.device = device
        self.verbose = verbose

    def rewire(self, edge_index: torch.Tensor, labels: torch.Tensor,
               num_nodes: int) -> torch.Tensor:
        """
        Rewire to maximize homophily.

        Args:
            edge_index: Original edge indices
            labels: Node labels
            num_nodes: Number of nodes

        Returns:
            Rewired edge indices
        """
        edge_index = edge_index.to(self.device)
        labels = labels.to(self.device)

        # edge_index.shape[1] counts both directions, so divide by 2 for undirected edges
        budget = int(self.budget_ratio * (edge_index.shape[1] // 2))

        initial_homophily = compute_homophily(edge_index, labels)

        # Edge addition: add same-label edges
        if self.add_edges:
            edge_index = self._add_same_label_edges(edge_index, labels, num_nodes, budget)

        # Edge deletion: remove different-label edges
        if self.delete_edges:
            edge_index = self._remove_diff_label_edges(edge_index, labels, budget)

        final_homophily = compute_homophily(edge_index, labels)

        if self.verbose:
            print(f"Homophily Max: {initial_homophily:.4f} -> {final_homophily:.4f}")

        return edge_index

    def _add_same_label_edges(self, edge_index: torch.Tensor, labels: torch.Tensor,
                              num_nodes: int, budget: int) -> torch.Tensor:
        """
        Add edges between same-label nodes.
        """
        edge_set = set(map(tuple, edge_index.t().cpu().numpy()))
        edges_to_add = []

        # Sample random same-label pairs
        num_samples = budget * 100
        for _ in range(num_samples):
            u = np.random.randint(0, num_nodes)
            v = np.random.randint(0, num_nodes)

            if u == v or (u, v) in edge_set:
                continue

            if labels[u].item() == labels[v].item():
                edges_to_add.append((u, v))

            if len(edges_to_add) >= budget:
                break

        # Add edges
        num_added = 0
        if len(edges_to_add) > 0:
            # Convert list of tuples to tensor [num_edges, 2], then transpose to [2, num_edges]
            new_edges = torch.tensor(edges_to_add, dtype=edge_index.dtype,
                                    device=self.device)
            if new_edges.dim() == 1:
                # Handle single edge case: reshape [2] to [1, 2]
                new_edges = new_edges.unsqueeze(0)
            new_edges = new_edges.t()

            # Make undirected
            new_edges_rev = torch.stack([new_edges[1], new_edges[0]], dim=0)
            new_edges = torch.cat([new_edges, new_edges_rev], dim=1)

            edge_index = torch.cat([edge_index, new_edges], dim=1)
            edge_index = torch.unique(edge_index, dim=1)
            num_added = len(edges_to_add)

            if self.verbose:
                print(f"Added {num_added} same-label edges")

        return edge_index

    def _remove_diff_label_edges(self, edge_index: torch.Tensor, labels: torch.Tensor,
                                budget: int) -> torch.Tensor:
        """
        Remove edges between different-label nodes.
        """
        # Find different-label edges
        src_labels = labels[edge_index[0]]
        dst_labels = labels[edge_index[1]]
        diff_mask = src_labels != dst_labels

        diff_indices = torch.where(diff_mask)[0]

        # Sample edges to remove
        if len(diff_indices) > budget:
            indices_to_remove = diff_indices[torch.randperm(len(diff_indices))[:budget]]
        else:
            indices_to_remove = diff_indices

        # Create mask to keep edges
        mask = torch.ones(edge_index.shape[1], dtype=torch.bool, device=self.device)
        mask[indices_to_remove] = False

        edge_index = edge_index[:, mask]

        if self.verbose:
            print(f"Removed {len(indices_to_remove)} different-label edges")

        return edge_index
