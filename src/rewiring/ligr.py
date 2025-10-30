"""
LIGR: Label Informativeness-Guided Rewiring algorithm.
Implements Algorithm 1 from the paper.
"""
import torch
import numpy as np
from typing import Tuple, Optional, List
from tqdm import tqdm
from .label_informativeness import (
    compute_label_informativeness,
    compute_edge_label_counts,
    check_edge_addition_condition,
    check_edge_deletion_condition
)


class LIGR:
    """
    Label Informativeness-Guided Rewiring.

    Rewires graph to maximize Label Informativeness using greedy edge addition/deletion.
    """

    def __init__(self, threshold: float = 1.31, budget_ratio: float = 0.15,
                 add_edges: bool = True, delete_edges: bool = True,
                 device: str = 'cpu', verbose: bool = True, track_dynamics: bool = False,
                 max_homophily_change: Optional[float] = None):
        """
        Initialize LIGR.

        Args:
            threshold: Threshold t for edge addition/deletion conditions (default 1.31)
            budget_ratio: Maximum fraction of edges to add/delete (default 0.15)
            add_edges: Whether to add edges
            delete_edges: Whether to delete edges
            device: Device for computation
            verbose: Whether to print progress
            track_dynamics: Whether to track detailed dynamics (LI, accuracy, edge count)
            max_homophily_change: Maximum allowed change in homophily (None = no limit)
        """
        self.threshold = threshold
        self.budget_ratio = budget_ratio
        self.add_edges = add_edges
        self.delete_edges = delete_edges
        self.device = device
        self.verbose = verbose
        self.track_dynamics = track_dynamics
        self.max_homophily_change = max_homophily_change

        # Tracking
        self.li_history = []
        self.accuracy_history = []
        self.edge_count_history = []
        self.iteration_history = []
        self.edges_added = 0
        self.edges_deleted = 0
        self.homophily_history = []

        # For dynamics tracking
        self._model = None
        self._data = None
        self._eval_mask = None

    def rewire(self, edge_index: torch.Tensor, labels: torch.Tensor,
               num_nodes: int, num_classes: int) -> torch.Tensor:
        """
        Rewire graph to maximize Label Informativeness.

        Args:
            edge_index: Original edge indices [2, num_edges]
            labels: Node labels [num_nodes]
            num_nodes: Number of nodes
            num_classes: Number of classes

        Returns:
            Rewired edge indices [2, num_edges']
        """
        edge_index = edge_index.to(self.device)
        labels = labels.to(self.device)

        # Compute budget (consistent with other methods: REFine, DHGR, Homophily)
        # All methods use raw edge_index for budget calculation
        budget = int(self.budget_ratio * (edge_index.shape[1] // 2))

        # Remove self-loops (but do NOT call _to_undirected - other methods don't!)
        # The dataset is already mostly undirected, and we ensure new edges are bidirectional
        edge_index = self._remove_self_loops(edge_index)

        # Compute initial edge count, LI, and homophily
        initial_edge_count = edge_index.shape[1]
        initial_li = compute_label_informativeness(edge_index, labels, num_classes)
        self.li_history = [initial_li]
        
        # Import homophily computation
        from .label_informativeness import compute_homophily
        initial_homophily = compute_homophily(edge_index, labels)
        self.homophily_history = [initial_homophily]
        self.initial_homophily = initial_homophily

        if self.verbose:
            print(f"Initial LI: {initial_li:.4f}")
            print(f"Initial homophily: {initial_homophily:.4f}")
            print(f"Initial edges: {initial_edge_count} directed ({initial_edge_count//2} undirected)")
            print(f"Budget: {budget} undirected edges ({self.budget_ratio * 100:.0f}%)")
            if self.max_homophily_change is not None:
                print(f"Max homophily change: ±{self.max_homophily_change:.4f}")

        # Edge addition phase
        if self.add_edges:
            edge_index = self._add_edges_greedy(edge_index, labels, num_nodes,
                                                num_classes, budget)

        # Edge deletion phase - use remaining budget
        remaining_budget = budget - self.edges_added
        if self.delete_edges and remaining_budget > 0:
            edge_index = self._delete_edges_greedy(edge_index, labels, num_classes, remaining_budget)

        final_li = compute_label_informativeness(edge_index, labels, num_classes)
        final_homophily = compute_homophily(edge_index, labels)
        final_edge_count = edge_index.shape[1]
        
        # Calculate net change
        net_directed_change = final_edge_count - initial_edge_count
        net_undirected_change = net_directed_change // 2
        homophily_change = final_homophily - initial_homophily
        
        if self.verbose:
            print(f"\n{'='*60}")
            print(f"LIGR Rewiring Complete")
            print(f"{'='*60}")
            print(f"Initial LI: {initial_li:.4f} → Final LI: {final_li:.4f} (Δ {final_li - initial_li:+.4f})")
            print(f"Initial homophily: {initial_homophily:.4f} → Final: {final_homophily:.4f} (Δh {homophily_change:+.4f})")
            print(f"Initial edges: {initial_edge_count} directed ({initial_edge_count//2} undirected)")
            print(f"Final edges: {final_edge_count} directed ({final_edge_count//2} undirected)")
            print(f"Edges added: {self.edges_added} undirected ({self.edges_added * 2} directed)")
            print(f"Edges deleted: {self.edges_deleted} undirected ({self.edges_deleted * 2} directed)")
            print(f"Net change: {net_undirected_change:+d} undirected ({net_directed_change:+d} directed)")
            print(f"Budget: {budget} undirected edges ({self.budget_ratio * 100:.0f}%)")
            
            # Calculate budget usage
            total_modifications = self.edges_added + self.edges_deleted
            budget_usage_pct = (total_modifications / budget * 100) if budget > 0 else 0
            print(f"Total modifications: {total_modifications}/{budget} ({budget_usage_pct:.1f}%)")
            
            # Check if budget was exceeded
            if total_modifications > budget:
                print(f"⚠️  WARNING: Budget exceeded by {total_modifications - budget} edges!")
            else:
                print(f"✓ Budget respected")
            print(f"{'='*60}")

        return edge_index

    def _add_edges_greedy(self, edge_index: torch.Tensor, labels: torch.Tensor,
                         num_nodes: int, num_classes: int, budget: int) -> torch.Tensor:
        """
        Greedily add edges that increase LI (optimized with batching and early stopping).
        """
        edge_set = set(map(tuple, edge_index.t().cpu().numpy()))
        new_edges = []

        # Limit candidates based on graph size (avoid OOM)
        max_candidates = min(budget * 10, 50000)  # Cap at 50k for memory safety

        if self.verbose:
            print(f"\nEdge Addition Phase (budget: {budget})")

        # Batch approach: sample and evaluate in batches
        batch_size = min(budget, 1000)  # Process up to 1000 edges at a time
        num_batches = (budget + batch_size - 1) // batch_size

        edges_added_count = 0

        for batch_idx in range(num_batches):
            # Check if budget already reached
            if edges_added_count >= budget:
                if self.verbose:
                    print(f"Budget reached: {edges_added_count}/{budget} edges added")
                break
            
            # Check homophily budget if specified
            if self.max_homophily_change is not None:
                from .label_informativeness import compute_homophily
                current_homophily = compute_homophily(edge_index, labels)
                current_change = abs(current_homophily - self.initial_homophily)
                if current_change >= self.max_homophily_change:
                    if self.verbose:
                        print(f"Homophily budget reached: Δh = {current_change:.4f} >= {self.max_homophily_change:.4f}")
                        print(f"Stopped early after adding {edges_added_count} edges")
                    break
                self.homophily_history.append(current_homophily)
            
            # Sample fresh candidates for this batch
            current_batch_size = min(batch_size, budget - edges_added_count)
            candidates = self._sample_candidate_edges(edge_index, num_nodes, edge_set,
                                                     current_batch_size * 20)

            # Find valid edges in this batch
            valid_edges = []

            if self.verbose:
                iterator = tqdm(candidates, desc=f"Batch {batch_idx+1}/{num_batches}",
                              leave=False)
            else:
                iterator = candidates

            for u, v in iterator:
                if (u, v) in edge_set or (v, u) in edge_set:
                    continue

                # Compute actual LI change if this edge is added
                # This is slower but correct for any number of classes
                from .label_informativeness import compute_li_change_add_edge

                li_change = compute_li_change_add_edge(edge_index, labels, num_classes, u, v)

                # Add edge if it increases LI
                if li_change > 0:
                    valid_edges.append(((u, v), li_change))

                # Early stop if we have enough valid edges for current batch
                if len(valid_edges) >= current_batch_size:
                    break

            if not valid_edges:
                if self.verbose:
                    print(f"No more beneficial edges found (added {edges_added_count})")
                break

            # Sort by increase and take only what fits in budget
            valid_edges.sort(key=lambda x: x[1], reverse=True)
            # CRITICAL FIX: Ensure we don't exceed budget
            max_to_add = min(len(valid_edges), budget - edges_added_count)
            edges_to_add = valid_edges[:max_to_add]

            # Add edges to graph
            for (u, v), _ in edges_to_add:
                edge_set.add((u, v))
                edge_set.add((v, u))
                new_edges.append([u, v])
                new_edges.append([v, u])
                edges_added_count += 1

            # Update edge_index with batch
            if len(edges_to_add) > 0:
                batch_edges = [[u, v] for (u, v), _ in edges_to_add]
                batch_edges += [[v, u] for (u, v), _ in edges_to_add]
                new_edge_tensor = torch.tensor(batch_edges, dtype=edge_index.dtype,
                                              device=self.device).t()
                edge_index = torch.cat([edge_index, new_edge_tensor], dim=1)

                if self.verbose:
                    print(f"Batch {batch_idx+1}: Added {len(edges_to_add)} edges "
                          f"(total: {edges_added_count}/{budget})")

        self.edges_added = edges_added_count
        return edge_index

    def _delete_edges_greedy(self, edge_index: torch.Tensor, labels: torch.Tensor,
                            num_classes: int, budget: int) -> torch.Tensor:
        """
        Greedily delete edges that increase LI (optimized with batching).
        Note: Budget is in undirected edges, but we track deletions properly.
        """
        if self.verbose:
            print(f"\nEdge Deletion Phase (budget: {budget} undirected edges)")

        edges_to_delete = set()
        num_edges = edge_index.shape[1] // 2  # Undirected edges

        # Create progress bar if verbose
        if self.verbose:
            iterator = tqdm(range(0, edge_index.shape[1], 2),
                          desc="Evaluating edges for deletion")
        else:
            iterator = range(0, edge_index.shape[1], 2)

        # Evaluate all edges for deletion
        for i in iterator:
            u = edge_index[0, i].item()
            v = edge_index[1, i].item()

            # Compute actual LI change if this edge is deleted
            from .label_informativeness import compute_li_change_delete_edge

            li_change = compute_li_change_delete_edge(edge_index, labels, num_classes, u, v)

            # Delete edge if it increases LI
            if li_change > 0:
                edges_to_delete.add((min(u, v), max(u, v)))

                # CRITICAL FIX: Stop when budget is reached (counting undirected edges)
                if len(edges_to_delete) >= budget:
                    if self.verbose:
                        print(f"\nBudget reached: {len(edges_to_delete)}/{budget} edges marked for deletion")
                    break

        # Remove edges efficiently using vectorized operations
        if edges_to_delete:
            # Convert to tensor for faster lookup
            edges_to_delete_list = list(edges_to_delete)
            mask = torch.ones(edge_index.shape[1], dtype=torch.bool, device=self.device)

            # Vectorized edge matching
            for u, v in edges_to_delete_list:
                # Find both directions of the edge
                matches = ((edge_index[0] == u) & (edge_index[1] == v)) | \
                         ((edge_index[0] == v) & (edge_index[1] == u))
                mask[matches] = False

            edge_index = edge_index[:, mask]
            self.edges_deleted = len(edges_to_delete)

            if self.verbose:
                print(f"Deleted {self.edges_deleted} edges")

            # Track LI
            current_li = compute_label_informativeness(edge_index, labels, num_classes)
            self.li_history.append(current_li)

        return edge_index

    def _sample_candidate_edges(self, edge_index: torch.Tensor, num_nodes: int,
                                edge_set: set, num_samples: int) -> List[Tuple[int, int]]:
        """
        Sample candidate edges for addition.
        """
        candidates = []

        # Sample random node pairs
        while len(candidates) < num_samples:
            u = np.random.randint(0, num_nodes)
            v = np.random.randint(0, num_nodes)

            if u != v and (u, v) not in edge_set and (v, u) not in edge_set:
                candidates.append((u, v))

        return candidates

    def _estimate_li_increase(self, c_same_u: int, c_diff_u: int, c_same_v: int,
                             c_diff_v: int, same_label: bool, num_classes: int) -> float:
        """
        Estimate LI increase from adding edge (approximate).
        """
        # Simplified estimation based on local mutual information
        if same_label:
            # Adding same-label edge
            ratio_u = c_diff_u / max(c_same_u, 1)
            ratio_v = c_diff_v / max(c_same_v, 1)
            return max(ratio_u, ratio_v)
        else:
            # Adding different-label edge
            ratio_u = c_same_u / max(c_diff_u, 1)
            ratio_v = c_same_v / max(c_diff_v, 1)
            return max(ratio_u, ratio_v)

    def _to_undirected(self, edge_index: torch.Tensor) -> torch.Tensor:
        """
        Make edge_index undirected.
        """
        edge_index_t = torch.stack([edge_index[1], edge_index[0]], dim=0)
        edge_index = torch.cat([edge_index, edge_index_t], dim=1)
        edge_index = torch.unique(edge_index, dim=1)
        return edge_index

    def _remove_self_loops(self, edge_index: torch.Tensor) -> torch.Tensor:
        """
        Remove self-loops from edge_index.
        """
        mask = edge_index[0] != edge_index[1]
        return edge_index[:, mask]

    def set_dynamics_tracking(self, model, data, eval_mask=None):
        """
        Set model and data for tracking accuracy during rewiring.

        Args:
            model: GNN model for evaluation
            data: PyG Data object
            eval_mask: Mask for evaluation (default: test_mask)
        """
        self._model = model
        self._data = data
        self._eval_mask = eval_mask if eval_mask is not None else data.test_mask

    def _track_iteration(self, edge_index: torch.Tensor, labels: torch.Tensor,
                        num_classes: int, iteration: int):
        """
        Track metrics at current iteration.

        Args:
            edge_index: Current edge indices
            labels: Node labels
            num_classes: Number of classes
            iteration: Current iteration number
        """
        if not self.track_dynamics:
            return

        # Track LI
        current_li = compute_label_informativeness(edge_index, labels, num_classes)
        self.li_history.append(current_li)

        # Track edge count
        self.edge_count_history.append(edge_index.shape[1] // 2)

        # Track iteration
        self.iteration_history.append(iteration)

        # Track accuracy if model is available
        if self._model is not None and self._data is not None:
            accuracy = self._evaluate_model(edge_index)
            self.accuracy_history.append(accuracy)

    @torch.no_grad()
    def _evaluate_model(self, edge_index: torch.Tensor) -> float:
        """
        Evaluate model accuracy with current edge_index.

        Args:
            edge_index: Current edge indices

        Returns:
            Test accuracy
        """
        self._model.eval()

        # Create temporary data with new edge_index
        temp_data = self._data.clone()
        temp_data.edge_index = edge_index

        # Forward pass
        out = self._model(temp_data.x, temp_data.edge_index)
        pred = out[self._eval_mask].max(1)[1]
        correct = pred.eq(temp_data.y[self._eval_mask]).sum().item()
        accuracy = correct / self._eval_mask.sum().item()

        return accuracy

    def get_dynamics(self) -> dict:
        """
        Get tracking history.

        Returns:
            Dictionary with tracking history
        """
        return {
            'iterations': self.iteration_history,
            'li': self.li_history,
            'accuracy': self.accuracy_history,
            'edge_count': self.edge_count_history,
            'edges_added': self.edges_added,
            'edges_deleted': self.edges_deleted
        }
