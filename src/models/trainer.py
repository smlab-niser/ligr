"""
Training and evaluation utilities for GNN models.
"""
import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict, Tuple
from sklearn.metrics import f1_score, accuracy_score


class GNNTrainer:
    """
    Trainer for GNN models.
    """

    def __init__(self, model: torch.nn.Module, device: str = 'cpu',
                 lr: float = 0.01, weight_decay: float = 5e-4,
                 patience: int = 100):
        """
        Initialize trainer.

        Args:
            model: GNN model
            device: Device for training
            lr: Learning rate
            weight_decay: Weight decay for regularization
            patience: Early stopping patience
        """
        self.model = model.to(device)
        self.device = device
        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr,
                                         weight_decay=weight_decay)
        self.patience = patience

    def train_epoch(self, data) -> float:
        """
        Train for one epoch.

        Args:
            data: PyG Data object

        Returns:
            Training loss
        """
        self.model.train()
        self.optimizer.zero_grad()

        out = self.model(data.x, data.edge_index)
        loss = F.nll_loss(out[data.train_mask], data.y[data.train_mask])

        loss.backward()
        self.optimizer.step()

        return loss.item()

    @torch.no_grad()
    def evaluate(self, data, mask=None) -> Dict[str, float]:
        """
        Evaluate model.

        Args:
            data: PyG Data object
            mask: Evaluation mask (if None, uses test_mask)

        Returns:
            Dictionary of metrics
        """
        self.model.eval()

        if mask is None:
            mask = data.test_mask

        out = self.model(data.x, data.edge_index)
        pred = out[mask].max(1)[1]
        y_true = data.y[mask].cpu().numpy()
        y_pred = pred.cpu().numpy()

        # Compute metrics
        acc = accuracy_score(y_true, y_pred)
        f1_micro = f1_score(y_true, y_pred, average='micro')
        f1_macro = f1_score(y_true, y_pred, average='macro')

        return {
            'accuracy': acc,
            'f1_micro': f1_micro,
            'f1_macro': f1_macro
        }

    def fit(self, data, epochs: int = 200, verbose: bool = True) -> Dict[str, float]:
        """
        Train model with early stopping.

        Args:
            data: PyG Data object
            epochs: Maximum number of epochs
            verbose: Print progress

        Returns:
            Best validation metrics
        """
        data = data.to(self.device)

        best_val_acc = 0
        best_test_metrics = {}
        patience_counter = 0

        for epoch in range(epochs):
            # Train
            train_loss = self.train_epoch(data)

            # Evaluate
            val_metrics = self.evaluate(data, data.val_mask)
            test_metrics = self.evaluate(data, data.test_mask)

            # Early stopping
            if val_metrics['accuracy'] > best_val_acc:
                best_val_acc = val_metrics['accuracy']
                best_test_metrics = test_metrics
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= self.patience:
                if verbose:
                    print(f"Early stopping at epoch {epoch}")
                break

            if verbose and epoch % 10 == 0:
                print(f"Epoch {epoch:03d}: Loss={train_loss:.4f}, "
                      f"Val Acc={val_metrics['accuracy']:.4f}, "
                      f"Test Acc={test_metrics['accuracy']:.4f}")

        return best_test_metrics

    def reset(self):
        """Reset model parameters."""
        self.model.reset_parameters()
        self.optimizer = torch.optim.Adam(self.model.parameters(),
                                         lr=self.optimizer.param_groups[0]['lr'],
                                         weight_decay=self.optimizer.param_groups[0]['weight_decay'])


def train_and_evaluate(model: torch.nn.Module, data, device: str = 'cpu',
                      epochs: int = 200, lr: float = 0.01,
                      weight_decay: float = 5e-4, num_runs: int = 5,
                      verbose: bool = False) -> Tuple[Dict[str, float], Dict[str, float]]:
    """
    Train and evaluate model over multiple runs.

    Args:
        model: GNN model
        data: PyG Data object
        device: Device for training
        epochs: Number of epochs per run
        lr: Learning rate
        weight_decay: Weight decay
        num_runs: Number of runs
        verbose: Print progress

    Returns:
        Tuple of (mean_metrics, std_metrics)
    """
    all_results = {
        'accuracy': [],
        'f1_micro': [],
        'f1_macro': []
    }

    for run in range(num_runs):
        if verbose:
            print(f"\nRun {run + 1}/{num_runs}")

        # Reset model
        model.reset_parameters()

        # Train
        trainer = GNNTrainer(model, device=device, lr=lr, weight_decay=weight_decay)
        metrics = trainer.fit(data, epochs=epochs, verbose=verbose)

        # Store results
        for key in all_results:
            all_results[key].append(metrics[key])

    # Compute mean and std
    mean_metrics = {k: np.mean(v) for k, v in all_results.items()}
    std_metrics = {k: np.std(v) for k, v in all_results.items()}

    return mean_metrics, std_metrics
