"""
Dataset loaders for heterophily benchmarks.
Loads: Cora, CiteSeer, PubMed, Chameleon, Squirrel, Actor, Texas, Wisconsin, Cornell.
"""
import torch
import numpy as np
from torch_geometric.datasets import Planetoid, WikipediaNetwork, Actor, WebKB
from torch_geometric.data import Data
from typing import Tuple, Dict
import os


class DatasetLoader:
    """
    Unified dataset loader for all benchmarks.
    """

    def __init__(self, root: str = './data'):
        """
        Initialize dataset loader.

        Args:
            root: Root directory for datasets
        """
        self.root = root
        os.makedirs(root, exist_ok=True)

    def load(self, dataset_name: str) -> Tuple[Data, Dict]:
        """
        Load dataset by name.

        Args:
            dataset_name: Name of dataset

        Returns:
            Tuple of (data, info_dict)
        """
        dataset_name = dataset_name.lower()

        if dataset_name in ['cora', 'citeseer', 'pubmed']:
            return self._load_planetoid(dataset_name)
        elif dataset_name in ['chameleon', 'squirrel']:
            return self._load_wikipedia(dataset_name)
        elif dataset_name == 'actor':
            return self._load_actor()
        elif dataset_name in ['texas', 'wisconsin', 'cornell']:
            return self._load_webkb(dataset_name)
        else:
            raise ValueError(f"Unknown dataset: {dataset_name}")

    def _load_planetoid(self, name: str) -> Tuple[Data, Dict]:
        """
        Load Planetoid datasets (Cora, CiteSeer, PubMed).
        """
        dataset = Planetoid(root=os.path.join(self.root, name),
                           name=name.capitalize())
        data = dataset[0]

        info = {
            'num_nodes': data.num_nodes,
            'num_edges': data.edge_index.shape[1] // 2,  # Undirected
            'num_features': data.num_features,
            'num_classes': dataset.num_classes,
            'name': name.capitalize()
        }

        return data, info

    def _load_wikipedia(self, name: str) -> Tuple[Data, Dict]:
        """
        Load Wikipedia datasets (Chameleon, Squirrel).
        """
        dataset = WikipediaNetwork(root=os.path.join(self.root, name),
                                  name=name)
        data = dataset[0]

        # Fix: Wikipedia datasets come with 2D masks [num_nodes, 10]
        # We need to either use one split or create our own 1D masks
        # Always create new 1D splits for consistency
        data = self._create_splits(data)

        # Fix: Use actual num_classes from labels
        actual_num_classes = int(data.y.max().item()) + 1

        info = {
            'num_nodes': data.num_nodes,
            'num_edges': data.edge_index.shape[1] // 2,
            'num_features': data.num_features,
            'num_classes': actual_num_classes,  # Use actual instead of dataset.num_classes
            'name': name.capitalize()
        }

        return data, info

    def _load_actor(self) -> Tuple[Data, Dict]:
        """
        Load Actor dataset.
        """
        dataset = Actor(root=os.path.join(self.root, 'actor'))
        data = dataset[0]

        # Fix: Actor dataset may have 2D masks, always create new 1D splits
        data = self._create_splits(data)

        # Fix: Use actual num_classes from labels
        actual_num_classes = int(data.y.max().item()) + 1

        info = {
            'num_nodes': data.num_nodes,
            'num_edges': data.edge_index.shape[1] // 2,
            'num_features': data.num_features,
            'num_classes': actual_num_classes,  # Use actual instead of dataset.num_classes
            'name': 'Actor'
        }

        return data, info

    def _load_webkb(self, name: str) -> Tuple[Data, Dict]:
        """
        Load WebKB datasets (Texas, Wisconsin, Cornell).
        """
        dataset = WebKB(root=os.path.join(self.root, name),
                       name=name.capitalize())
        data = dataset[0]

        # Fix: WebKB datasets may have 2D masks, always create new 1D splits
        data = self._create_splits(data)

        # Fix: PyG's WebKB sometimes reports wrong num_classes
        # Use actual max label + 1 instead
        actual_num_classes = int(data.y.max().item()) + 1

        info = {
            'num_nodes': data.num_nodes,
            'num_edges': data.edge_index.shape[1] // 2,
            'num_features': data.num_features,
            'num_classes': actual_num_classes,  # Use actual instead of dataset.num_classes
            'name': name.capitalize()
        }

        return data, info

    def _create_splits(self, data: Data, train_ratio: float = 0.6,
                      val_ratio: float = 0.2) -> Data:
        """
        Create train/val/test splits.

        Args:
            data: Data object
            train_ratio: Fraction for training
            val_ratio: Fraction for validation

        Returns:
            Data with train_mask, val_mask, test_mask
        """
        num_nodes = data.num_nodes
        indices = torch.randperm(num_nodes)

        train_size = int(train_ratio * num_nodes)
        val_size = int(val_ratio * num_nodes)

        train_mask = torch.zeros(num_nodes, dtype=torch.bool)
        val_mask = torch.zeros(num_nodes, dtype=torch.bool)
        test_mask = torch.zeros(num_nodes, dtype=torch.bool)

        train_mask[indices[:train_size]] = True
        val_mask[indices[train_size:train_size + val_size]] = True
        test_mask[indices[train_size + val_size:]] = True

        data.train_mask = train_mask
        data.val_mask = val_mask
        data.test_mask = test_mask

        return data


def get_all_datasets() -> list:
    """
    Get list of all dataset names.

    Returns:
        List of dataset names
    """
    return [
        'cora', 'citeseer', 'pubmed',
        'chameleon', 'squirrel',
        'actor',
        'texas', 'wisconsin', 'cornell'
    ]


def compute_dataset_statistics(data: Data, info: Dict) -> Dict:
    """
    Compute comprehensive statistics for a dataset.

    Args:
        data: Data object
        info: Basic info dict

    Returns:
        Extended info dict with statistics
    """
    from ..rewiring import compute_homophily, compute_label_informativeness

    # Compute homophily
    homophily = compute_homophily(data.edge_index, data.y)

    # Compute Label Informativeness
    num_classes = info['num_classes']
    li = compute_label_informativeness(data.edge_index, data.y, num_classes)

    # Class distribution
    class_counts = torch.bincount(data.y, minlength=num_classes)
    class_balance = (class_counts.float() / class_counts.sum()).numpy()

    # Average degree
    degrees = torch.bincount(data.edge_index[0], minlength=data.num_nodes)
    avg_degree = degrees.float().mean().item()

    # Update info
    info.update({
        'homophily': homophily,
        'label_informativeness': li,
        'avg_degree': avg_degree,
        'class_balance': class_balance,
        'density': (2 * info['num_edges']) / (info['num_nodes'] * (info['num_nodes'] - 1))
    })

    return info


def print_dataset_info(info: Dict):
    """
    Print dataset statistics.

    Args:
        info: Info dictionary
    """
    print(f"\n{info['name']} Dataset Statistics:")
    print(f"  Nodes: {info['num_nodes']}")
    print(f"  Edges: {info['num_edges']}")
    print(f"  Features: {info['num_features']}")
    print(f"  Classes: {info['num_classes']}")
    print(f"  Avg Degree: {info.get('avg_degree', 'N/A'):.2f}")
    print(f"  Homophily: {info.get('homophily', 'N/A'):.4f}")
    print(f"  Label Informativeness: {info.get('label_informativeness', 'N/A'):.4f}")
    print(f"  Density: {info.get('density', 'N/A'):.6f}")

    if 'class_balance' in info:
        print(f"  Class Balance: {info['class_balance']}")
