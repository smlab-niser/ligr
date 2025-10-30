#!/usr/bin/env python3
"""
Comprehensive Ablation Studies for LIGR

Includes all ablation experiments:
1. Budget ablation (5-50%)
2. Layer depth ablation (2-5 layers)
3. Training set size ablation (5-60% labels)
4. Add/Delete ratio ablation (0/100 to 100/0)
5. Feature noise robustness (σ = 0.0-0.5)
6. Threshold sensitivity (t = 1.0-1.6)
7. Operation comparison (add-only, delete-only, both)
8. Multi-hop neighborhood analysis

Supports parallel execution across multiple GPUs.

Usage:
    # Run all ablations on all datasets with 4 GPUs
    python src/scripts/ablation.py --ablations all --gpus 0 1 2 3
    
    # Run specific ablations
    python src/scripts/ablation.py --ablations budget depth --datasets squirrel cora --gpus 0 1
    
    # Run single ablation on one GPU
    python src/scripts/ablation.py --ablations budget --datasets cora --gpus 0
"""

import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import argparse
import torch
import numpy as np
import pandas as pd
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import multiprocessing as mp
from typing import List, Dict, Tuple
import json

from src.datasets.loaders import DatasetLoader
from src.models.gnns import GCN, GraphSAGE, GAT
from src.models.trainer import train_and_evaluate
from src.rewiring.ligr import LIGR
from src.rewiring.label_informativeness import compute_homophily, compute_label_informativeness

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)


# ============================================================================
# ABLATION 1: Budget Ablation (5-50%)
# ============================================================================

def run_budget_ablation(dataset_name: str, model_name: str, 
                       budgets: List[float], num_runs: int, 
                       device: str, output_dir: str) -> pd.DataFrame:
    """
    Test different rewiring budgets from 5% to 50% of edges.
    
    Args:
        dataset_name: Dataset to test
        model_name: GNN model
        budgets: List of budget ratios (e.g., [0.05, 0.10, ..., 0.50])
        num_runs: Number of runs per configuration
        device: Device for computation
        output_dir: Output directory
        
    Returns:
        DataFrame with results
    """
    print(f"\n{'='*80}")
    print(f"BUDGET ABLATION: {dataset_name.upper()} - {model_name.upper()}")
    print(f"Budgets: {[f'{b*100:.0f}%' for b in budgets]}")
    print(f"{'='*80}\n")
    
    loader = DatasetLoader()
    data, info = loader.load(dataset_name)
    data = data.to(device)
    
    results = []
    
    # Baseline (no rewiring)
    print("Testing baseline (no rewiring)...")
    model = _create_model(model_name, info, device)
    mean_metrics, std_metrics = train_and_evaluate(model, data, num_runs=num_runs, 
                                            epochs=200, device=device, verbose=False)
    results.append({
        'dataset': dataset_name,
        'model': model_name,
        'budget': 0.0,
        'accuracy': mean_metrics['accuracy'],
        'delta_h': 0.0,
        'delta_li': 0.0
    })
    
    # Test each budget
    initial_h = compute_homophily(data.edge_index, data.y)
    initial_li = compute_label_informativeness(data.edge_index, data.y, info['num_classes'])
    
    for budget in budgets:
        print(f"\nTesting budget: {budget*100:.0f}%")
        
        # Rewire
        rewirer = LIGR(threshold=1.31, budget_ratio=budget, device=device, verbose=False)
        rewired_edge_index = rewirer.rewire(data.edge_index.clone(), data.y, 
                                           data.num_nodes, info['num_classes'])
        
        # Compute metrics
        final_h = compute_homophily(rewired_edge_index, data.y)
        final_li = compute_label_informativeness(rewired_edge_index, data.y, info['num_classes'])
        
        # Train and evaluate
        rewired_data = data.clone()
        rewired_data.edge_index = rewired_edge_index
        model = _create_model(model_name, info, device)
        mean_metrics, std_metrics = train_and_evaluate(model, rewired_data, num_runs=num_runs,
                                                epochs=200, device=device, verbose=False)
        
        results.append({
            'dataset': dataset_name,
            'model': model_name,
            'budget': budget,
            'accuracy': mean_metrics['accuracy'],
            'delta_h': final_h - initial_h,
            'delta_li': final_li - initial_li
        })
        
        print(f"  Accuracy: {mean_metrics['accuracy']:.4f}, Δh: {final_h - initial_h:+.4f}")
    
    df = pd.DataFrame(results)
    df.to_csv(f"{output_dir}/budget_ablation_{dataset_name}_{model_name}.csv", index=False)
    return df


# ============================================================================
# ABLATION 2: Layer Depth Ablation
# ============================================================================

def run_depth_ablation(dataset_name: str, depths: List[int], num_runs: int,
                      device: str, output_dir: str) -> pd.DataFrame:
    """
    Test GCN performance at different depths (2-5 layers) with/without LIGR.
    Tests over-smoothing mitigation.
    
    Args:
        dataset_name: Dataset to test
        depths: List of layer depths (e.g., [2, 3, 4, 5])
        num_runs: Number of runs per configuration
        device: Device for computation
        output_dir: Output directory
        
    Returns:
        DataFrame with results
    """
    print(f"\n{'='*80}")
    print(f"DEPTH ABLATION: {dataset_name.upper()}")
    print(f"Depths: {depths} layers")
    print(f"{'='*80}\n")
    
    loader = DatasetLoader()
    data, info = loader.load(dataset_name)
    data = data.to(device)
    
    results = []
    
    # Rewire once with LIGR
    print("Rewiring graph with LIGR (budget=15%)...")
    rewirer = LIGR(threshold=1.31, budget_ratio=0.15, device=device, verbose=False)
    rewired_edge_index = rewirer.rewire(data.edge_index.clone(), data.y,
                                       data.num_nodes, info['num_classes'])
    rewired_data = data.clone()
    rewired_data.edge_index = rewired_edge_index
    
    # Test each depth
    for depth in depths:
        print(f"\nTesting {depth}-layer GCN...")
        
        # Baseline
        model = GCN(in_channels=info['num_features'], 
                   hidden_channels=64,
                   out_channels=info['num_classes'],
                   num_layers=depth,
                   dropout=0.5).to(device)
        mean_metrics, std_metrics = train_and_evaluate(model, data, num_runs=num_runs,
                                                epochs=200, device=device, verbose=False)
        results.append({
            'dataset': dataset_name,
            'depth': depth,
            'rewiring': 'none',
            'accuracy': mean_metrics['accuracy']
        })
        print(f"  Baseline: {mean_metrics['accuracy']:.4f}")
        
        # With LIGR
        model = GCN(in_channels=info['num_features'],
                   hidden_channels=64,
                   out_channels=info['num_classes'],
                   num_layers=depth,
                   dropout=0.5).to(device)
        mean_metrics, std_metrics = train_and_evaluate(model, rewired_data, num_runs=num_runs,
                                                epochs=200, device=device, verbose=False)
        results.append({
            'dataset': dataset_name,
            'depth': depth,
            'rewiring': 'ligr',
            'accuracy': mean_metrics['accuracy']
        })
        print(f"  With LIGR: {mean_metrics['accuracy']:.4f}")
    
    df = pd.DataFrame(results)
    df.to_csv(f"{output_dir}/depth_ablation_{dataset_name}.csv", index=False)
    return df


# ============================================================================
# ABLATION 3: Training Set Size Ablation
# ============================================================================

def run_label_rate_ablation(dataset_name: str, label_rates: List[float],
                           num_runs: int, device: str, output_dir: str) -> pd.DataFrame:
    """
    Test LIGR performance with varying amounts of training labels.
    
    Args:
        dataset_name: Dataset to test
        label_rates: List of label rates (e.g., [0.05, 0.10, 0.20, 0.40, 0.60])
        num_runs: Number of runs per configuration
        device: Device for computation
        output_dir: Output directory
        
    Returns:
        DataFrame with results
    """
    print(f"\n{'='*80}")
    print(f"LABEL RATE ABLATION: {dataset_name.upper()}")
    print(f"Label rates: {[f'{r*100:.0f}%' for r in label_rates]}")
    print(f"{'='*80}\n")
    
    loader = DatasetLoader()
    data, info = loader.load(dataset_name)
    data = data.to(device)
    
    # Rewire once with LIGR
    print("Rewiring graph with LIGR (budget=15%)...")
    rewirer = LIGR(threshold=1.31, budget_ratio=0.15, device=device, verbose=False)
    rewired_edge_index = rewirer.rewire(data.edge_index.clone(), data.y,
                                       data.num_nodes, info['num_classes'])
    rewired_data = data.clone()
    rewired_data.edge_index = rewired_edge_index
    
    results = []
    
    for label_rate in label_rates:
        print(f"\nTesting label rate: {label_rate*100:.0f}%")
        
        # Create splits with desired label rate
        num_train = int(data.num_nodes * label_rate)
        indices = torch.randperm(data.num_nodes)
        train_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
        train_mask[indices[:num_train]] = True
        
        # Baseline
        data_split = data.clone()
        data_split.train_mask = train_mask
        model = GCN(in_channels=info['num_features'], hidden_channels=64,
                   out_channels=info['num_classes'], num_layers=2, dropout=0.5).to(device)
        mean_metrics, std_metrics = train_and_evaluate(model, data_split, num_runs=num_runs,
                                                epochs=200, device=device, verbose=False)
        results.append({
            'dataset': dataset_name,
            'label_rate': label_rate,
            'rewiring': 'none',
            'accuracy': mean_metrics['accuracy']
        })
        print(f"  Baseline: {mean_metrics['accuracy']:.4f}")
        
        # With LIGR
        rewired_split = rewired_data.clone()
        rewired_split.train_mask = train_mask
        model = GCN(in_channels=info['num_features'], hidden_channels=64,
                   out_channels=info['num_classes'], num_layers=2, dropout=0.5).to(device)
        mean_metrics, std_metrics = train_and_evaluate(model, rewired_split, num_runs=num_runs,
                                                epochs=200, device=device, verbose=False)
        results.append({
            'dataset': dataset_name,
            'label_rate': label_rate,
            'rewiring': 'ligr',
            'accuracy': mean_metrics['accuracy']
        })
        print(f"  With LIGR: {mean_metrics['accuracy']:.4f}")
        print(f"  Gain: {mean_metrics['accuracy'] - results[-2]['accuracy']:+.4f}")
    
    df = pd.DataFrame(results)
    df.to_csv(f"{output_dir}/label_rate_ablation_{dataset_name}.csv", index=False)
    return df


# ============================================================================
# ABLATION 4: Add/Delete Ratio Ablation
# ============================================================================

def run_add_delete_ratio_ablation(dataset_name: str, ratios: List[Tuple[float, float]],
                                  num_runs: int, device: str, output_dir: str) -> pd.DataFrame:
    """
    Test different ratios of edge addition vs deletion.
    
    Args:
        dataset_name: Dataset to test
        ratios: List of (add_ratio, delete_ratio) tuples that sum to 1.0
        num_runs: Number of runs per configuration
        device: Device for computation
        output_dir: Output directory
        
    Returns:
        DataFrame with results
    """
    print(f"\n{'='*80}")
    print(f"ADD/DELETE RATIO ABLATION: {dataset_name.upper()}")
    print(f"Ratios: {ratios}")
    print(f"{'='*80}\n")
    
    loader = DatasetLoader()
    data, info = loader.load(dataset_name)
    data = data.to(device)
    
    results = []
    total_budget = 0.15
    
    for add_ratio, delete_ratio in ratios:
        print(f"\nTesting Add:{add_ratio*100:.0f}% / Delete:{delete_ratio*100:.0f}%")
        
        # Configure LIGR with specific add/delete settings
        add_edges = add_ratio > 0
        delete_edges = delete_ratio > 0
        
        rewirer = LIGR(threshold=1.31, budget_ratio=total_budget,
                      add_edges=add_edges, delete_edges=delete_edges,
                      device=device, verbose=False)
        
        # Rewire
        rewired_edge_index = rewirer.rewire(data.edge_index.clone(), data.y,
                                           data.num_nodes, info['num_classes'])
        
        # Train and evaluate
        rewired_data = data.clone()
        rewired_data.edge_index = rewired_edge_index
        model = GCN(in_channels=info['num_features'], hidden_channels=64,
                   out_channels=info['num_classes'], num_layers=2, dropout=0.5).to(device)
        mean_metrics, std_metrics = train_and_evaluate(model, rewired_data, num_runs=num_runs,
                                                epochs=200, device=device, verbose=False)
        
        results.append({
            'dataset': dataset_name,
            'add_ratio': add_ratio,
            'delete_ratio': delete_ratio,
            'accuracy': mean_metrics['accuracy']
        })
        print(f"  Accuracy: {mean_metrics['accuracy']:.4f}")
    
    df = pd.DataFrame(results)
    df.to_csv(f"{output_dir}/add_delete_ratio_ablation_{dataset_name}.csv", index=False)
    return df


# ============================================================================
# ABLATION 5: Feature Noise Robustness
# ============================================================================

def run_noise_robustness_ablation(dataset_name: str, noise_levels: List[float],
                                 num_runs: int, device: str, output_dir: str) -> pd.DataFrame:
    """
    Test robustness to feature noise.
    
    Args:
        dataset_name: Dataset to test
        noise_levels: List of noise standard deviations (e.g., [0.0, 0.1, 0.3, 0.5])
        num_runs: Number of runs per configuration
        device: Device for computation
        output_dir: Output directory
        
    Returns:
        DataFrame with results
    """
    print(f"\n{'='*80}")
    print(f"NOISE ROBUSTNESS ABLATION: {dataset_name.upper()}")
    print(f"Noise levels (σ): {noise_levels}")
    print(f"{'='*80}\n")
    
    loader = DatasetLoader()
    data, info = loader.load(dataset_name)
    data = data.to(device)
    
    # Rewire once with LIGR
    print("Rewiring graph with LIGR (budget=15%)...")
    rewirer = LIGR(threshold=1.31, budget_ratio=0.15, device=device, verbose=False)
    rewired_edge_index = rewirer.rewire(data.edge_index.clone(), data.y,
                                       data.num_nodes, info['num_classes'])
    
    results = []
    
    for noise_std in noise_levels:
        print(f"\nTesting noise level σ={noise_std}")
        
        # Add noise to features
        if noise_std > 0:
            noise = torch.randn_like(data.x) * noise_std
            noisy_x = data.x + noise
        else:
            noisy_x = data.x
        
        # Baseline
        noisy_data = data.clone()
        noisy_data.x = noisy_x
        model = GCN(in_channels=info['num_features'], hidden_channels=64,
                   out_channels=info['num_classes'], num_layers=2, dropout=0.5).to(device)
        mean_metrics, std_metrics = train_and_evaluate(model, noisy_data, num_runs=num_runs,
                                                epochs=200, device=device, verbose=False)
        results.append({
            'dataset': dataset_name,
            'noise_std': noise_std,
            'rewiring': 'none',
            'accuracy': mean_metrics['accuracy']
        })
        print(f"  Baseline: {mean_metrics['accuracy']:.4f}")
        
        # With LIGR
        noisy_rewired = data.clone()
        noisy_rewired.x = noisy_x
        noisy_rewired.edge_index = rewired_edge_index
        model = GCN(in_channels=info['num_features'], hidden_channels=64,
                   out_channels=info['num_classes'], num_layers=2, dropout=0.5).to(device)
        mean_metrics, std_metrics = train_and_evaluate(model, noisy_rewired, num_runs=num_runs,
                                                epochs=200, device=device, verbose=False)
        results.append({
            'dataset': dataset_name,
            'noise_std': noise_std,
            'rewiring': 'ligr',
            'accuracy': mean_metrics['accuracy']
        })
        print(f"  With LIGR: {mean_metrics['accuracy']:.4f}")
    
    df = pd.DataFrame(results)
    df.to_csv(f"{output_dir}/noise_robustness_ablation_{dataset_name}.csv", index=False)
    return df


# ============================================================================
# ABLATION 6: Threshold Sensitivity
# ============================================================================

def run_threshold_ablation(dataset_name: str, thresholds: List[float],
                          num_runs: int, device: str, output_dir: str) -> pd.DataFrame:
    """
    Test sensitivity to threshold parameter t.
    
    Args:
        dataset_name: Dataset to test
        thresholds: List of threshold values (e.g., [1.0, 1.1, 1.2, ..., 1.6])
        num_runs: Number of runs per configuration
        device: Device for computation
        output_dir: Output directory
        
    Returns:
        DataFrame with results
    """
    print(f"\n{'='*80}")
    print(f"THRESHOLD SENSITIVITY ABLATION: {dataset_name.upper()}")
    print(f"Thresholds: {thresholds}")
    print(f"{'='*80}\n")
    
    loader = DatasetLoader()
    data, info = loader.load(dataset_name)
    data = data.to(device)
    
    results = []
    
    for threshold in thresholds:
        print(f"\nTesting threshold t={threshold}")
        
        # Rewire with specific threshold
        rewirer = LIGR(threshold=threshold, budget_ratio=0.15, device=device, verbose=False)
        rewired_edge_index = rewirer.rewire(data.edge_index.clone(), data.y,
                                           data.num_nodes, info['num_classes'])
        
        # Train and evaluate
        rewired_data = data.clone()
        rewired_data.edge_index = rewired_edge_index
        model = GCN(in_channels=info['num_features'], hidden_channels=64,
                   out_channels=info['num_classes'], num_layers=2, dropout=0.5).to(device)
        mean_metrics, std_metrics = train_and_evaluate(model, rewired_data, num_runs=num_runs,
                                                epochs=200, device=device, verbose=False)
        
        results.append({
            'dataset': dataset_name,
            'threshold': threshold,
            'accuracy': mean_metrics['accuracy']
        })
        print(f"  Accuracy: {mean_metrics['accuracy']:.4f}")
    
    df = pd.DataFrame(results)
    df.to_csv(f"{output_dir}/threshold_ablation_{dataset_name}.csv", index=False)
    return df


# ============================================================================
# ABLATION 7: Multi-hop Neighborhood Analysis
# ============================================================================

def run_multihop_ablation(dataset_name: str, max_hops: int, num_runs: int,
                         device: str, output_dir: str) -> pd.DataFrame:
    """
    Analyze how LIGR affects neighborhoods at different hop distances.
    
    Args:
        dataset_name: Dataset to test
        max_hops: Maximum number of hops to analyze
        num_runs: Number of runs for accuracy measurement
        device: Device for computation
        output_dir: Output directory
        
    Returns:
        DataFrame with results
    """
    print(f"\n{'='*80}")
    print(f"MULTI-HOP ANALYSIS: {dataset_name.upper()}")
    print(f"Max hops: {max_hops}")
    print(f"{'='*80}\n")
    
    loader = DatasetLoader()
    data, info = loader.load(dataset_name)
    data = data.to(device)
    
    # Rewire with LIGR
    print("Rewiring graph with LIGR (budget=15%)...")
    rewirer = LIGR(threshold=1.31, budget_ratio=0.15, device=device, verbose=False)
    rewired_edge_index = rewirer.rewire(data.edge_index.clone(), data.y,
                                       data.num_nodes, info['num_classes'])
    
    results = []
    
    # Compute k-hop neighborhoods for both graphs
    from torch_geometric.utils import k_hop_subgraph
    
    for k in range(1, max_hops + 1):
        print(f"\nAnalyzing {k}-hop neighborhoods...")
        
        # Sample nodes for analysis
        sample_size = min(100, data.num_nodes)
        sample_nodes = torch.randperm(data.num_nodes)[:sample_size]
        
        original_h_list = []
        original_li_list = []
        rewired_h_list = []
        rewired_li_list = []
        
        for node in sample_nodes:
            # Original graph k-hop neighborhood
            subset, edge_subset, _, _ = k_hop_subgraph(
                node.item(), k, data.edge_index, num_nodes=data.num_nodes
            )
            if edge_subset.shape[1] > 0:
                h = compute_homophily(edge_subset, data.y[subset])
                li = compute_label_informativeness(edge_subset, data.y[subset], info['num_classes'])
                original_h_list.append(h)
                original_li_list.append(li)
            
            # Rewired graph k-hop neighborhood
            subset, edge_subset, _, _ = k_hop_subgraph(
                node.item(), k, rewired_edge_index, num_nodes=data.num_nodes
            )
            if edge_subset.shape[1] > 0:
                h = compute_homophily(edge_subset, data.y[subset])
                li = compute_label_informativeness(edge_subset, data.y[subset], info['num_classes'])
                rewired_h_list.append(h)
                rewired_li_list.append(li)
        
        results.append({
            'dataset': dataset_name,
            'hops': k,
            'original_h_mean': np.mean(original_h_list),
            'original_li_mean': np.mean(original_li_list),
            'rewired_h_mean': np.mean(rewired_h_list),
            'rewired_li_mean': np.mean(rewired_li_list),
            'delta_h': np.mean(rewired_h_list) - np.mean(original_h_list),
            'delta_li': np.mean(rewired_li_list) - np.mean(original_li_list)
        })
        print(f"  Original: h={np.mean(original_h_list):.4f}, LI={np.mean(original_li_list):.4f}")
        print(f"  Rewired:  h={np.mean(rewired_h_list):.4f}, LI={np.mean(rewired_li_list):.4f}")
    
    df = pd.DataFrame(results)
    df.to_csv(f"{output_dir}/multihop_ablation_{dataset_name}.csv", index=False)
    return df


# ============================================================================
# Helper Functions
# ============================================================================

def _create_model(model_name: str, info: Dict, device: str):
    """Create a GNN model."""
    if model_name == 'gcn':
        return GCN(in_channels=info['num_features'],
                  hidden_channels=64,
                  out_channels=info['num_classes'],
                  num_layers=2,
                  dropout=0.5).to(device)
    elif model_name == 'sage':
        return GraphSAGE(in_channels=info['num_features'],
                        hidden_channels=64,
                        out_channels=info['num_classes'],
                        num_layers=2,
                        dropout=0.5).to(device)
    elif model_name == 'gat':
        return GAT(in_channels=info['num_features'],
                  hidden_channels=64,
                  out_channels=info['num_classes'],
                  num_layers=2,
                  dropout=0.5).to(device)
    else:
        raise ValueError(f"Unknown model: {model_name}")


# ============================================================================
# Parallel Execution
# ============================================================================

def worker(task_queue, result_queue, gpu_id):
    """Worker process for parallel execution."""
    device = f'cuda:{gpu_id}'
    
    while True:
        task = task_queue.get()
        if task is None:  # Poison pill
            break
        
        ablation_name, func, args = task
        try:
            # Replace None placeholder with actual device
            args_with_device = tuple(device if arg is None else arg for arg in args)
            result = func(*args_with_device)
            result_queue.put((ablation_name, result, None))
        except Exception as e:
            result_queue.put((ablation_name, None, str(e)))


def run_ablations_parallel(ablations: List[str], datasets: List[str], 
                          gpus: List[int], output_dir: str, num_runs: int = 5,
                          models: List[str] = None):
    """
    Run multiple ablation studies in parallel across GPUs.
    
    Args:
        ablations: List of ablation names to run
        datasets: List of datasets to test
        gpus: List of GPU IDs to use
        output_dir: Output directory
        num_runs: Number of runs per configuration
        models: List of models to test (for budget ablation, default: ['gcn'])
    """
    if models is None:
        models = ['gcn']
    Path(output_dir).mkdir(exist_ok=True, parents=True)
    
    # Create task queue
    task_queue = mp.Queue()
    result_queue = mp.Queue()
    
    # Define ablation configurations
    ablation_configs = {
        'budget': {
            'func': run_budget_ablation,
            'args_template': lambda ds, model='gcn': (ds, model, [0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50], 
                                        num_runs, None, output_dir)
        },
        'depth': {
            'func': run_depth_ablation,
            'args_template': lambda ds: (ds, [2, 3, 4, 5], num_runs, None, output_dir)
        },
        'label_rate': {
            'func': run_label_rate_ablation,
            'args_template': lambda ds: (ds, [0.05, 0.10, 0.20, 0.40, 0.60], num_runs, None, output_dir)
        },
        'add_delete_ratio': {
            'func': run_add_delete_ratio_ablation,
            'args_template': lambda ds: (ds, [(1.0, 0.0), (0.75, 0.25), (0.5, 0.5), 
                                              (0.25, 0.75), (0.0, 1.0)], num_runs, None, output_dir)
        },
        'noise': {
            'func': run_noise_robustness_ablation,
            'args_template': lambda ds: (ds, [0.0, 0.1, 0.3, 0.5], num_runs, None, output_dir)
        },
        'threshold': {
            'func': run_threshold_ablation,
            'args_template': lambda ds: (ds, [1.0, 1.1, 1.2, 1.3, 1.31, 1.4, 1.5, 1.6], 
                                        num_runs, None, output_dir)
        },
        'multihop': {
            'func': run_multihop_ablation,
            'args_template': lambda ds: (ds, 3, num_runs, None, output_dir)
        }
    }
    
    # Enqueue tasks
    total_tasks = 0
    for ablation in ablations:
        if ablation not in ablation_configs:
            print(f"Warning: Unknown ablation '{ablation}', skipping...")
            continue
        
        config = ablation_configs[ablation]
        for dataset in datasets:
            # Budget ablation supports multiple models
            if ablation == 'budget':
                for model in models:
                    args = config['args_template'](dataset, model)
                    task_queue.put((f"{ablation}_{dataset}_{model}", config['func'], args))
                    total_tasks += 1
            else:
                args = config['args_template'](dataset)
                task_queue.put((f"{ablation}_{dataset}", config['func'], args))
                total_tasks += 1
    
    # Add poison pills
    for _ in gpus:
        task_queue.put(None)
    
    # Start workers
    processes = []
    for gpu_id in gpus:
        p = mp.Process(target=worker, args=(task_queue, result_queue, gpu_id))
        p.start()
        processes.append(p)
    
    # Collect results
    print(f"\n{'='*80}")
    print(f"Running {total_tasks} ablation experiments across {len(gpus)} GPUs")
    print(f"{'='*80}\n")
    
    results = {}
    errors = {}
    
    for _ in tqdm(range(total_tasks), desc="Overall Progress"):
        ablation_name, result, error = result_queue.get()
        if error:
            errors[ablation_name] = error
            print(f"\n✗ {ablation_name} FAILED: {error}")
        else:
            results[ablation_name] = result
            print(f"\n✓ {ablation_name} completed")
    
    # Wait for all processes
    for p in processes:
        p.join()
    
    # Save summary
    summary = {
        'total_tasks': total_tasks,
        'successful': len(results),
        'failed': len(errors),
        'errors': errors,
        'timestamp': datetime.now().isoformat()
    }
    
    with open(f"{output_dir}/ablation_summary.json", 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\n{'='*80}")
    print(f"ABLATION STUDIES COMPLETE")
    print(f"{'='*80}")
    print(f"Successful: {len(results)}/{total_tasks}")
    print(f"Failed: {len(errors)}/{total_tasks}")
    print(f"Results saved to: {output_dir}/")
    
    return results, errors


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='Comprehensive Ablation Studies for LIGR')
    parser.add_argument('--ablations', type=str, nargs='+', 
                       default=['all'],
                       choices=['all', 'budget', 'depth', 'label_rate', 'add_delete_ratio',
                               'noise', 'threshold', 'multihop'],
                       help='Ablations to run (default: all)')
    parser.add_argument('--datasets', type=str, nargs='+',
                       default=['cora', 'citeseer', 'pubmed', 'chameleon', 'squirrel', 
                               'actor', 'texas', 'wisconsin', 'cornell'],
                       help='Datasets to test')
    parser.add_argument('--models', type=str, nargs='+',
                       default=['gcn'],
                       choices=['gcn', 'sage', 'gat'],
                       help='Models to test (for budget ablation, default: gcn)')
    parser.add_argument('--gpus', type=int, nargs='+', default=[0],
                       help='GPU IDs to use for parallel execution')
    parser.add_argument('--output_dir', type=str, default='results/ablations',
                       help='Output directory')
    parser.add_argument('--num_runs', type=int, default=5,
                       help='Number of runs per configuration')
    
    args = parser.parse_args()
    
    # Expand 'all' ablations
    if 'all' in args.ablations:
        ablations = ['budget', 'depth', 'label_rate', 'add_delete_ratio', 
                    'noise', 'threshold', 'multihop']
    else:
        ablations = args.ablations
    
    print(f"\n{'='*80}")
    print(f"COMPREHENSIVE ABLATION STUDY")
    print(f"{'='*80}")
    print(f"Ablations: {ablations}")
    print(f"Datasets: {args.datasets}")
    print(f"Models: {args.models}")
    print(f"GPUs: {args.gpus}")
    print(f"Runs per config: {args.num_runs}")
    print(f"Output: {args.output_dir}")
    print(f"{'='*80}\n")
    
    # Run ablations in parallel
    results, errors = run_ablations_parallel(
        ablations=ablations,
        datasets=args.datasets,
        gpus=args.gpus,
        output_dir=args.output_dir,
        num_runs=args.num_runs,
        models=args.models
    )
    
    if errors:
        print("\n⚠️  Some ablations failed. Check ablation_summary.json for details.")
        return 1
    
    return 0


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    exit(main())
