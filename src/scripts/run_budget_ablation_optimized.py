#!/usr/bin/env python3
"""
Budget Ablation Study using Optimized LIGR
Tests different rewiring budgets from 5% to 50% of edges

This script uses the optimized ligr.py (NOT incremental_ligr.py)
"""
import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from tqdm import tqdm

from src.datasets.loaders import DatasetLoader
from src.models.gnns import GCN
from src.models.trainer import train_and_evaluate
from src.rewiring.ligr import LIGR
from src.rewiring.label_informativeness import compute_label_informativeness, compute_homophily


def run_budget_ablation(dataset_name, model_name='gcn', budgets=None, runs=5, device='cuda'):
    """
    Run budget ablation study on a dataset.
    
    Args:
        dataset_name: Name of dataset
        model_name: GNN model to use
        budgets: List of budget ratios (e.g., [0.05, 0.10, 0.15, ...])
        runs: Number of runs per configuration
        device: Device for computation
    """
    if budgets is None:
        budgets = [0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50]
    
    print("="*80)
    print(f"BUDGET ABLATION STUDY: {dataset_name.upper()}")
    print(f"Model: {model_name.upper()}")
    print(f"Budgets: {budgets}")
    print(f"Runs per budget: {runs}")
    print(f"Device: {device}")
    print("="*80)
    
    # Load dataset
    loader = DatasetLoader()
    data, info = loader.load(dataset_name)
    data = data.to(device)
    
    print(f"\nDataset: {dataset_name}")
    print(f"Nodes: {data.num_nodes}")
    print(f"Edges: {data.edge_index.shape[1]}")
    print(f"Classes: {info['num_classes']}")
    print(f"Features: {info['num_features']}")
    
    # Compute initial metrics
    initial_h = compute_homophily(data.edge_index, data.y)
    initial_li = compute_label_informativeness(data.edge_index, data.y, info['num_classes'])
    print(f"Initial homophily: {initial_h:.4f}")
    print(f"Initial LI: {initial_li:.4f}")
    
    results = []
    
    # Test each budget
    for budget_ratio in budgets:
        print(f"\n{'='*80}")
        print(f"Testing Budget: {budget_ratio*100:.0f}% ({int(budget_ratio * data.edge_index.shape[1])} edge modifications)")
        print(f"{'='*80}")
        
        for run in range(runs):
            print(f"\nRun {run+1}/{runs}")
            
            # Rewire with LIGR (optimized version)
            print(f"  Rewiring with LIGR (budget_ratio={budget_ratio})...")
            rewirer = LIGR(
                threshold=1.31167627,
                budget_ratio=budget_ratio,
                add_edges=True,
                delete_edges=True,
                device=device,
                verbose=False
            )
            
            rewired_edge_index = rewirer.rewire(
                data.edge_index.clone(),
                data.y,
                data.num_nodes,
                info['num_classes']
            )
            
            # Compute post-rewiring metrics
            final_h = compute_homophily(rewired_edge_index, data.y)
            final_li = compute_label_informativeness(rewired_edge_index, data.y, info['num_classes'])
            delta_h = final_h - initial_h
            delta_li = final_li - initial_li
            
            print(f"  Homophily: {initial_h:.4f} → {final_h:.4f} (Δh = {delta_h:+.4f})")
            print(f"  LI: {initial_li:.4f} → {final_li:.4f} (ΔLI = {delta_li:+.4f})")
            
            # Create rewired data
            rewired_data = data.clone()
            rewired_data.edge_index = rewired_edge_index
            
            # Train and evaluate
            print(f"  Training {model_name.upper()}...")
            
            if model_name == 'gcn':
                model = GCN(
                    in_channels=info['num_features'],
                    hidden_channels=64,
                    out_channels=info['num_classes'],
                    num_layers=2,
                    dropout=0.5
                ).to(device)
            else:
                raise ValueError(f"Model {model_name} not supported")
            
            mean_metrics, std_metrics, all_metrics = train_and_evaluate(
                model=model,
                data=rewired_data,
                num_runs=1,  # Single run since we're already in a loop
                epochs=200,
                lr=0.01,
                weight_decay=5e-4,
                device=device,
                verbose=False
            )
            
            accuracy = mean_metrics['test_accuracy']
            print(f"  Test Accuracy: {accuracy:.4f}")
            
            results.append({
                'dataset': dataset_name,
                'model': model_name,
                'budget_ratio': budget_ratio,
                'run': run + 1,
                'test_accuracy': accuracy,
                'initial_h': initial_h,
                'final_h': final_h,
                'delta_h': delta_h,
                'initial_li': initial_li,
                'final_li': final_li,
                'delta_li': delta_li,
                'num_edges_initial': data.edge_index.shape[1],
                'num_edges_final': rewired_edge_index.shape[1]
            })
    
    return pd.DataFrame(results)


def plot_budget_ablation_results(results_df, output_dir='results'):
    """
    Create publication-quality plots for budget ablation results.
    """
    Path(output_dir).mkdir(exist_ok=True)
    
    # Group by budget and compute statistics
    grouped = results_df.groupby('budget_ratio').agg({
        'test_accuracy': ['mean', 'std'],
        'delta_h': ['mean', 'std'],
        'delta_li': ['mean', 'std']
    }).reset_index()
    
    # Flatten column names
    grouped.columns = ['budget_ratio', 'acc_mean', 'acc_std', 'dh_mean', 'dh_std', 'dli_mean', 'dli_std']
    
    # Create figure with multiple subplots
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Plot 1: Accuracy vs Budget
    ax1 = axes[0]
    ax1.errorbar(grouped['budget_ratio'] * 100, grouped['acc_mean'], 
                 yerr=grouped['acc_std'], marker='o', capsize=5, linewidth=2,
                 markersize=8, label='LIGR')
    ax1.set_xlabel('Rewiring Budget (%)', fontsize=12)
    ax1.set_ylabel('Test Accuracy', fontsize=12)
    ax1.set_title('Accuracy vs Rewiring Budget', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # Plot 2: Homophily Change vs Budget
    ax2 = axes[1]
    ax2.errorbar(grouped['budget_ratio'] * 100, grouped['dh_mean'],
                 yerr=grouped['dh_std'], marker='s', capsize=5, linewidth=2,
                 markersize=8, color='orange', label='Δh')
    ax2.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax2.set_xlabel('Rewiring Budget (%)', fontsize=12)
    ax2.set_ylabel('Homophily Change (Δh)', fontsize=12)
    ax2.set_title('Homophily Change vs Budget', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    # Plot 3: LI Change vs Budget
    ax3 = axes[2]
    ax3.errorbar(grouped['budget_ratio'] * 100, grouped['dli_mean'],
                 yerr=grouped['dli_std'], marker='^', capsize=5, linewidth=2,
                 markersize=8, color='green', label='ΔLI')
    ax3.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax3.set_xlabel('Rewiring Budget (%)', fontsize=12)
    ax3.set_ylabel('LI Change (ΔLI)', fontsize=12)
    ax3.set_title('Label Informativeness Change vs Budget', fontsize=14, fontweight='bold')
    ax3.grid(True, alpha=0.3)
    ax3.legend()
    
    plt.tight_layout()
    
    dataset_name = results_df['dataset'].iloc[0]
    plt.savefig(f'{output_dir}/budget_ablation_{dataset_name}.png', dpi=300, bbox_inches='tight')
    plt.savefig(f'{output_dir}/budget_ablation_{dataset_name}.pdf', bbox_inches='tight')
    print(f"\n✓ Saved: {output_dir}/budget_ablation_{dataset_name}.{{png,pdf}}")
    
    plt.close()


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Budget Ablation Study with Optimized LIGR')
    parser.add_argument('--datasets', type=str, nargs='+', default=['squirrel', 'cora'],
                       help='Datasets to test (default: squirrel cora)')
    parser.add_argument('--model', type=str, default='gcn',
                       help='Model to use (default: gcn)')
    parser.add_argument('--budgets', type=float, nargs='+', 
                       default=[0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50],
                       help='Budget ratios to test')
    parser.add_argument('--runs', type=int, default=5,
                       help='Number of runs per configuration')
    parser.add_argument('--device', type=str, default='cuda:0',
                       help='Device to use')
    parser.add_argument('--output_dir', type=str, default='results',
                       help='Output directory')
    
    args = parser.parse_args()
    
    print("="*80)
    print("BUDGET ABLATION STUDY - OPTIMIZED LIGR")
    print("="*80)
    print(f"Datasets: {args.datasets}")
    print(f"Model: {args.model}")
    print(f"Budgets: {args.budgets}")
    print(f"Runs: {args.runs}")
    print(f"Device: {args.device}")
    print("="*80)
    
    all_results = []
    
    for dataset in args.datasets:
        print(f"\n\n{'='*80}")
        print(f"DATASET: {dataset.upper()}")
        print(f"{'='*80}")
        
        results_df = run_budget_ablation(
            dataset_name=dataset,
            model_name=args.model,
            budgets=args.budgets,
            runs=args.runs,
            device=args.device
        )
        
        all_results.append(results_df)
        
        # Save individual results
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_file = f'{args.output_dir}/budget_ablation_{dataset}_{timestamp}.csv'
        results_df.to_csv(output_file, index=False)
        print(f"\n✓ Saved results: {output_file}")
        
        # Generate plots
        plot_budget_ablation_results(results_df, args.output_dir)
        
        # Print summary
        print(f"\n{'='*80}")
        print(f"SUMMARY: {dataset.upper()}")
        print(f"{'='*80}")
        summary = results_df.groupby('budget_ratio').agg({
            'test_accuracy': ['mean', 'std'],
            'delta_h': ['mean', 'std']
        }).round(4)
        print(summary)
    
    # Combine all results
    combined_df = pd.concat(all_results, ignore_index=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    combined_file = f'{args.output_dir}/budget_ablation_all_{timestamp}.csv'
    combined_df.to_csv(combined_file, index=False)
    print(f"\n✓ Saved combined results: {combined_file}")
    
    print("\n" + "="*80)
    print("BUDGET ABLATION STUDY COMPLETE")
    print("="*80)
    print(f"Results saved to: {args.output_dir}/")
    print(f"Plots saved to: {args.output_dir}/budget_ablation_*.{{png,pdf}}")


if __name__ == '__main__':
    main()
