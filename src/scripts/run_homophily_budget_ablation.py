"""
Homophily Budget Ablation Study
Test LIGR with different max_homophily_change budgets to show accuracy-preservation trade-off.
"""
import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import torch
import numpy as np
import pandas as pd
import json
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns

from src.datasets.loaders import DatasetLoader
from src.models.gnns import GCN
from src.models.trainer import train_and_evaluate
from src.rewiring.ligr import LIGR
from src.rewiring.label_informativeness import compute_homophily, compute_label_informativeness

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)


def run_homophily_budget_ablation(dataset_name, model_name='gcn', 
                                  homophily_budgets=[0.01, 0.03, 0.05, 0.10, float('inf')],
                                  edge_budget_ratio=0.15, num_runs=5, device='cuda:0'):
    """
    Run LIGR with different homophily change budgets.
    
    Args:
        dataset_name: Dataset to test on
        model_name: GNN model to use
        homophily_budgets: List of max Δh allowed
        edge_budget_ratio: Edge modification budget (% of edges)
        num_runs: Number of runs per configuration
        device: Device for computation
    """
    print(f"\n{'='*80}")
    print(f"Homophily Budget Ablation: {dataset_name.upper()}")
    print(f"{'='*80}")
    
    # Load dataset
    loader = DatasetLoader(root='./data')
    data, metadata = loader.load(dataset_name)
    num_classes = metadata['num_classes']
    data = data.to(device)
    
    # Compute initial metrics
    initial_homophily = compute_homophily(data.edge_index, data.y)
    initial_li = compute_label_informativeness(data.edge_index, data.y, num_classes)
    initial_edges = data.edge_index.shape[1] // 2
    
    print(f"\nDataset: {dataset_name}")
    print(f"Initial homophily: {initial_homophily:.4f}")
    print(f"Initial LI: {initial_li:.4f}")
    print(f"Initial edges: {initial_edges}")
    print(f"Edge budget: {edge_budget_ratio*100:.0f}% ({int(edge_budget_ratio*initial_edges)} edges)")
    
    results = []
    
    # Test each homophily budget
    for h_budget in homophily_budgets:
        budget_label = f"Δh≤{h_budget:.2f}" if h_budget != float('inf') else "No limit"
        print(f"\n{'-'*80}")
        print(f"Testing: {budget_label}")
        print(f"{'-'*80}")
        
        # Run multiple times for stability
        run_results = []
        
        for run in range(num_runs):
            print(f"\nRun {run+1}/{num_runs}")
            
            # Initialize LIGR with homophily budget
            ligr = LIGR(
                threshold=1.31,
                budget_ratio=edge_budget_ratio,
                add_edges=True,
                delete_edges=False,
                device=device,
                verbose=(run == 0),  # Only verbose on first run
                max_homophily_change=h_budget if h_budget != float('inf') else None
            )
            
            # Rewire graph
            rewired_edge_index = ligr.rewire(
                data.edge_index.clone(),
                data.y,
                data.num_nodes,
                num_classes
            )
            
            # Compute metrics after rewiring
            final_homophily = compute_homophily(rewired_edge_index, data.y)
            final_li = compute_label_informativeness(rewired_edge_index, data.y, num_classes)
            final_edges = rewired_edge_index.shape[1] // 2
            
            delta_h = final_homophily - initial_homophily
            delta_li = final_li - initial_li
            edges_added = ligr.edges_added
            
            # Create rewired data
            rewired_data = data.clone()
            rewired_data.edge_index = rewired_edge_index
            
            # Train and evaluate GNN
            if model_name == 'gcn':
                model = GCN(
                    in_channels=data.num_features,
                    hidden_channels=64,
                    out_channels=num_classes,
                    num_layers=2,
                    dropout=0.5
                ).to(device)
            else:
                raise ValueError(f"Model {model_name} not implemented")
            
            # Train
            mean_metrics, std_metrics = train_and_evaluate(
                model, rewired_data,
                epochs=200,
                lr=0.01,
                weight_decay=5e-4,
                device=device,
                num_runs=1,  # We handle multiple runs ourselves
                verbose=False
            )
            
            # Extract test accuracy
            test_acc = mean_metrics['accuracy']
            val_acc = test_acc  # Use same for simplicity
            train_acc = test_acc
            
            run_results.append({
                'test_acc': test_acc,
                'val_acc': val_acc,
                'train_acc': train_acc,
                'delta_h': delta_h,
                'delta_li': delta_li,
                'final_homophily': final_homophily,
                'final_li': final_li,
                'edges_added': edges_added,
                'final_edges': final_edges
            })
            
            if run == 0:
                print(f"  Homophily: {initial_homophily:.4f} → {final_homophily:.4f} (Δh = {delta_h:+.4f})")
                print(f"  LI: {initial_li:.4f} → {final_li:.4f} (ΔLI = {delta_li:+.4f})")
                print(f"  Edges added: {edges_added}")
                print(f"  Test accuracy: {test_acc:.4f}")
        
        # Aggregate results
        avg_test_acc = np.mean([r['test_acc'] for r in run_results])
        std_test_acc = np.std([r['test_acc'] for r in run_results])
        avg_delta_h = np.mean([r['delta_h'] for r in run_results])
        std_delta_h = np.std([r['delta_h'] for r in run_results])
        avg_edges_added = np.mean([r['edges_added'] for r in run_results])
        
        results.append({
            'dataset': dataset_name,
            'h_budget': h_budget,
            'h_budget_label': budget_label,
            'avg_test_acc': avg_test_acc,
            'std_test_acc': std_test_acc,
            'avg_delta_h': avg_delta_h,
            'std_delta_h': std_delta_h,
            'avg_edges_added': avg_edges_added,
            'initial_homophily': initial_homophily,
            'num_runs': num_runs
        })
        
        print(f"\nSummary for {budget_label}:")
        print(f"  Test Accuracy: {avg_test_acc:.4f} ± {std_test_acc:.4f}")
        print(f"  Δh: {avg_delta_h:+.4f} ± {std_delta_h:.4f}")
        print(f"  Edges added: {avg_edges_added:.1f}")
    
    return results


def create_ablation_plots(all_results, output_dir='results'):
    """Create plots showing accuracy vs preservation trade-off."""
    Path(output_dir).mkdir(exist_ok=True)
    
    # Organize by dataset
    datasets = set(r['dataset'] for r in all_results)
    
    fig, axes = plt.subplots(1, len(datasets), figsize=(6*len(datasets), 5))
    if len(datasets) == 1:
        axes = [axes]
    
    for idx, dataset in enumerate(sorted(datasets)):
        ax = axes[idx]
        dataset_results = [r for r in all_results if r['dataset'] == dataset]
        dataset_results.sort(key=lambda x: x['h_budget'])
        
        # Extract data
        h_budgets = [r['h_budget'] if r['h_budget'] != float('inf') else 0.15 for r in dataset_results]
        accuracies = [r['avg_test_acc'] for r in dataset_results]
        acc_errors = [r['std_test_acc'] for r in dataset_results]
        delta_hs = [abs(r['avg_delta_h']) for r in dataset_results]
        delta_h_errors = [r['std_delta_h'] for r in dataset_results]
        
        # Plot accuracy
        ax_acc = ax
        color = 'tab:blue'
        ax_acc.set_xlabel('Max Allowed Homophily Change (Δh)', fontsize=12, fontweight='bold')
        ax_acc.set_ylabel('Test Accuracy', color=color, fontsize=12, fontweight='bold')
        ax_acc.errorbar(h_budgets, accuracies, yerr=acc_errors, 
                       color=color, marker='o', linewidth=2, markersize=8,
                       capsize=5, capthick=2, label='Accuracy')
        ax_acc.tick_params(axis='y', labelcolor=color)
        ax_acc.grid(True, alpha=0.3)
        
        # Plot achieved Δh on secondary axis
        ax_dh = ax_acc.twinx()
        color = 'tab:orange'
        ax_dh.set_ylabel('Achieved |Δh|', color=color, fontsize=12, fontweight='bold')
        ax_dh.errorbar(h_budgets, delta_hs, yerr=delta_h_errors,
                      color=color, marker='s', linewidth=2, markersize=8,
                      capsize=5, capthick=2, linestyle='--', label='|Δh|')
        ax_dh.tick_params(axis='y', labelcolor=color)
        
        # Add diagonal reference line (achieved = allowed)
        ax_dh.plot(h_budgets, h_budgets, 'k:', alpha=0.3, linewidth=1.5, label='Δh=limit')
        
        ax_acc.set_title(f'{dataset.upper()}\n(h₀={dataset_results[0]["initial_homophily"]:.3f})', 
                        fontsize=14, fontweight='bold')
        
        # Add legend
        lines1, labels1 = ax_acc.get_legend_handles_labels()
        lines2, labels2 = ax_dh.get_legend_handles_labels()
        ax_acc.legend(lines1 + lines2, labels1 + labels2, loc='best', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/homophily_budget_ablation.png', dpi=300, bbox_inches='tight')
    plt.savefig(f'{output_dir}/homophily_budget_ablation.pdf', bbox_inches='tight')
    print(f"\n✓ Saved: {output_dir}/homophily_budget_ablation.png")
    print(f"✓ Saved: {output_dir}/homophily_budget_ablation.pdf")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--datasets', nargs='+', default=['chameleon', 'texas', 'cora'],
                       help='Datasets to test')
    parser.add_argument('--model', default='gcn', help='GNN model')
    parser.add_argument('--budgets', nargs='+', type=float, 
                       default=[0.01, 0.03, 0.05, 0.10, float('inf')],
                       help='Homophily budgets to test')
    parser.add_argument('--edge_budget', type=float, default=0.15,
                       help='Edge modification budget')
    parser.add_argument('--runs', type=int, default=5,
                       help='Runs per configuration')
    parser.add_argument('--device', default='cuda:0', help='Device')
    
    args = parser.parse_args()
    
    print(f"\n{'='*80}")
    print("HOMOPHILY BUDGET ABLATION STUDY")
    print(f"{'='*80}")
    print(f"Datasets: {args.datasets}")
    print(f"Homophily budgets: {args.budgets}")
    print(f"Edge budget: {args.edge_budget*100:.0f}%")
    print(f"Runs per config: {args.runs}")
    print(f"{'='*80}\n")
    
    all_results = []
    
    for dataset in args.datasets:
        results = run_homophily_budget_ablation(
            dataset,
            model_name=args.model,
            homophily_budgets=args.budgets,
            edge_budget_ratio=args.edge_budget,
            num_runs=args.runs,
            device=args.device
        )
        all_results.extend(results)
    
    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = f'results/homophily_budget_ablation_{timestamp}.json'
    with open(output_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\n✓ Saved results: {output_file}")
    
    # Create summary table
    df = pd.DataFrame(all_results)
    df['acc_str'] = df.apply(lambda x: f"{x['avg_test_acc']:.4f}±{x['std_test_acc']:.4f}", axis=1)
    df['dh_str'] = df.apply(lambda x: f"{x['avg_delta_h']:+.4f}±{x['std_delta_h']:.4f}", axis=1)
    
    print("\n" + "="*80)
    print("SUMMARY TABLE")
    print("="*80)
    summary = df.pivot_table(
        index='h_budget_label',
        columns='dataset',
        values='avg_test_acc',
        aggfunc='first'
    )
    print(summary.to_string())
    
    # Create plots
    create_ablation_plots(all_results)
    
    print("\n" + "="*80)
    print("ABLATION STUDY COMPLETE")
    print("="*80)
    print(f"Results saved to: {output_file}")
    print("Plots saved to: results/homophily_budget_ablation.{png,pdf}")
