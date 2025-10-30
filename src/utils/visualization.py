"""
Visualization utilities for generating figures.
"""
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from typing import Dict, List
import os


# Set style
sns.set_style("ticks")
plt.rcParams['font.size'] = 12
plt.rcParams['figure.figsize'] = (10, 6)


def plot_main_results(results_df: pd.DataFrame, output_path: str = None):
    """
    Plot main results table (accuracy comparison across methods).

    Args:
        results_df: Results DataFrame
        output_path: Path to save figure
    """
    # Pivot table for heatmap
    pivot = results_df.pivot_table(
        values='accuracy_mean',
        index='dataset',
        columns='rewiring',
        aggfunc='mean'
    )

    # Create figure
    fig, ax = plt.subplots(figsize=(12, 8))

    # Plot heatmap
    sns.heatmap(pivot, annot=True, fmt='.3f', cmap='RdYlGn',
                center=pivot.mean().mean(), ax=ax,
                cbar_kws={'label': 'Accuracy'})

    ax.set_title('Test Accuracy by Dataset and Rewiring Method (Averaged over Models)',
                fontsize=14, fontweight='bold')
    ax.set_xlabel('Rewiring Method', fontsize=12)
    ax.set_ylabel('Dataset', fontsize=12)

    sns.despine(fig=fig)
    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved figure to: {output_path}")

    plt.show()


def plot_budget_ablation(budget_results: List[Dict], output_path: str = None):
    """
    Plot budget ablation (accuracy vs budget).

    Args:
        budget_results: List of budget experiment results
        output_path: Path to save figure
    """
    budgets = [r['budget'] for r in budget_results]
    accuracies = [r['accuracy'] for r in budget_results]
    lis = [r['li'] for r in budget_results]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Accuracy vs budget
    ax1.plot(budgets, accuracies, marker='o', linewidth=2, markersize=8)
    ax1.set_xlabel('Budget (fraction of edges)', fontsize=12)
    ax1.set_ylabel('Test Accuracy', fontsize=12)
    ax1.set_title('Impact of Rewiring Budget on Accuracy', fontsize=13, fontweight='bold')
    ax1.grid(True, alpha=0.3)

    # LI vs budget
    ax2.plot(budgets, lis, marker='s', linewidth=2, markersize=8, color='green')
    ax2.set_xlabel('Budget (fraction of edges)', fontsize=12)
    ax2.set_ylabel('Label Informativeness', fontsize=12)
    ax2.set_title('Impact of Rewiring Budget on LI', fontsize=13, fontweight='bold')
    ax2.grid(True, alpha=0.3)

    sns.despine(fig=fig)
    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved figure to: {output_path}")

    plt.show()


def plot_li_accuracy_correlation(results_df: pd.DataFrame, output_path: str = None):
    """
    Plot correlation between LI and accuracy.

    Args:
        results_df: Results DataFrame
        output_path: Path to save figure
    """
    fig, ax = plt.subplots(figsize=(10, 8))

    # Scatter plot
    for rewiring in results_df['rewiring'].unique():
        subset = results_df[results_df['rewiring'] == rewiring]
        ax.scatter(subset['li_after'], subset['accuracy_mean'],
                  label=rewiring.upper(), s=100, alpha=0.7)

    # Add correlation line
    from scipy.stats import spearmanr
    rho, pval = spearmanr(results_df['li_after'], results_df['accuracy_mean'])

    # Fit line
    z = np.polyfit(results_df['li_after'], results_df['accuracy_mean'], 1)
    p = np.poly1d(z)
    x_line = np.linspace(results_df['li_after'].min(), results_df['li_after'].max(), 100)
    ax.plot(x_line, p(x_line), "r--", alpha=0.8, linewidth=2,
           label=f'Spearman ρ = {rho:.3f}')

    ax.set_xlabel('Label Informativeness', fontsize=12)
    ax.set_ylabel('Test Accuracy', fontsize=12)
    ax.set_title('Correlation between LI and Test Accuracy', fontsize=13, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    sns.despine(fig=fig)
    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved figure to: {output_path}")

    plt.show()


def plot_threshold_ablation(threshold_results: List[Dict], output_path: str = None):
    """
    Plot threshold ablation (accuracy vs threshold).

    Args:
        threshold_results: List of threshold experiment results
        output_path: Path to save figure
    """
    thresholds = [r['threshold'] for r in threshold_results]
    accuracies = [r['accuracy'] for r in threshold_results]

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(thresholds, accuracies, marker='o', linewidth=2, markersize=8)
    ax.axvline(x=1.31, color='red', linestyle='--', linewidth=2,
              label='Theoretical optimum (t=1.31)')
    ax.set_xlabel('Threshold t', fontsize=12)
    ax.set_ylabel('Test Accuracy', fontsize=12)
    ax.set_title('Sensitivity to Threshold Parameter', fontsize=13, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    sns.despine(fig=fig)
    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved figure to: {output_path}")

    plt.show()


def plot_operation_comparison(operation_results: List[Dict], output_path: str = None):
    """
    Plot operation ablation (add vs delete vs both).

    Args:
        operation_results: List of operation experiment results
        output_path: Path to save figure
    """
    operations = [r['operation'] for r in operation_results]
    accuracies = [r['accuracy'] for r in operation_results]

    fig, ax = plt.subplots(figsize=(8, 6))

    bars = ax.bar(operations, accuracies, color=['skyblue', 'lightcoral', 'lightgreen'],
                 edgecolor='black', linewidth=1.5)

    # Add value labels on bars
    for bar, acc in zip(bars, accuracies):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{acc:.4f}', ha='center', va='bottom', fontsize=11)

    ax.set_ylabel('Test Accuracy', fontsize=12)
    ax.set_title('Comparison of Edge Operations', fontsize=13, fontweight='bold')
    ax.set_ylim(min(accuracies) - 0.02, max(accuracies) + 0.02)
    ax.grid(True, alpha=0.3, axis='y')

    sns.despine(fig=fig)
    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved figure to: {output_path}")

    plt.show()


def plot_li_dynamics(dynamics: Dict, output_path: str = None):
    """
    Plot LI and accuracy dynamics during rewiring iterations.

    This creates Figure \ref{fig:li_dynamics} from the paper, showing how
    LI and test accuracy evolve as edges are added during rewiring.

    Args:
        dynamics: Dictionary with dynamics tracking data from track_rewiring_dynamics()
        output_path: Path to save figure
    """
    iterations = dynamics.get('iterations', [])
    li_values = dynamics.get('li', [])
    accuracy_values = dynamics.get('accuracy', [])
    edge_counts = dynamics.get('edge_count', [])

    # Create figure with 3 subplots
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5))

    # Plot 1: LI over iterations
    if len(iterations) > 0 and len(li_values) > 0:
        ax1.plot(iterations, li_values, marker='o', linewidth=2, markersize=4,
                color='blue', label='LI')
        ax1.set_xlabel('Iteration (Edge Additions)', fontsize=12)
        ax1.set_ylabel('Label Informativeness', fontsize=12)
        ax1.set_title('LI Evolution During Rewiring', fontsize=13, fontweight='bold')
        ax1.grid(True, alpha=0.3)

        # Add initial LI as horizontal line
        if 'initial_li' in dynamics:
            ax1.axhline(y=dynamics['initial_li'], color='red', linestyle='--',
                       linewidth=2, label='Initial LI', alpha=0.7)
            ax1.legend(fontsize=10)

    # Plot 2: Accuracy over iterations
    if len(iterations) > 0 and len(accuracy_values) > 0:
        ax2.plot(iterations, accuracy_values, marker='s', linewidth=2, markersize=4,
                color='green', label='Test Accuracy')
        ax2.set_xlabel('Iteration (Edge Additions)', fontsize=12)
        ax2.set_ylabel('Test Accuracy', fontsize=12)
        ax2.set_title('Accuracy Evolution During Rewiring', fontsize=13, fontweight='bold')
        ax2.grid(True, alpha=0.3)

        # Add initial accuracy as horizontal line
        if 'initial_accuracy' in dynamics:
            ax2.axhline(y=dynamics['initial_accuracy'], color='red', linestyle='--',
                       linewidth=2, label='Initial Accuracy', alpha=0.7)
            ax2.legend(fontsize=10)

    # Plot 3: Combined LI and Accuracy (dual y-axis)
    if len(iterations) > 0 and len(li_values) > 0:
        ax3_twin = ax3.twinx()

        # LI on left axis
        line1 = ax3.plot(iterations, li_values, marker='o', linewidth=2,
                        markersize=4, color='blue', label='LI')
        ax3.set_xlabel('Iteration (Edge Additions)', fontsize=12)
        ax3.set_ylabel('Label Informativeness', fontsize=12, color='blue')
        ax3.tick_params(axis='y', labelcolor='blue')

        # Accuracy on right axis
        if len(accuracy_values) > 0:
            line2 = ax3_twin.plot(iterations, accuracy_values, marker='s',
                                 linewidth=2, markersize=4, color='green',
                                 label='Accuracy')
            ax3_twin.set_ylabel('Test Accuracy', fontsize=12, color='green')
            ax3_twin.tick_params(axis='y', labelcolor='green')

            # Combined legend
            lines = line1 + line2
            labels = [l.get_label() for l in lines]
            ax3.legend(lines, labels, loc='best', fontsize=10)
        else:
            ax3.legend(loc='best', fontsize=10)

        ax3.set_title('LI and Accuracy Co-Evolution', fontsize=13, fontweight='bold')
        ax3.grid(True, alpha=0.3)

    sns.despine(fig=fig)

    # Add dataset info as suptitle
    dataset = dynamics.get('dataset', 'Unknown')
    model = dynamics.get('model', 'Unknown')
    edges_added = dynamics.get('edges_added', 0)
    fig.suptitle(f'Rewiring Dynamics: {dataset.upper()} with {model.upper()} '
                f'({edges_added} edges added)',
                fontsize=14, fontweight='bold', y=1.02)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved figure to: {output_path}")

    plt.show()


def plot_model_comparison(results_df: pd.DataFrame, output_path: str = None):
    """
    Plot performance comparison across different GNN architectures.

    Args:
        results_df: Results DataFrame
        output_path: Path to save figure
    """
    # Group by model and rewiring
    grouped = results_df.groupby(['model', 'rewiring'])['accuracy_mean'].mean().reset_index()

    fig, ax = plt.subplots(figsize=(12, 6))

    models = grouped['model'].unique()
    rewiring_methods = grouped['rewiring'].unique()
    x = np.arange(len(models))
    width = 0.15

    for i, method in enumerate(rewiring_methods):
        subset = grouped[grouped['rewiring'] == method]
        accuracies = [subset[subset['model'] == m]['accuracy_mean'].values[0]
                     if len(subset[subset['model'] == m]) > 0 else 0
                     for m in models]
        ax.bar(x + i * width, accuracies, width, label=method.upper())

    ax.set_xlabel('GNN Architecture', fontsize=12)
    ax.set_ylabel('Average Test Accuracy', fontsize=12)
    ax.set_title('Performance Across Different GNN Architectures', fontsize=13, fontweight='bold')
    ax.set_xticks(x + width * (len(rewiring_methods) - 1) / 2)
    ax.set_xticklabels([m.upper() for m in models])
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')

    sns.despine(fig=fig)
    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved figure to: {output_path}")

    plt.show()


def create_results_table(results_df: pd.DataFrame, output_path: str = None) -> pd.DataFrame:
    """
    Create formatted results table for paper.

    Args:
        results_df: Results DataFrame
        output_path: Path to save LaTeX table

    Returns:
        Formatted DataFrame
    """
    # Aggregate by dataset and rewiring method (average over models)
    table = results_df.groupby(['dataset', 'rewiring']).agg({
        'accuracy_mean': 'mean',
        'accuracy_std': 'mean'
    }).reset_index()

    # Format as mean ± std
    table['accuracy'] = table.apply(
        lambda row: f"{row['accuracy_mean']:.3f} ± {row['accuracy_std']:.3f}",
        axis=1
    )

    # Pivot for final table
    final_table = table.pivot(index='dataset', columns='rewiring', values='accuracy')

    # Reorder columns
    desired_order = ['none', 'ligr', 'refine', 'dhgr', 'homophily']
    final_table = final_table[[col for col in desired_order if col in final_table.columns]]

    if output_path:
        # Save as LaTeX
        latex_table = final_table.to_latex(escape=False)
        with open(output_path, 'w') as f:
            f.write(latex_table)
        print(f"Saved LaTeX table to: {output_path}")

    return final_table


def generate_all_figures(results_df: pd.DataFrame, ablation_results: Dict = None,
                        output_dir: str = './figures'):
    """
    Generate all figures for the paper.

    Args:
        results_df: Main results DataFrame
        ablation_results: Ablation study results
        output_dir: Directory to save figures
    """
    os.makedirs(output_dir, exist_ok=True)

    print("Generating all figures...")

    # Main results heatmap
    plot_main_results(results_df, os.path.join(output_dir, 'main_results.png'))

    # Model comparison
    plot_model_comparison(results_df, os.path.join(output_dir, 'model_comparison.png'))

    # LI-Accuracy correlation
    plot_li_accuracy_correlation(results_df, os.path.join(output_dir, 'li_correlation.png'))

    # Ablation studies (if provided)
    if ablation_results:
        if 'budget_ablation' in ablation_results:
            plot_budget_ablation(ablation_results['budget_ablation'],
                               os.path.join(output_dir, 'budget_ablation.png'))

        if 'threshold_ablation' in ablation_results:
            plot_threshold_ablation(ablation_results['threshold_ablation'],
                                  os.path.join(output_dir, 'threshold_ablation.png'))

        if 'operation_ablation' in ablation_results:
            plot_operation_comparison(ablation_results['operation_ablation'],
                                    os.path.join(output_dir, 'operation_comparison.png'))

    # Results table
    create_results_table(results_df, os.path.join(output_dir, 'results_table.tex'))

    print(f"All figures saved to: {output_dir}")


def plot_correlation_analysis(correlation_results: List[Dict], output_path: str = None):
    """
    Plot LI vs Homophily correlation with accuracy.

    Shows that LI correlates more strongly with accuracy than homophily.

    Args:
        correlation_results: List of correlation experiment results
        output_path: Path to save figure
    """
    budgets = [r['budget'] for r in correlation_results]
    accuracies = [r['accuracy'] for r in correlation_results]
    lis = [r['li'] for r in correlation_results]
    homophilies = [r['homophily'] for r in correlation_results]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Plot 1: Budget vs all three metrics (normalized)
    ax1 = axes[0]

    # Normalize to [0, 1] for comparison
    acc_norm = [(a - min(accuracies)) / (max(accuracies) - min(accuracies)) for a in accuracies]
    li_norm = [(l - min(lis)) / (max(lis) - min(lis)) for l in lis]
    hom_norm = [(h - min(homophilies)) / (max(homophilies) - min(homophilies)) for h in homophilies]

    ax1.plot(budgets, acc_norm, marker='o', linewidth=2, markersize=8, label='Accuracy', color='blue')
    ax1.plot(budgets, li_norm, marker='s', linewidth=2, markersize=8, label='LI', color='green')
    ax1.plot(budgets, hom_norm, marker='^', linewidth=2, markersize=8, label='Homophily', color='red')

    ax1.set_xlabel('Budget (fraction of edges)', fontsize=12)
    ax1.set_ylabel('Normalized Value', fontsize=12)
    ax1.set_title('Comparison: Accuracy vs LI vs Homophily', fontsize=13, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)

    # Plot 2: LI vs Accuracy (scatter with correlation)
    ax2 = axes[1]
    ax2.scatter(lis, accuracies, s=100, alpha=0.7, color='green')

    # Compute correlation
    from scipy.stats import pearsonr, spearmanr
    pearson_r, _ = pearsonr(lis, accuracies)
    spearman_rho, _ = spearmanr(lis, accuracies)

    # Fit line
    z = np.polyfit(lis, accuracies, 1)
    p = np.poly1d(z)
    x_line = np.linspace(min(lis), max(lis), 100)
    ax2.plot(x_line, p(x_line), "r--", alpha=0.8, linewidth=2)

    ax2.set_xlabel('Label Informativeness', fontsize=12)
    ax2.set_ylabel('Test Accuracy', fontsize=12)
    ax2.set_title(f'LI vs Accuracy (ρ={spearman_rho:.3f}, r={pearson_r:.3f})',
                 fontsize=13, fontweight='bold')
    ax2.grid(True, alpha=0.3)

    # Plot 3: Homophily vs Accuracy (scatter with correlation)
    ax3 = axes[2]
    ax3.scatter(homophilies, accuracies, s=100, alpha=0.7, color='red')

    # Compute correlation
    pearson_r_h, _ = pearsonr(homophilies, accuracies)
    spearman_rho_h, _ = spearmanr(homophilies, accuracies)

    # Fit line
    z_h = np.polyfit(homophilies, accuracies, 1)
    p_h = np.poly1d(z_h)
    x_line_h = np.linspace(min(homophilies), max(homophilies), 100)
    ax3.plot(x_line_h, p_h(x_line_h), "r--", alpha=0.8, linewidth=2)

    ax3.set_xlabel('Homophily', fontsize=12)
    ax3.set_ylabel('Test Accuracy', fontsize=12)
    ax3.set_title(f'Homophily vs Accuracy (ρ={spearman_rho_h:.3f}, r={pearson_r_h:.3f})',
                 fontsize=13, fontweight='bold')
    ax3.grid(True, alpha=0.3)

    sns.despine(fig=fig)
    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved figure to: {output_path}")

    plt.show()


def plot_class_sensitivity(class_results: List[Dict], output_path: str = None):
    """
    Plot LIGR performance across different numbers of classes.

    Args:
        class_results: List of class sensitivity experiment results
        output_path: Path to save figure
    """
    datasets = [r['dataset'] for r in class_results]
    num_classes = [r['num_classes'] for r in class_results]
    baseline_accs = [r['baseline_accuracy'] for r in class_results]
    ligr_accs = [r['ligr_accuracy'] for r in class_results]
    improvements = [r['improvement'] for r in class_results]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Plot 1: Grouped bar chart
    x = np.arange(len(datasets))
    width = 0.35

    bars1 = ax1.bar(x - width/2, baseline_accs, width, label='Baseline',
                    color='lightcoral', edgecolor='black', linewidth=1.5)
    bars2 = ax1.bar(x + width/2, ligr_accs, width, label='LIGR',
                    color='lightgreen', edgecolor='black', linewidth=1.5)

    # Add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.3f}', ha='center', va='bottom', fontsize=9)

    ax1.set_ylabel('Test Accuracy', fontsize=12)
    ax1.set_title('LIGR Performance Across Different Class Counts', fontsize=13, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels([f'{d.capitalize()}\n({c} classes)' for d, c in zip(datasets, num_classes)])
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3, axis='y')

    # Plot 2: Improvement vs number of classes
    ax2.bar(num_classes, improvements, color='skyblue', edgecolor='black', linewidth=1.5)

    # Add value labels
    for i, (nc, imp) in enumerate(zip(num_classes, improvements)):
        ax2.text(nc, imp, f'{imp:+.3f}', ha='center',
                va='bottom' if imp > 0 else 'top', fontsize=10)

    ax2.axhline(y=0, color='red', linestyle='--', linewidth=1, alpha=0.7)
    ax2.set_xlabel('Number of Classes', fontsize=12)
    ax2.set_ylabel('Accuracy Improvement', fontsize=12)
    ax2.set_title('LIGR Improvement vs Class Count', fontsize=13, fontweight='bold')
    ax2.set_xticks(num_classes)
    ax2.grid(True, alpha=0.3, axis='y')

    sns.despine(fig=fig)
    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved figure to: {output_path}")

    plt.show()
