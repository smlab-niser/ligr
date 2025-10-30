#!/usr/bin/env python3
"""
Generate Accuracy vs Structure Preservation Trade-off Plot

Creates a scatter plot showing the trade-off between test accuracy and 
structural preservation (measured by homophily change Δh) across all 
rewiring methods and datasets.

Usage:
    python src/scripts/plot_preservation_tradeoff.py --input results/combined_results.csv
"""

import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import argparse

# Set style (original publication settings)
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (18, 8)  # Extra space for legend below
plt.rcParams['font.size'] = 28
plt.rcParams['font.family'] = 'serif'  # Use serif font
plt.rcParams['axes.titlesize'] = 32
plt.rcParams['axes.labelsize'] = 30
plt.rcParams['xtick.labelsize'] = 26
plt.rcParams['ytick.labelsize'] = 26
plt.rcParams['legend.fontsize'] = 26
plt.rcParams['axes.linewidth'] = 2
plt.rcParams['grid.linewidth'] = 1.5


def load_and_prepare_data(csv_path):
    """Load combined results and compute metrics."""
    df = pd.read_csv(csv_path)
    
        # Rename columns to standardize
    column_mapping = {
        'rewiring': 'method',
        'accuracy_mean': 'test_accuracy',
        'homophily_before': 'initial_h',
        'homophily_after': 'final_h'
    }
    
    for old_col, new_col in column_mapping.items():
        if old_col in df.columns:
            df = df.rename(columns={old_col: new_col})
    
    # Calculate delta_h in percentage points
    df['delta_h'] = (df['final_h'] - df['initial_h']) * 100
    
    return df


def categorize_dataset(dataset_name, initial_h):
    """Categorize dataset as homophilic or heterophilic."""
    # Threshold: h < 0.5 is heterophilic
    return 'Heterophilic' if initial_h < 0.5 else 'Homophilic'


def create_preservation_plot(df, output_dir='results'):
    """
    Create the accuracy vs preservation trade-off plot.
    
    Args:
        df: DataFrame with columns: dataset, model, method, delta_h, test_accuracy, initial_h
        output_dir: Output directory for plots
    """
    Path(output_dir).mkdir(exist_ok=True)
    
    # Filter to GCN only for clarity (as typically done in papers)
    df_gcn = df[df['model'] == 'gcn'].copy()
    
    # Add dataset category
    df_gcn['category'] = df_gcn.apply(
        lambda row: categorize_dataset(row['dataset'], row.get('initial_h', 0.5)), 
        axis=1
    )
    
    # Define method colors and markers
    method_styles = {
        'none': {'color': '#808080', 'marker': 'x', 'label': 'Baseline', 'alpha': 0.7, 'size': 250, 'linewidth': 3},
        'ligr': {'color': '#2E86DE', 'marker': 'o', 'label': 'LIGR', 'alpha': 0.85, 'size': 280, 'linewidth': 3},
        'refine': {'color': '#8B4789', 'marker': 's', 'label': 'REFine', 'alpha': 0.85, 'size': 280, 'linewidth': 3},
        'homophily': {'color': '#EE5A24', 'marker': '^', 'label': 'Homophily Max', 'alpha': 0.85, 'size': 280, 'linewidth': 3},
        'dhgr': {'color': '#009432', 'marker': 'D', 'label': 'DHGR', 'alpha': 0.85, 'size': 280, 'linewidth': 3}
    }
    
    # Create figure with two subplots
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    
    # Plot 1: All datasets
    ax1 = axes[0]
    for method, style in method_styles.items():
        method_data = df_gcn[df_gcn['method'] == method]
        if len(method_data) > 0:
            ax1.scatter(
                method_data['delta_h'], 
                method_data['test_accuracy'],
                c=style['color'],
                marker=style['marker'],
                s=style['size'],
                alpha=style['alpha'],
                label=style['label'],
                edgecolors='white',
                linewidths=style['linewidth']
            )
    
    ax1.axvline(x=0, color='black', linestyle='--', linewidth=2.5, alpha=0.4, label='No change')
    ax1.set_xlabel('Change in Homophily (Δh in %)', fontsize=30)
    ax1.set_ylabel('Test Accuracy', fontsize=30)
    ax1.set_title('All Datasets', fontsize=32)
    ax1.grid(True, alpha=0.3, linewidth=1.5)
    ax1.tick_params(width=2, length=8)
    
    # Add text annotation for LIGR cluster
    ligr_data = df_gcn[df_gcn['method'] == 'ligr']
    if len(ligr_data) > 0:
        mean_delta_h = ligr_data['delta_h'].mean()
        mean_acc = ligr_data['test_accuracy'].mean()
        # ax1.annotate(
        #     f'LIGR cluster\n(Δh≈{mean_delta_h:.3f})',
        #     xy=(mean_delta_h, mean_acc),
        #     xytext=(mean_delta_h + 0.05, mean_acc - 0.05),
        #     fontsize=12,
        #     bbox=dict(boxstyle='round,pad=0.5', facecolor='lightblue', alpha=0.7),
        #     arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0.3', color='blue', lw=2)
        # )
    
    # Plot 2: Heterophilic datasets only
    ax2 = axes[1]
    df_hetero = df_gcn[df_gcn['category'] == 'Heterophilic']
    
    for method, style in method_styles.items():
        method_data = df_hetero[df_hetero['method'] == method]
        if len(method_data) > 0:
            ax2.scatter(
                method_data['delta_h'], 
                method_data['test_accuracy'],
                c=style['color'],
                marker=style['marker'],
                s=style['size'],
                alpha=style['alpha'],
                label=style['label'],
                edgecolors='white',
                linewidths=style['linewidth']
            )
    
    ax2.axvline(x=0, color='gray', linestyle='--', alpha=0.5, linewidth=2.5)
    ax2.set_xlabel('Change in Homophily (Δh in %)', fontsize=30)
    ax2.set_ylabel('Test Accuracy', fontsize=30)
    ax2.set_title('Heterophilic Datasets Only', fontsize=32)
    ax2.grid(True, alpha=0.3, linewidth=1.5)
    ax2.tick_params(width=2, length=8)
    
    # Create a single shared legend below both plots
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=6, framealpha=0.95, 
               fontsize=24, bbox_to_anchor=(0.5, -0.06), markerscale=1.5)
    
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.20)  # Make room for legend below
    
    # Save plots to both results and figures directories
    for save_dir in [output_dir, 'figures']:
        Path(save_dir).mkdir(exist_ok=True)
        plt.savefig(f'{save_dir}/preservation_tradeoff.png', dpi=300, bbox_inches='tight')
        plt.savefig(f'{save_dir}/preservation_tradeoff.pdf', bbox_inches='tight')
        print(f"\n✓ Saved: {save_dir}/preservation_tradeoff.png")
        print(f"✓ Saved: {save_dir}/preservation_tradeoff.pdf")
    
    plt.close()
    
    # Print summary statistics
    print("\n" + "="*80)
    print("SUMMARY STATISTICS")
    print("="*80)
    
    for method in ['ligr', 'refine', 'homophily', 'dhgr']:
        method_data = df_gcn[df_gcn['method'] == method]
        if len(method_data) > 0:
            print(f"\n{method.upper()}:")
            print(f"  Mean Δh: {method_data['delta_h'].mean():+.2f}pp (±{method_data['delta_h'].std():.2f})")
            print(f"  Mean Accuracy: {method_data['test_accuracy'].mean():.4f} (±{method_data['test_accuracy'].std():.4f})")
            print(f"  |Δh| range: [{method_data['delta_h'].min():.2f}pp, {method_data['delta_h'].max():.2f}pp]")
    
    # Heterophilic analysis
    print("\n" + "="*80)
    print("HETEROPHILIC DATASETS ANALYSIS")
    print("="*80)
    
    for method in ['ligr', 'refine', 'homophily']:
        method_data = df_hetero[df_hetero['method'] == method]
        if len(method_data) > 0:
            print(f"\n{method.upper()}:")
            print(f"  Mean Δh: {method_data['delta_h'].mean():+.2f}pp")
            print(f"  Mean Accuracy: {method_data['test_accuracy'].mean():.4f}")
            print(f"  Datasets: {method_data['dataset'].unique().tolist()}")
    
    # LIGR vs Baseline comparison
    print("\n" + "="*80)
    print("LIGR VS BASELINE COMPARISON")
    print("="*80)
    
    baseline_data = df_gcn[df_gcn['method'] == 'none']
    ligr_data = df_gcn[df_gcn['method'] == 'ligr']
    
    # Match datasets
    common_datasets = set(baseline_data['dataset']) & set(ligr_data['dataset'])
    
    improvements = []
    for dataset in common_datasets:
        baseline_acc = baseline_data[baseline_data['dataset'] == dataset]['test_accuracy'].values
        ligr_acc = ligr_data[ligr_data['dataset'] == dataset]['test_accuracy'].values
        
        if len(baseline_acc) > 0 and len(ligr_acc) > 0:
            improvement = ligr_acc[0] - baseline_acc[0]
            improvements.append({
                'dataset': dataset,
                'baseline': baseline_acc[0],
                'ligr': ligr_acc[0],
                'improvement': improvement,
                'improvement_pct': (improvement / baseline_acc[0]) * 100
            })
    
    improvements_df = pd.DataFrame(improvements).sort_values('improvement', ascending=False)
    
    print(f"\nDatasets where LIGR improves over baseline:")
    improved = improvements_df[improvements_df['improvement'] > 0]
    if len(improved) > 0:
        for _, row in improved.iterrows():
            print(f"  {row['dataset']:12s}: {row['baseline']:.4f} → {row['ligr']:.4f} "
                  f"(+{row['improvement']:.4f}, +{row['improvement_pct']:.1f}%)")
        print(f"\n  Total: {len(improved)}/{len(improvements_df)} datasets improved")
        print(f"  Average improvement: +{improved['improvement'].mean():.4f} ({improved['improvement_pct'].mean():.1f}%)")
    else:
        print("  None")
    
    print(f"\nDatasets where LIGR is worse than baseline:")
    worse = improvements_df[improvements_df['improvement'] <= 0]
    if len(worse) > 0:
        for _, row in worse.iterrows():
            print(f"  {row['dataset']:12s}: {row['baseline']:.4f} → {row['ligr']:.4f} "
                  f"({row['improvement']:.4f}, {row['improvement_pct']:.1f}%)")
    else:
        print("  None")
    
    print(f"\n  Overall mean improvement: {improvements_df['improvement'].mean():+.4f} "
          f"({improvements_df['improvement_pct'].mean():+.1f}%)")


def main():
    parser = argparse.ArgumentParser(description='Generate preservation trade-off plot')
    parser.add_argument('--input', type=str, default='results/combined_results.csv',
                       help='Path to combined results CSV file')
    parser.add_argument('--output_dir', type=str, default='results',
                       help='Output directory for plots')
    
    args = parser.parse_args()
    
    print(f"\n{'='*80}")
    print("ACCURACY VS STRUCTURE PRESERVATION TRADE-OFF PLOT")
    print(f"{'='*80}")
    print(f"Input: {args.input}")
    print(f"Output: {args.output_dir}/")
    
    # Load data
    print("\nLoading data...")
    df = load_and_prepare_data(args.input)
    print(f"Loaded {len(df)} rows")
    print(f"Datasets: {df['dataset'].unique().tolist()}")
    print(f"Models: {df['model'].unique().tolist()}")
    print(f"Methods: {df['method'].unique().tolist()}")
    
    # Check for required columns
    required_cols = ['dataset', 'model', 'method', 'test_accuracy']
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        print(f"\n⚠️  Warning: Missing columns: {missing}")
        print(f"Available columns: {df.columns.tolist()}")
        
        # Try to infer column names
        if 'accuracy' in df.columns and 'test_accuracy' not in df.columns:
            df['test_accuracy'] = df['accuracy']
            print("  → Using 'accuracy' as 'test_accuracy'")
    
    # Create plot
    print("\nGenerating plot...")
    create_preservation_plot(df, args.output_dir)
    
    print("\n✓ Done!")


if __name__ == '__main__':
    main()
