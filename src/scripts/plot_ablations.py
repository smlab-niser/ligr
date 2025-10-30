#!/usr/bin/env python3
"""
Plot Ablation Studies for LIGR Paper

Generates publication-quality figures with:
- Very large fonts (18-24pt for readability)
- Thick lines (linewidth=3-4)
- Large markers (markersize=10-12)
- High DPI (300) for crisp printing
- Professional color schemes
- Proper legends and grids

Usage:
    python src/scripts/plot_ablations.py --output_dir figures/
"""

import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict

# Publication-quality matplotlib settings (2x scaling from original)
plt.rcParams.update({
    'font.size': 36,
    'axes.labelsize': 40,
    'axes.titlesize': 44,
    'xtick.labelsize': 32,
    'ytick.labelsize': 32,
    'legend.fontsize': 32,
    'figure.titlesize': 48,
    'lines.linewidth': 6,
    'lines.markersize': 20,
    'axes.linewidth': 2,
    'grid.linewidth': 1.5,
    'xtick.major.width': 2,
    'ytick.major.width': 2,
    'xtick.major.size': 6,
    'ytick.major.size': 6,
    'figure.dpi': 100,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.1,
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
})

# Professional color palette
COLORS = {
    'ligr': '#2E86AB',      # Deep blue
    'none': '#A23B72',      # Purple
    'refine': '#F18F01',    # Orange
    'dhgr': '#C73E1D',      # Red
    'homophily': '#6A994E', # Green
}

MARKERS = ['o', 's', '^', 'D', 'v', 'p', '*', 'h']

# Dataset display names
DATASET_NAMES = {
    'cora': 'Cora',
    'citeseer': 'CiteSeer',
    'pubmed': 'PubMed',
    'chameleon': 'Chameleon',
    'squirrel': 'Squirrel',
    'actor': 'Actor',
    'texas': 'Texas',
    'wisconsin': 'Wisconsin',
    'cornell': 'Cornell',
}


def plot_budget_ablation(datasets: List[str], models: List[str],
                         input_dir: str, output_dir: str):
    """
    Plot budget ablation (5-50%) for multiple datasets and models.
    
    Creates a figure with subplots showing how accuracy and homophily
    change vary with rewiring budget.
    """
    print("\n" + "="*80)
    print("PLOTTING BUDGET ABLATION")
    print("="*80)
    
    # Select representative datasets for visualization
    selected_datasets = ['cora', 'squirrel', 'chameleon', 'texas']
    selected_datasets = [d for d in selected_datasets if d in datasets]
    
    for model in models:
        print(f"\nModel: {model.upper()}")
        
        # Create figure with 2x2 subplots
        fig, axes = plt.subplots(2, 2, figsize=(18, 14))
        axes = axes.flatten()
        
        for idx, dataset in enumerate(selected_datasets[:4]):
            ax = axes[idx]
            
            # Load data
            csv_path = f"{input_dir}/budget_ablation_{dataset}_{model}.csv"
            if not Path(csv_path).exists():
                print(f"  Skipping {dataset} (file not found)")
                continue
            
            df = pd.read_csv(csv_path)
            print(f"  Plotting {dataset}: {len(df)} budget points")
            
            # Plot accuracy vs budget
            budgets = df['budget'] * 100  # Convert to percentage
            accuracies = df['accuracy'] * 100
            
            ax.plot(budgets, accuracies, marker='o', linewidth=4, 
                   markersize=12, color=COLORS['ligr'], label='Accuracy')
            
            # Add baseline (budget=0) as horizontal line
            baseline = df[df['budget'] == 0.0]['accuracy'].values[0] * 100
            ax.axhline(y=baseline, color=COLORS['none'], linestyle='--', 
                      linewidth=3, alpha=0.7, label='Baseline')
            
            # Styling
            ax.set_xlabel('Rewiring Budget (%)', fontsize=40)
            ax.set_ylabel('Test Accuracy (%)', fontsize=40)
            ax.set_title(f'{DATASET_NAMES[dataset]}', fontsize=36, fontweight='bold')
            ax.grid(True, alpha=0.3, linewidth=1.5)
            ax.legend(loc='best', fontsize=32, framealpha=0.95)
            
            # Set y-axis to show meaningful range
            y_min = min(baseline, accuracies.min()) - 2
            y_max = accuracies.max() + 2
            ax.set_ylim([y_min, y_max])
            
            # Add text annotation for max improvement
            max_acc = accuracies.max()
            max_budget = budgets[accuracies.argmax()]
            improvement = max_acc - baseline
            ax.text(0.05, 0.95, f'Max gain: +{improvement:.1f}%\nat {max_budget:.0f}% budget',
                   transform=ax.transAxes, fontsize=28, verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        # Remove empty subplots
        for idx in range(len(selected_datasets), 4):
            fig.delaxes(axes[idx])
        
        plt.tight_layout()
        output_path = f"{output_dir}/budget_ablation_{model}.pdf"
        plt.savefig(output_path, format='pdf', dpi=300, bbox_inches='tight')
        plt.savefig(output_path.replace('.pdf', '.png'), format='png', dpi=300, bbox_inches='tight')
        print(f"  Saved: {output_path}")
        plt.close()
    
    # Create combined plot showing delta_h vs accuracy trade-off
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))
    
    for idx, dataset in enumerate(['cora', 'squirrel']):
        if dataset not in datasets:
            continue
            
        ax = axes[idx]
        csv_path = f"{input_dir}/budget_ablation_{dataset}_gcn.csv"
        
        if Path(csv_path).exists():
            df = pd.read_csv(csv_path)
            df = df[df['budget'] > 0]  # Exclude baseline
            
            # Create scatter plot with budget as color
            scatter = ax.scatter(df['delta_h'] * 100, df['accuracy'] * 100,
                               c=df['budget'] * 100, cmap='viridis',
                               s=200, alpha=0.8, edgecolors='black', linewidth=2)
            
            # Add colorbar
            cbar = plt.colorbar(scatter, ax=ax)
            cbar.set_label('Budget (%)', fontsize=36)
            cbar.ax.tick_params(labelsize=32)
            
            ax.set_xlabel('Homophily Change Δh (%)', fontsize=40)
            ax.set_ylabel('Test Accuracy (%)', fontsize=40)
            ax.set_title(f'{DATASET_NAMES[dataset]}', fontsize=36, fontweight='bold')
            ax.grid(True, alpha=0.3, linewidth=1.5)
    
    plt.tight_layout()
    output_path = f"{output_dir}/budget_ablation_tradeoff.pdf"
    plt.savefig(output_path, format='pdf', dpi=300, bbox_inches='tight')
    plt.savefig(output_path.replace('.pdf', '.png'), format='png', dpi=300, bbox_inches='tight')
    print(f"\n  Saved trade-off plot: {output_path}")
    plt.close()


def plot_threshold_ablation(datasets: List[str], input_dir: str, output_dir: str):
    """
    Plot threshold sensitivity (t = 1.0-1.6).
    
    Shows robustness of LIGR performance to threshold parameter choice.
    """
    print("\n" + "="*80)
    print("PLOTTING THRESHOLD ABLATION")
    print("="*80)
    
    selected_datasets = ['cora', 'squirrel', 'chameleon', 'texas']
    selected_datasets = [d for d in selected_datasets if d in datasets]
    
    fig, axes = plt.subplots(2, 2, figsize=(18, 14))
    axes = axes.flatten()
    
    for idx, dataset in enumerate(selected_datasets[:4]):
        ax = axes[idx]
        
        csv_path = f"{input_dir}/threshold_ablation_{dataset}.csv"
        if not Path(csv_path).exists():
            print(f"  Skipping {dataset} (file not found)")
            continue
        
        df = pd.read_csv(csv_path)
        print(f"  Plotting {dataset}: {len(df)} threshold values")
        
        # Plot accuracy vs threshold
        thresholds = df['threshold']
        accuracies = df['accuracy'] * 100
        
        ax.plot(thresholds, accuracies, marker='D', linewidth=4,
               markersize=12, color=COLORS['ligr'])
        
        # Highlight theoretical threshold t=1.31
        theoretical_t = 1.31
        if theoretical_t in thresholds.values:
            theoretical_acc = df[df['threshold'] == theoretical_t]['accuracy'].values[0] * 100
            ax.axvline(x=theoretical_t, color='red', linestyle='--',
                      linewidth=3, alpha=0.7, label=f'Theoretical t={theoretical_t}')
            ax.scatter([theoretical_t], [theoretical_acc], color='red',
                      s=300, marker='*', zorder=5, edgecolors='black', linewidth=2)
        
        ax.set_xlabel('Threshold t', fontsize=40)
        ax.set_ylabel('Test Accuracy (%)', fontsize=40)
        ax.set_title(f'{DATASET_NAMES[dataset]}', fontsize=36, fontweight='bold')
        ax.grid(True, alpha=0.3, linewidth=1.5)
        ax.legend(loc='best', fontsize=32, framealpha=0.95)
        
        # Add stability annotation
        acc_std = accuracies.std()
        ax.text(0.05, 0.05, f'Std: {acc_std:.2f}%',
               transform=ax.transAxes, fontsize=28,
               bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
    
    for idx in range(len(selected_datasets), 4):
        fig.delaxes(axes[idx])
    
    plt.tight_layout()
    output_path = f"{output_dir}/threshold_ablation.pdf"
    plt.savefig(output_path, format='pdf', dpi=300, bbox_inches='tight')
    plt.savefig(output_path.replace('.pdf', '.png'), format='png', dpi=300, bbox_inches='tight')
    print(f"  Saved: {output_path}")
    plt.close()


def plot_depth_ablation(datasets: List[str], input_dir: str, output_dir: str):
    """
    Plot GNN depth ablation (2-5 layers).
    
    Shows how LIGR enables deeper GNNs without over-smoothing.
    """
    print("\n" + "="*80)
    print("PLOTTING DEPTH ABLATION")
    print("="*80)
    
    selected_datasets = ['cora', 'squirrel', 'chameleon', 'texas']
    selected_datasets = [d for d in selected_datasets if d in datasets]
    
    fig, axes = plt.subplots(2, 2, figsize=(18, 14))
    axes = axes.flatten()
    
    for idx, dataset in enumerate(selected_datasets[:4]):
        ax = axes[idx]
        
        csv_path = f"{input_dir}/depth_ablation_{dataset}.csv"
        if not Path(csv_path).exists():
            print(f"  Skipping {dataset} (file not found)")
            continue
        
        df = pd.read_csv(csv_path)
        print(f"  Plotting {dataset}: {len(df)} depth values")
        
        # Separate none vs ligr
        df_none = df[df['rewiring'] == 'none']
        df_ligr = df[df['rewiring'] == 'ligr']
        
        # Plot both
        ax.plot(df_none['depth'], df_none['accuracy'] * 100,
               marker='o', linewidth=4, markersize=12,
               color=COLORS['none'], label='No Rewiring')
        ax.plot(df_ligr['depth'], df_ligr['accuracy'] * 100,
               marker='s', linewidth=4, markersize=12,
               color=COLORS['ligr'], label='LIGR')
        
        ax.set_xlabel('Number of GNN Layers', fontsize=40)
        ax.set_ylabel('Test Accuracy (%)', fontsize=40)
        ax.set_title(f'{DATASET_NAMES[dataset]}', fontsize=36, fontweight='bold')
        ax.set_xticks(df_none['depth'].unique())
        ax.grid(True, alpha=0.3, linewidth=1.5)
        ax.legend(loc='best', fontsize=32, framealpha=0.95)
        
        # Highlight over-smoothing effect
        none_max = df_none['accuracy'].max() * 100
        ligr_max = df_ligr['accuracy'].max() * 100
        ax.text(0.55, 0.05, f'Max (None): {none_max:.1f}%\nMax (LIGR): {ligr_max:.1f}%',
               transform=ax.transAxes, fontsize=28,
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    for idx in range(len(selected_datasets), 4):
        fig.delaxes(axes[idx])
    
    plt.tight_layout()
    output_path = f"{output_dir}/depth_ablation.pdf"
    plt.savefig(output_path, format='pdf', dpi=300, bbox_inches='tight')
    plt.savefig(output_path.replace('.pdf', '.png'), format='png', dpi=300, bbox_inches='tight')
    print(f"  Saved: {output_path}")
    plt.close()


def plot_label_rate_ablation(datasets: List[str], input_dir: str, output_dir: str):
    """
    Plot label rate ablation (5-60% training labels).
    
    Shows LIGR's advantage increases at lower supervision levels.
    """
    print("\n" + "="*80)
    print("PLOTTING LABEL RATE ABLATION")
    print("="*80)
    
    selected_datasets = ['cora', 'squirrel', 'chameleon', 'texas']
    selected_datasets = [d for d in selected_datasets if d in datasets]
    
    fig, axes = plt.subplots(2, 2, figsize=(18, 14))
    axes = axes.flatten()
    
    for idx, dataset in enumerate(selected_datasets[:4]):
        ax = axes[idx]
        
        csv_path = f"{input_dir}/label_rate_ablation_{dataset}.csv"
        if not Path(csv_path).exists():
            print(f"  Skipping {dataset} (file not found)")
            continue
        
        df = pd.read_csv(csv_path)
        print(f"  Plotting {dataset}: {len(df)//2} label rates")
        
        # Separate none vs ligr
        df_none = df[df['rewiring'] == 'none']
        df_ligr = df[df['rewiring'] == 'ligr']
        
        # Plot both
        label_rates = df_none['label_rate'] * 100
        ax.plot(label_rates, df_none['accuracy'] * 100,
               marker='o', linewidth=4, markersize=12,
               color=COLORS['none'], label='No Rewiring')
        ax.plot(label_rates, df_ligr['accuracy'] * 100,
               marker='s', linewidth=4, markersize=12,
               color=COLORS['ligr'], label='LIGR')
        
        # Shade the gap to show improvement
        ax.fill_between(label_rates, df_none['accuracy'] * 100,
                       df_ligr['accuracy'] * 100, alpha=0.2, color=COLORS['ligr'])
        
        ax.set_xlabel('Training Label Rate (%)', fontsize=40)
        ax.set_ylabel('Test Accuracy (%)', fontsize=40)
        ax.set_title(f'{DATASET_NAMES[dataset]}', fontsize=36, fontweight='bold')
        ax.grid(True, alpha=0.3, linewidth=1.5)
        ax.legend(loc='best', fontsize=32, framealpha=0.95)
        
        # Annotate low-label advantage
        gain_5 = (df_ligr[df_ligr['label_rate'] == 0.05]['accuracy'].values[0] - 
                 df_none[df_none['label_rate'] == 0.05]['accuracy'].values[0]) * 100
        gain_60 = (df_ligr[df_ligr['label_rate'] == 0.6]['accuracy'].values[0] - 
                  df_none[df_none['label_rate'] == 0.6]['accuracy'].values[0]) * 100
        ax.text(0.05, 0.95, f'Gain @5%: +{gain_5:.1f}%\nGain @60%: +{gain_60:.1f}%',
               transform=ax.transAxes, fontsize=28, verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))
    
    for idx in range(len(selected_datasets), 4):
        fig.delaxes(axes[idx])
    
    plt.tight_layout()
    output_path = f"{output_dir}/label_rate_ablation.pdf"
    plt.savefig(output_path, format='pdf', dpi=300, bbox_inches='tight')
    plt.savefig(output_path.replace('.pdf', '.png'), format='png', dpi=300, bbox_inches='tight')
    print(f"  Saved: {output_path}")
    plt.close()


def plot_add_delete_ratio_ablation(datasets: List[str], input_dir: str, output_dir: str):
    """
    Plot add/delete ratio ablation.
    
    Shows edge addition contributes more than deletion.
    """
    print("\n" + "="*80)
    print("PLOTTING ADD/DELETE RATIO ABLATION")
    print("="*80)
    
    selected_datasets = ['cora', 'squirrel', 'chameleon', 'texas']
    selected_datasets = [d for d in selected_datasets if d in datasets]
    
    fig, axes = plt.subplots(2, 2, figsize=(18, 14))
    axes = axes.flatten()
    
    for idx, dataset in enumerate(selected_datasets[:4]):
        ax = axes[idx]
        
        csv_path = f"{input_dir}/add_delete_ratio_ablation_{dataset}.csv"
        if not Path(csv_path).exists():
            print(f"  Skipping {dataset} (file not found)")
            continue
        
        df = pd.read_csv(csv_path)
        print(f"  Plotting {dataset}: {len(df)} ratios")
        
        # Create x-axis labels
        labels = [f"{int(r*100)}/{int((1-r)*100)}" for r in df['add_ratio']]
        x_pos = np.arange(len(labels))
        
        # Bar plot
        bars = ax.bar(x_pos, df['accuracy'] * 100, width=0.6,
                     color=COLORS['ligr'], alpha=0.8, edgecolor='black', linewidth=2)
        
        # Highlight best configuration
        best_idx = df['accuracy'].idxmax()
        bars[best_idx].set_color('gold')
        bars[best_idx].set_edgecolor('red')
        bars[best_idx].set_linewidth(3)
        
        ax.set_xlabel('Add/Delete Ratio (%)', fontsize=40)
        ax.set_ylabel('Test Accuracy (%)', fontsize=40)
        ax.set_title(f'{DATASET_NAMES[dataset]}', fontsize=36, fontweight='bold')
        ax.set_xticks(x_pos)
        ax.set_xticklabels(labels, fontsize=28)
        ax.grid(True, alpha=0.3, linewidth=1.5, axis='y')
        
        # Add value labels on bars
        for i, (xi, yi) in enumerate(zip(x_pos, df['accuracy'] * 100)):
            ax.text(xi, yi + 0.5, f'{yi:.1f}', ha='center', fontsize=24)
        
        # Annotate add vs delete contribution
        add_only = df[df['add_ratio'] == 1.0]['accuracy'].values[0] * 100
        delete_only = df[df['add_ratio'] == 0.0]['accuracy'].values[0] * 100
        ax.text(0.55, 0.05, f'Add-only: {add_only:.1f}%\nDelete-only: {delete_only:.1f}%',
               transform=ax.transAxes, fontsize=28,
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    for idx in range(len(selected_datasets), 4):
        fig.delaxes(axes[idx])
    
    plt.tight_layout()
    output_path = f"{output_dir}/add_delete_ratio_ablation.pdf"
    plt.savefig(output_path, format='pdf', dpi=300, bbox_inches='tight')
    plt.savefig(output_path.replace('.pdf', '.png'), format='png', dpi=300, bbox_inches='tight')
    print(f"  Saved: {output_path}")
    plt.close()


def plot_noise_robustness_ablation(datasets: List[str], input_dir: str, output_dir: str):
    """
    Plot noise robustness ablation (σ = 0.0-0.5).
    
    Shows LIGR maintains advantage under feature noise.
    """
    print("\n" + "="*80)
    print("PLOTTING NOISE ROBUSTNESS ABLATION")
    print("="*80)
    
    selected_datasets = ['cora', 'squirrel', 'chameleon', 'texas']
    selected_datasets = [d for d in selected_datasets if d in datasets]
    
    fig, axes = plt.subplots(2, 2, figsize=(18, 14))
    axes = axes.flatten()
    
    for idx, dataset in enumerate(selected_datasets[:4]):
        ax = axes[idx]
        
        csv_path = f"{input_dir}/noise_robustness_ablation_{dataset}.csv"
        if not Path(csv_path).exists():
            print(f"  Skipping {dataset} (file not found)")
            continue
        
        df = pd.read_csv(csv_path)
        print(f"  Plotting {dataset}: {len(df)//2} noise levels")
        
        # Separate none vs ligr
        df_none = df[df['rewiring'] == 'none']
        df_ligr = df[df['rewiring'] == 'ligr']
        
        # Plot both
        noise_levels = df_none['noise_std']
        ax.plot(noise_levels, df_none['accuracy'] * 100,
               marker='o', linewidth=4, markersize=12,
               color=COLORS['none'], label='No Rewiring')
        ax.plot(noise_levels, df_ligr['accuracy'] * 100,
               marker='s', linewidth=4, markersize=12,
               color=COLORS['ligr'], label='LIGR')
        
        # Shade the gap
        ax.fill_between(noise_levels, df_none['accuracy'] * 100,
                       df_ligr['accuracy'] * 100, alpha=0.2, color=COLORS['ligr'])
        
        ax.set_xlabel('Feature Noise σ', fontsize=40)
        ax.set_ylabel('Test Accuracy (%)', fontsize=40)
        ax.set_title(f'{DATASET_NAMES[dataset]}', fontsize=36, fontweight='bold')
        ax.grid(True, alpha=0.3, linewidth=1.5)
        ax.legend(loc='best', fontsize=32, framealpha=0.95)
        
        # Compute degradation rates
        clean_none = df_none[df_none['noise_std'] == 0.0]['accuracy'].values[0] * 100
        noisy_none = df_none[df_none['noise_std'] == 0.5]['accuracy'].values[0] * 100
        clean_ligr = df_ligr[df_ligr['noise_std'] == 0.0]['accuracy'].values[0] * 100
        noisy_ligr = df_ligr[df_ligr['noise_std'] == 0.5]['accuracy'].values[0] * 100
        
        degrade_none = clean_none - noisy_none
        degrade_ligr = clean_ligr - noisy_ligr
        
        ax.text(0.55, 0.95, f'Degradation:\nNone: -{degrade_none:.1f}%\nLIGR: -{degrade_ligr:.1f}%',
               transform=ax.transAxes, fontsize=28, verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.5))
    
    for idx in range(len(selected_datasets), 4):
        fig.delaxes(axes[idx])
    
    plt.tight_layout()
    output_path = f"{output_dir}/noise_robustness_ablation.pdf"
    plt.savefig(output_path, format='pdf', dpi=300, bbox_inches='tight')
    plt.savefig(output_path.replace('.pdf', '.png'), format='png', dpi=300, bbox_inches='tight')
    print(f"  Saved: {output_path}")
    plt.close()


def plot_all_ablations_summary(datasets: List[str], input_dir: str, output_dir: str):
    """
    Create a summary figure showing key insights from all ablations.
    
    Single figure with 6 panels, one for each ablation type.
    """
    print("\n" + "="*80)
    print("PLOTTING ALL ABLATIONS SUMMARY")
    print("="*80)
    
    fig, axes = plt.subplots(2, 3, figsize=(28, 16))
    axes = axes.flatten()
    
    # 1. Budget ablation (Squirrel as representative heterophilous graph)
    csv_path = f"{input_dir}/budget_ablation_squirrel_gcn.csv"
    if Path(csv_path).exists():
        df = pd.read_csv(csv_path)
        ax = axes[0]
        budgets = df['budget'] * 100
        accuracies = df['accuracy'] * 100
        ax.plot(budgets, accuracies, marker='o', linewidth=4, markersize=12, color=COLORS['ligr'])
        baseline = df[df['budget'] == 0.0]['accuracy'].values[0] * 100
        ax.axhline(y=baseline, color=COLORS['none'], linestyle='--', linewidth=3, alpha=0.7)
        ax.set_xlabel('Budget (%)', fontsize=40)
        ax.set_ylabel('Accuracy (%)', fontsize=40)
        ax.set_title('(a) Budget Ablation (Squirrel)', fontsize=36, fontweight='bold')
        ax.grid(True, alpha=0.3, linewidth=1.5)
        ax.text(0.05, 0.95, f'Monotonic improvement\n+{accuracies.max()-baseline:.1f}% gain',
               transform=ax.transAxes, fontsize=32, verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # 2. Threshold sensitivity (Cora)
    csv_path = f"{input_dir}/threshold_ablation_cora.csv"
    if Path(csv_path).exists():
        df = pd.read_csv(csv_path)
        ax = axes[1]
        thresholds = df['threshold']
        accuracies = df['accuracy'] * 100
        ax.plot(thresholds, accuracies, marker='D', linewidth=4, markersize=12, color=COLORS['ligr'])
        ax.axvline(x=1.31, color='red', linestyle='--', linewidth=3, alpha=0.7)
        ax.set_xlabel('Threshold t', fontsize=40)
        ax.set_ylabel('Accuracy (%)', fontsize=40)
        ax.set_title('(b) Threshold Sensitivity (Cora)', fontsize=36, fontweight='bold')
        ax.grid(True, alpha=0.3, linewidth=1.5)
        ax.text(0.55, 0.05, f'Robust around\nt=1.31 (theory)',
               transform=ax.transAxes, fontsize=32,
               bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
    
    # 3. Depth ablation (Cora)
    csv_path = f"{input_dir}/depth_ablation_cora.csv"
    if Path(csv_path).exists():
        df = pd.read_csv(csv_path)
        ax = axes[2]
        df_none = df[df['rewiring'] == 'none']
        df_ligr = df[df['rewiring'] == 'ligr']
        ax.plot(df_none['depth'], df_none['accuracy'] * 100, marker='o', linewidth=4, 
               markersize=12, color=COLORS['none'], label='No Rewiring')
        ax.plot(df_ligr['depth'], df_ligr['accuracy'] * 100, marker='s', linewidth=4,
               markersize=12, color=COLORS['ligr'], label='LIGR')
        ax.set_xlabel('# Layers', fontsize=40)
        ax.set_ylabel('Accuracy (%)', fontsize=40)
        ax.set_title('(c) Depth Ablation (Cora)', fontsize=36, fontweight='bold')
        ax.set_xticks(df_none['depth'].unique())
        ax.grid(True, alpha=0.3, linewidth=1.5)
        ax.legend(loc='best', fontsize=32, framealpha=0.95)
    
    # 4. Label rate ablation (Squirrel)
    csv_path = f"{input_dir}/label_rate_ablation_squirrel.csv"
    if Path(csv_path).exists():
        df = pd.read_csv(csv_path)
        ax = axes[3]
        df_none = df[df['rewiring'] == 'none']
        df_ligr = df[df['rewiring'] == 'ligr']
        label_rates = df_none['label_rate'] * 100
        ax.plot(label_rates, df_none['accuracy'] * 100, marker='o', linewidth=4,
               markersize=12, color=COLORS['none'], label='No Rewiring')
        ax.plot(label_rates, df_ligr['accuracy'] * 100, marker='s', linewidth=4,
               markersize=12, color=COLORS['ligr'], label='LIGR')
        ax.fill_between(label_rates, df_none['accuracy'] * 100,
                       df_ligr['accuracy'] * 100, alpha=0.2, color=COLORS['ligr'])
        ax.set_xlabel('Label Rate (%)', fontsize=40)
        ax.set_ylabel('Accuracy (%)', fontsize=40)
        ax.set_title('(d) Label Rate Ablation (Squirrel)', fontsize=36, fontweight='bold')
        ax.grid(True, alpha=0.3, linewidth=1.5)
        ax.legend(loc='best', fontsize=32, framealpha=0.95)
    
    # 5. Add/Delete ratio (Squirrel)
    csv_path = f"{input_dir}/add_delete_ratio_ablation_squirrel.csv"
    if Path(csv_path).exists():
        df = pd.read_csv(csv_path)
        ax = axes[4]
        labels = [f"{int(r*100)}/{int((1-r)*100)}" for r in df['add_ratio']]
        x_pos = np.arange(len(labels))
        bars = ax.bar(x_pos, df['accuracy'] * 100, width=0.6,
                     color=COLORS['ligr'], alpha=0.8, edgecolor='black', linewidth=2)
        best_idx = df['accuracy'].idxmax()
        bars[best_idx].set_color('gold')
        bars[best_idx].set_edgecolor('red')
        bars[best_idx].set_linewidth(3)
        ax.set_xlabel('Add/Del Ratio', fontsize=40)
        ax.set_ylabel('Accuracy (%)', fontsize=40)
        ax.set_title('(e) Add/Delete Ratio (Squirrel)', fontsize=36, fontweight='bold')
        ax.set_xticks(x_pos)
        ax.set_xticklabels(labels, fontsize=28, rotation=0)
        ax.grid(True, alpha=0.3, linewidth=1.5, axis='y')
    
    # 6. Noise robustness (Cora)
    csv_path = f"{input_dir}/noise_robustness_ablation_cora.csv"
    if Path(csv_path).exists():
        df = pd.read_csv(csv_path)
        ax = axes[5]
        df_none = df[df['rewiring'] == 'none']
        df_ligr = df[df['rewiring'] == 'ligr']
        noise_levels = df_none['noise_std']
        ax.plot(noise_levels, df_none['accuracy'] * 100, marker='o', linewidth=4,
               markersize=12, color=COLORS['none'], label='No Rewiring')
        ax.plot(noise_levels, df_ligr['accuracy'] * 100, marker='s', linewidth=4,
               markersize=12, color=COLORS['ligr'], label='LIGR')
        ax.fill_between(noise_levels, df_none['accuracy'] * 100,
                       df_ligr['accuracy'] * 100, alpha=0.2, color=COLORS['ligr'])
        ax.set_xlabel('Noise σ', fontsize=40)
        ax.set_ylabel('Accuracy (%)', fontsize=40)
        ax.set_title('(f) Noise Robustness (Cora)', fontsize=36, fontweight='bold')
        ax.grid(True, alpha=0.3, linewidth=1.5)
        ax.legend(loc='best', fontsize=32, framealpha=0.95)
    
    plt.tight_layout()
    output_path = f"{output_dir}/ablations_summary.pdf"
    plt.savefig(output_path, format='pdf', dpi=300, bbox_inches='tight')
    plt.savefig(output_path.replace('.pdf', '.png'), format='png', dpi=300, bbox_inches='tight')
    print(f"\n  Saved summary: {output_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Plot Ablation Studies for LIGR')
    parser.add_argument('--input_dir', type=str, default='results/ablations',
                       help='Directory containing ablation CSV files')
    parser.add_argument('--output_dir', type=str, default='figures',
                       help='Output directory for figures')
    parser.add_argument('--datasets', type=str, nargs='+',
                       default=['cora', 'citeseer', 'pubmed', 'chameleon', 'squirrel',
                               'actor', 'texas', 'wisconsin', 'cornell'],
                       help='Datasets to plot')
    parser.add_argument('--models', type=str, nargs='+',
                       default=['gcn', 'sage', 'gat'],
                       help='Models to plot (for budget ablation)')
    parser.add_argument('--ablations', type=str, nargs='+',
                       default=['all'],
                       choices=['all', 'budget', 'threshold', 'depth', 'label_rate',
                               'add_delete', 'noise', 'summary'],
                       help='Ablations to plot')
    
    args = parser.parse_args()
    
    # Create output directory
    Path(args.output_dir).mkdir(exist_ok=True, parents=True)
    
    # Expand 'all'
    if 'all' in args.ablations:
        ablations = ['budget', 'threshold', 'depth', 'label_rate', 'add_delete', 'noise', 'summary']
    else:
        ablations = args.ablations
    
    print("\n" + "="*80)
    print("PLOTTING ABLATION STUDIES")
    print("="*80)
    print(f"Input dir: {args.input_dir}")
    print(f"Output dir: {args.output_dir}")
    print(f"Datasets: {args.datasets}")
    print(f"Ablations: {ablations}")
    print("="*80)
    
    # Plot each ablation
    if 'budget' in ablations:
        plot_budget_ablation(args.datasets, args.models, args.input_dir, args.output_dir)
    
    if 'threshold' in ablations:
        plot_threshold_ablation(args.datasets, args.input_dir, args.output_dir)
    
    if 'depth' in ablations:
        plot_depth_ablation(args.datasets, args.input_dir, args.output_dir)
    
    if 'label_rate' in ablations:
        plot_label_rate_ablation(args.datasets, args.input_dir, args.output_dir)
    
    if 'add_delete' in ablations:
        plot_add_delete_ratio_ablation(args.datasets, args.input_dir, args.output_dir)
    
    if 'noise' in ablations:
        plot_noise_robustness_ablation(args.datasets, args.input_dir, args.output_dir)
    
    if 'summary' in ablations:
        plot_all_ablations_summary(args.datasets, args.input_dir, args.output_dir)
    
    print("\n" + "="*80)
    print("PLOTTING COMPLETE")
    print("="*80)
    print(f"All figures saved to: {args.output_dir}/")
    print("="*80 + "\n")


if __name__ == '__main__':
    main()
