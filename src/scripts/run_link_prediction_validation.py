"""
Structure-Sensitive Task Validation: Link Prediction
Tests whether LIGR preserves structure better than baseline methods.

Hypothesis: On the original graph, link prediction performs well because structure is meaningful.
After rewiring:
- REFine/Homophily: Transform structure significantly → link prediction degrades
- LIGR: Preserve structure → link prediction maintains performance
"""
import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import torch
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

from src.datasets.loaders import DatasetLoader
from src.rewiring.ligr import LIGR
from src.rewiring.baselines import REFine, HomophilyMaximization
from src.rewiring.label_informativeness import compute_homophily


def create_link_prediction_split(edge_index, num_nodes, test_ratio=0.1, val_ratio=0.1):
    """
    Create train/val/test splits for link prediction.
    
    Returns:
        train_edges: Training edges
        val_edges_pos: Validation positive edges
        val_edges_neg: Validation negative edges
        test_edges_pos: Test positive edges  
        test_edges_neg: Test negative edges
    """
    # Convert to undirected unique edges
    edge_set = set()
    for i in range(edge_index.shape[1]):
        u, v = edge_index[0, i].item(), edge_index[1, i].item()
        if u < v:  # Only keep one direction
            edge_set.add((u, v))
    
    edges = list(edge_set)
    num_edges = len(edges)
    
    # Shuffle
    np.random.shuffle(edges)
    
    # Split
    num_test = int(num_edges * test_ratio)
    num_val = int(num_edges * val_ratio)
    num_train = num_edges - num_test - num_val
    
    train_edges = edges[:num_train]
    val_edges_pos = edges[num_train:num_train+num_val]
    test_edges_pos = edges[num_train+num_val:]
    
    # Sample negative edges
    def sample_negative_edges(num_samples, existing_edges):
        neg_edges = []
        existing_set = set(existing_edges)
        while len(neg_edges) < num_samples:
            u = np.random.randint(0, num_nodes)
            v = np.random.randint(0, num_nodes)
            if u >= v:
                continue
            if (u, v) not in existing_set and (v, u) not in existing_set:
                neg_edges.append((u, v))
                existing_set.add((u, v))
        return neg_edges
    
    val_edges_neg = sample_negative_edges(len(val_edges_pos), edges)
    test_edges_neg = sample_negative_edges(len(test_edges_pos), edges)
    
    # Convert train edges to edge_index format (bidirectional)
    train_edge_list = []
    for u, v in train_edges:
        train_edge_list.append([u, v])
        train_edge_list.append([v, u])
    train_edge_index = torch.tensor(train_edge_list, dtype=torch.long).t()
    
    return (train_edge_index, val_edges_pos, val_edges_neg, 
            test_edges_pos, test_edges_neg)


def compute_edge_scores(edge_index, edges, method='common_neighbors'):
    """
    Compute link prediction scores for edges.
    Uses common neighbors heuristic (structure-sensitive).
    """
    # Build adjacency dict
    adj = {}
    for i in range(edge_index.shape[1]):
        u, v = edge_index[0, i].item(), edge_index[1, i].item()
        if u not in adj:
            adj[u] = set()
        adj[u].add(v)
    
    scores = []
    for u, v in edges:
        # Common neighbors
        neighbors_u = adj.get(u, set())
        neighbors_v = adj.get(v, set())
        common = len(neighbors_u & neighbors_v)
        scores.append(float(common))
    
    return np.array(scores)


def evaluate_link_prediction(edge_index, test_edges_pos, test_edges_neg):
    """
    Evaluate link prediction performance using common neighbors.
    """
    # Compute scores
    pos_scores = compute_edge_scores(edge_index, test_edges_pos)
    neg_scores = compute_edge_scores(edge_index, test_edges_neg)
    
    # Combine
    y_true = np.concatenate([np.ones(len(pos_scores)), np.zeros(len(neg_scores))])
    y_scores = np.concatenate([pos_scores, neg_scores])
    
    # Compute metrics
    try:
        auc = roc_auc_score(y_true, y_scores)
        ap = average_precision_score(y_true, y_scores)
    except:
        auc = 0.5
        ap = 0.5
    
    return auc, ap


def run_structure_preservation_experiment(dataset_name, device='cuda:0', num_runs=5):
    """
    Test if LIGR preserves structure better by measuring link prediction performance.
    """
    print(f"\n{'='*80}")
    print(f"Structure Preservation Validation: {dataset_name.upper()}")
    print(f"Task: Link Prediction (Common Neighbors)")
    print(f"{'='*80}\n")
    
    # Load dataset
    loader = DatasetLoader(root='./data')
    data, metadata = loader.load(dataset_name)
    num_classes = metadata['num_classes']
    data = data.to(device)
    
    print(f"Dataset: {dataset_name}")
    print(f"Nodes: {data.num_nodes}")
    print(f"Edges: {data.edge_index.shape[1] // 2}")
    print(f"Classes: {num_classes}")
    
    results = []
    
    for run in range(num_runs):
        print(f"\n{'-'*80}")
        print(f"Run {run+1}/{num_runs}")
        print(f"{'-'*80}")
        
        # Create link prediction split
        (train_edges, val_pos, val_neg, test_pos, test_neg) = create_link_prediction_split(
            data.edge_index, data.num_nodes
        )
        
        print(f"Train edges: {train_edges.shape[1] // 2}")
        print(f"Test edges: {len(test_pos)} positive, {len(test_neg)} negative")
        
        # Test on original graph
        print("\nOriginal Graph:")
        orig_auc, orig_ap = evaluate_link_prediction(train_edges, test_pos, test_neg)
        orig_h = compute_homophily(train_edges, data.y)
        print(f"  AUC: {orig_auc:.4f}, AP: {orig_ap:.4f}, h: {orig_h:.4f}")
        
        # Test on LIGR-rewired graph
        print("\nLIGR Rewiring:")
        ligr = LIGR(threshold=1.31, budget_ratio=0.15, device=device, verbose=False)
        ligr_edges = ligr.rewire(train_edges.clone(), data.y, data.num_nodes, num_classes)
        ligr_auc, ligr_ap = evaluate_link_prediction(ligr_edges, test_pos, test_neg)
        ligr_h = compute_homophily(ligr_edges, data.y)
        ligr_delta_h = ligr_h - orig_h
        print(f"  AUC: {ligr_auc:.4f}, AP: {ligr_ap:.4f}, h: {ligr_h:.4f} (Δh: {ligr_delta_h:+.4f})")
        
        # Test on REFine-rewired graph
        print("\nREFine Rewiring:")
        refine = REFine(budget_ratio=0.15, device=device, verbose=False)
        refine_edges = refine.rewire(train_edges.clone(), data.y, data.num_nodes)
        refine_auc, refine_ap = evaluate_link_prediction(refine_edges, test_pos, test_neg)
        refine_h = compute_homophily(refine_edges, data.y)
        refine_delta_h = refine_h - orig_h
        print(f"  AUC: {refine_auc:.4f}, AP: {refine_ap:.4f}, h: {refine_h:.4f} (Δh: {refine_delta_h:+.4f})")
        
        # Test on Homophily-rewired graph
        print("\nHomophily Maximization:")
        homophily = HomophilyMaximization(budget_ratio=0.15, device=device, verbose=False)
        homophily_edges = homophily.rewire(train_edges.clone(), data.y, data.num_nodes)
        homophily_auc, homophily_ap = evaluate_link_prediction(homophily_edges, test_pos, test_neg)
        homophily_h = compute_homophily(homophily_edges, data.y)
        homophily_delta_h = homophily_h - orig_h
        print(f"  AUC: {homophily_auc:.4f}, AP: {homophily_ap:.4f}, h: {homophily_h:.4f} (Δh: {homophily_delta_h:+.4f})")
        
        # Record results
        results.append({
            'run': run,
            'dataset': dataset_name,
            'original_auc': orig_auc,
            'original_ap': orig_ap,
            'original_h': orig_h,
            'ligr_auc': ligr_auc,
            'ligr_ap': ligr_ap,
            'ligr_h': ligr_h,
            'ligr_delta_h': ligr_delta_h,
            'refine_auc': refine_auc,
            'refine_ap': refine_ap,
            'refine_h': refine_h,
            'refine_delta_h': refine_delta_h,
            'homophily_auc': homophily_auc,
            'homophily_ap': homophily_ap,
            'homophily_h': homophily_h,
            'homophily_delta_h': homophily_delta_h
        })
    
    return results


def create_summary(all_results, output_dir='results'):
    """Create summary plots and tables."""
    Path(output_dir).mkdir(exist_ok=True)
    
    df = pd.DataFrame(all_results)
    
    # Summary statistics
    print("\n" + "="*80)
    print("SUMMARY: Link Prediction Performance")
    print("="*80)
    
    for dataset in df['dataset'].unique():
        dataset_df = df[df['dataset'] == dataset]
        print(f"\n{dataset.upper()}:")
        print(f"  Original  AUC: {dataset_df['original_auc'].mean():.4f} ± {dataset_df['original_auc'].std():.4f}")
        print(f"  LIGR      AUC: {dataset_df['ligr_auc'].mean():.4f} ± {dataset_df['ligr_auc'].std():.4f} (Δh: {dataset_df['ligr_delta_h'].mean():+.4f})")
        print(f"  REFine    AUC: {dataset_df['refine_auc'].mean():.4f} ± {dataset_df['refine_auc'].std():.4f} (Δh: {dataset_df['refine_delta_h'].mean():+.4f})")
        print(f"  Homophily AUC: {dataset_df['homophily_auc'].mean():.4f} ± {dataset_df['homophily_auc'].std():.4f} (Δh: {dataset_df['homophily_delta_h'].mean():+.4f})")
        
        # Calculate relative performance
        ligr_rel = (dataset_df['ligr_auc'] / dataset_df['original_auc']).mean()
        refine_rel = (dataset_df['refine_auc'] / dataset_df['original_auc']).mean()
        homophily_rel = (dataset_df['homophily_auc'] / dataset_df['original_auc']).mean()
        
        print(f"\n  Relative to Original:")
        print(f"    LIGR: {ligr_rel*100:.1f}% (preserves {ligr_rel*100:.1f}% of performance)")
        print(f"    REFine: {refine_rel*100:.1f}% (preserves {refine_rel*100:.1f}% of performance)")
        print(f"    Homophily: {homophily_rel*100:.1f}% (preserves {homophily_rel*100:.1f}% of performance)")
    
    # Save
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    df.to_csv(f'{output_dir}/link_prediction_{timestamp}.csv', index=False)
    print(f"\n✓ Saved: {output_dir}/link_prediction_{timestamp}.csv")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--datasets', nargs='+', default=['chameleon', 'texas', 'cora'])
    parser.add_argument('--runs', type=int, default=5)
    parser.add_argument('--device', default='cuda:0')
    
    args = parser.parse_args()
    
    all_results = []
    for dataset in args.datasets:
        results = run_structure_preservation_experiment(dataset, args.device, args.runs)
        all_results.extend(results)
    
    create_summary(all_results)
