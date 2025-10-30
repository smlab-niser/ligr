# LIGR: Label Informativeness-Guided Rewiring

Implementation of Label Informativeness-Guided Rewiring for Graph Neural Networks on heterophilous graphs.

## Installation

```bash
# Create environment
conda create -n ligr python=3.10
conda activate ligr

# Install dependencies
pip install -r requirements.txt
```

## Running Experiments

All experiment scripts are located in `src/scripts/`.

### Quick Test
```bash
python src/scripts/run_experiments.py --mode quick --datasets cora
```

### Full Experiments (Single GPU)
```bash
python src/scripts/run_experiments.py --mode full --num_runs 5
```

### Full Experiments (4 GPUs - Parallel, 4× faster)
```bash
python src/scripts/run_experiments_parallel.py --gpus 0 1 2 3 --num_runs 5
```

### Ablation Studies (Standard)
```bash
python src/scripts/run_experiments.py --mode ablation
# Tests: budget, threshold, operation, LI vs homophily correlation
# Datasets: Squirrel (heterophilous) + Cora (homophilous)
# Time: ~2 hours with IncrementalLIGR
```

### Extended Ablation Studies (All)
```bash
python src/scripts/run_experiments.py --mode extended_ablation
# Includes all ablations + class sensitivity study
# Time: ~3 hours
```

### Class Sensitivity Study
```bash
python src/scripts/run_experiments.py --mode class_sensitivity
# Tests LIGR across 3, 5, and 7 classes
# Datasets: Pubmed, Actor, Cora
```

### Rewiring Dynamics Tracking
```bash
python src/scripts/run_experiments.py --mode dynamics --datasets squirrel
# Tracks LI and accuracy evolution during rewiring
# Generates convergence plots
```

### Generate Figures
```bash
# Generate all ablation figures
bash src/scripts/regenerate_figures.sh all

# Generate specific figures
bash src/scripts/regenerate_figures.sh budget threshold

# Generate preservation tradeoff plot
python src/scripts/plot_preservation_tradeoff.py --input results/combined_results.csv --output_dir figures
```

## Datasets

**Homophilous**: Cora, Citeseer, Pubmed
**Heterophilous**: Texas, Wisconsin, Cornell, Chameleon, Squirrel, Actor

## Methods

- **None**: Original graph
- **LIGR**: Our method (Label Informativeness-Guided Rewiring)
- **REFine**: Reference graph with label-driven diffusion
- **DHGR**: Directed Heterophily Graph Rewiring
- **Homophily Max**: Greedy homophily maximization

## Models

- GCN (2 layers, 64 hidden units)
- GraphSAGE (2 layers, 64 hidden units)
- GAT (2 layers, 64 hidden units)

## Results

Results saved to `results/`:
- `results_TIMESTAMP.csv` - Main results
- `combined_results.csv` - Combined results (parallel mode)
- `ablation_*.json` - Ablation study results

Figures saved to `figures/`:
- All generated plots in PDF format

## Citation

```bibtex
@article{ligr2025,
  title   = {LIGR: Label Informativeness-Guided Rewiring for Graph Neural Networks},
  author  = {Rucha Bhalchandra Joshi and Subhankar Mishra},
  year    = {2025}
}
```
