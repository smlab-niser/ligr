#!/bin/bash
# Quick script to regenerate specific ablation figures

set -e

echo "=============================================================================="
echo "                    REGENERATE ABLATION FIGURES"
echo "=============================================================================="
echo ""

# Activate conda environment
eval "$(conda shell.bash hook)"
conda activate ligr

# Get script directory and project root
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

# Change to project directory
cd "$PROJECT_ROOT"

# Parse arguments
if [ "$#" -eq 0 ]; then
    echo "Usage: $0 [all|budget|threshold|depth|label_rate|add_delete|noise|summary]"
    echo ""
    echo "Examples:"
    echo "  $0 all                    # Regenerate all figures"
    echo "  $0 budget threshold       # Regenerate budget and threshold figures"
    echo "  $0 summary                # Regenerate summary figure only"
    echo ""
    exit 1
fi

# Run plotting script
echo "Generating figures: $@"
echo ""
python src/scripts/plot_ablations.py --ablations "$@" --output_dir figures/

echo ""
echo "=============================================================================="
echo "✓ FIGURES GENERATED SUCCESSFULLY"
echo "=============================================================================="
echo ""
echo "Output directory: figures/"
echo ""
ls -lh figures/*.pdf | grep -E "$(echo "$@" | sed 's/ /|/g')" || ls -lh figures/*.pdf
echo ""
