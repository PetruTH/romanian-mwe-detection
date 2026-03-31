#!/bin/bash
# =============================================================================
# Run MWE Detection Experiments
# =============================================================================
# Reproduces all experiments from the paper:
#   "Romanian Multiword Expression Detection Using Multilingual
#    Adversarial Training and Lateral Inhibition" (Avram et al., 2023)
#
# Usage:
#   bash scripts/run_experiment.sh                    # Run all experiments
#   bash scripts/run_experiment.sh monolingual_robert # Run specific experiment
#   bash scripts/run_experiment.sh --monolingual      # Run all monolingual
#   bash scripts/run_experiment.sh --multilingual     # Run all multilingual
# =============================================================================

set -e

BASE_CONFIG="configs/base_config.yaml"
EXPERIMENT_CONFIG="configs/experiment_config.yaml"

# Monolingual experiments (Table 1)
MONO_EXPERIMENTS=(
    "monolingual_robert"
    "monolingual_distil_robert"
    "monolingual_mbert"
    "monolingual_xlmr"
)

# Multilingual experiments (Table 2)
MULTI_EXPERIMENTS=(
    "multilingual_mbert"
    "multilingual_mbert_li"
    "multilingual_mbert_adv"
    "multilingual_mbert_li_adv"
    "multilingual_xlmr"
    "multilingual_xlmr_li"
    "multilingual_xlmr_adv"
    "multilingual_xlmr_adv_li"
)

run_experiment() {
    local experiment_name=$1
    echo "============================================"
    echo "Running: ${experiment_name}"
    echo "============================================"

    python -m src.main \
        --base_config "${BASE_CONFIG}" \
        --experiment_config "${EXPERIMENT_CONFIG}" \
        --experiment "${experiment_name}"

    echo ""
    echo "Completed: ${experiment_name}"
    echo ""
}

if [ "$1" == "--monolingual" ]; then
    echo "Running all monolingual experiments (Table 1)..."
    for exp in "${MONO_EXPERIMENTS[@]}"; do
        run_experiment "$exp"
    done

elif [ "$1" == "--multilingual" ]; then
    echo "Running all multilingual experiments (Table 2)..."
    for exp in "${MULTI_EXPERIMENTS[@]}"; do
        run_experiment "$exp"
    done

elif [ -n "$1" ]; then
    # Run specific experiment
    run_experiment "$1"

else
    # Run all experiments
    echo "Running ALL experiments..."
    echo ""

    echo "=== Table 1: Monolingual Training ==="
    for exp in "${MONO_EXPERIMENTS[@]}"; do
        run_experiment "$exp"
    done

    echo "=== Table 2: Multilingual Training ==="
    for exp in "${MULTI_EXPERIMENTS[@]}"; do
        run_experiment "$exp"
    done

    echo "============================================"
    echo "All experiments completed!"
    echo "Results saved in outputs/ directory."
    echo "============================================"
fi
