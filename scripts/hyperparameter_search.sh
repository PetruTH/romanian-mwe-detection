#!/bin/bash
# Hyperparameter search for monolingual RoBERT
# 5 seeds × 2 learning rates = 10 runs

SEEDS=(42 43 44 45 46)
LRS=(2e-5 3e-5)
TOTAL=$(( ${#SEEDS[@]} * ${#LRS[@]} ))
RUN=0

for seed in "${SEEDS[@]}"; do
    for lr in "${LRS[@]}"; do
        RUN=$((RUN + 1))
        OUTPUT_DIR="outputs/robert_seed${seed}_lr${lr}"
        echo "========================================"
        echo "Run $RUN/$TOTAL | Seed=$seed | LR=$lr"
        echo "Output: $OUTPUT_DIR"
        echo "========================================"

        python -m src.main --experiment monolingual_robert --fp16 --seed $seed --learning_rate $lr --output_dir $OUTPUT_DIR

        if [ $? -ne 0 ]; then
            echo "FAILED: Seed=$seed LR=$lr"
        else
            echo "DONE: Seed=$seed LR=$lr"
        fi
    done
done

# Find best model
echo ""
echo "========================================"
echo "Finding best model..."
echo "========================================"

BEST_F1=0
BEST_DIR=""

for seed in "${SEEDS[@]}"; do
    for lr in "${LRS[@]}"; do
        RESULTS_PATH="outputs/robert_seed${seed}_lr${lr}/best_model/results.json"
        if [ -f "$RESULTS_PATH" ]; then
            F1=$(python -c "import json; print(json.load(open('$RESULTS_PATH'))['unseen_f1'])")
            echo "Seed=$seed LR=$lr => Unseen F1: ${F1}%"
            BETTER=$(python -c "print(1 if $F1 > $BEST_F1 else 0)")
            if [ "$BETTER" = "1" ]; then
                BEST_F1=$F1
                BEST_DIR="outputs/robert_seed${seed}_lr${lr}/best_model"
            fi
        fi
    done
done

echo ""
echo "Best model: $BEST_DIR (Unseen F1: ${BEST_F1}%)"

# Evaluate best model on test set
if [ -n "$BEST_DIR" ]; then
    echo ""
    echo "Evaluating best model on TEST set..."
    python -m src.main --evaluate --model_dir $BEST_DIR
fi
