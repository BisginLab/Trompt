#!/bin/bash

# Script to run all dual vocabulary experiments
# This will train models with both realistic and consistent vocabulary approaches
# for all three dataset sizes (10k, 100k, full)

set -e  # Exit on any error

echo "=========================================="
echo "DUAL VOCABULARY TROMPT EXPERIMENTS"
echo "=========================================="

# Function to run training for a specific dataset size
run_experiments_for_size() {
    local size=$1
    echo ""
    echo "==========================================
    echo "TRAINING $size MODELS"
    echo "=========================================="
    
    # Train with both vocabulary approaches
    echo "Starting dual vocabulary training for $size dataset..."
    python dual_vocabulary_training.py \
        --dataset_size $size \
        --approaches both \
        --data_dir data/android_security \
        --indices_dir indices \
        --checkpoint_dir checkpoints \
        --epochs 100 \
        --patience 20 \
        --seed 42
    
    echo "$size models completed!"
}

# Function to check if required files exist
check_prerequisites() {
    echo "Checking prerequisites..."
    
    # Check for data directory
    if [ ! -d "data/android_security" ]; then
        echo "ERROR: data/android_security directory not found!"
        echo "Please ensure the Android Security dataset is properly set up."
        exit 1
    fi
    
    # Check for indices directory
    if [ ! -d "indices" ]; then
        echo "ERROR: indices directory not found!"
        echo "Please create the stratified indices first."
        exit 1
    fi
    
    # Check for specific index files
    for size in 10000 100000; do
        for split in train val test; do
            file="indices/${split}_indices_${size}.npy"
            if [ ! -f "$file" ]; then
                echo "ERROR: $file not found!"
                echo "Please generate stratified indices first."
                exit 1
            fi
        done
    done
    
    echo "✅ All prerequisites found!"
}

# Function to show experiment plan
show_experiment_plan() {
    echo ""
    echo "EXPERIMENT PLAN:"
    echo "================"
    echo "This script will train 6 models total:"
    echo ""
    echo "10k Dataset:"
    echo "  • 10k_realistic  - Uses only categories seen in 10k training split"
    echo "  • 10k_consistent - Uses full dataset vocabulary"
    echo ""
    echo "100k Dataset:"  
    echo "  • 100k_realistic  - Uses only categories seen in 100k training split"
    echo "  • 100k_consistent - Uses full dataset vocabulary"
    echo ""
    echo "Full Dataset:"
    echo "  • full_realistic  - Uses full dataset vocabulary (same as consistent)"
    echo "  • full_consistent - Uses full dataset vocabulary"
    echo ""
    echo "Expected runtime: 2-4 hours per dataset size"
    echo "Total expected runtime: 6-12 hours"
    echo ""
}

# Function to run evaluation after all training is complete
run_evaluation() {
    echo ""
    echo "=========================================="
    echo "RUNNING DUAL VOCABULARY EVALUATION"
    echo "=========================================="
    
    python dual_vocabulary_evaluation.py
    
    echo ""
    echo "Evaluation completed! Check the generated plots and CSV files."
}

# Main execution
main() {
    echo "Starting dual vocabulary experiments..."
    echo "Timestamp: $(date)"
    
    # Check prerequisites
    check_prerequisites
    
    # Show plan and ask for confirmation
    show_experiment_plan
    read -p "Continue with training? (y/N): " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        echo "Aborted."
        exit 0
    fi
    
    # Create checkpoint directory
    mkdir -p checkpoints
    
    # Run experiments for each dataset size
    echo ""
    echo "Starting training experiments..."
    
    # Start with smallest dataset
    run_experiments_for_size "10k"
    
    # Medium dataset
    run_experiments_for_size "100k" 
    
    # Full dataset
    run_experiments_for_size "full"
    
    echo ""
    echo "=========================================="
    echo "ALL TRAINING COMPLETED!"
    echo "=========================================="
    echo "Timestamp: $(date)"
    
    # Ask if user wants to run evaluation immediately
    echo ""
    read -p "Run evaluation now? (y/N): " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        run_evaluation
    else
        echo "You can run evaluation later with:"
        echo "python dual_vocabulary_evaluation.py"
    fi
    
    echo ""
    echo "🎉 Dual vocabulary experiments completed!"
    echo ""
    echo "Generated models can be found in checkpoints/ directory"
    echo "Model naming format: best_model_{size}_{approach}.pt"
    echo ""
    echo "To analyze results:"
    echo "1. Run: python dual_vocabulary_evaluation.py"
    echo "2. Check generated plots and CSV files"
    echo "3. Compare realistic vs consistent vocabulary approaches"
}

# Handle interruption gracefully
trap 'echo ""; echo "Experiment interrupted. Partial results may be available in checkpoints/"; exit 1' INT

# Run main function
main "$@"