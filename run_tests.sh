#!/bin/bash

###############################################################################
# CoherenceNet V1.0 - Test Suite Runner
#
# Executes legacy and hybrid experiments and generates comparison plots:
# 1. exp_convergence.py  - Convergence speed benchmark
# 2. exp_robustness.py   - Noise resistance test
# 3. exp_ablation.py     - Multi-scale vs single-scale exploration
# 4. exp_minimal_proof.py - Fast proof + ablations
# 5. exp_spatial_coherence_field.py - Spatial wave-field coherence simulator
# 6. exp_neural_coherence.py       - Field-coupled neural activation
# 7. exp_hybrid_coherence_pipeline.py - Semantic anchor + field + neural hybrid
#
# Usage:
#   bash run_tests.sh
#   or
#   ./run_tests.sh (if executable)
###############################################################################

set -e  # Exit on any error

echo "═══════════════════════════════════════════════════════════════════"
echo "  CoherenceNet V1.0 - Comprehensive Test Suite"
echo "═══════════════════════════════════════════════════════════════════"
echo ""

# Determine Python executable
if command -v python3 &> /dev/null; then
    PYTHON=python3
elif command -v python &> /dev/null; then
    PYTHON=python
else
    echo "❌ Error: Python not found. Please install Python 3.8+"
    exit 1
fi

echo "🐍 Using Python: $PYTHON"
echo "📍 Working directory: $(pwd)"
echo ""

run_exp() {
    local title="$1"
    local cmd="$2"

    echo ""
    echo "═══════════════════════════════════════════════════════════════════"
    echo "  $title"
    echo "═══════════════════════════════════════════════════════════════════"
    echo ""

    eval "$cmd"
    if [ $? -eq 0 ]; then
        echo "✅ $title completed successfully"
    else
        echo "❌ $title failed"
        exit 1
    fi
}

# Create results directory
if [ ! -d "results" ]; then
    mkdir -p results
    echo "📁 Created results/ directory"
fi

if [ ! -f "experiments/exp_convergence.py" ]; then echo "❌ Error: experiments/exp_convergence.py not found"; exit 1; fi
if [ ! -f "experiments/exp_robustness.py" ]; then echo "❌ Error: experiments/exp_robustness.py not found"; exit 1; fi
if [ ! -f "experiments/exp_ablation.py" ]; then echo "❌ Error: experiments/exp_ablation.py not found"; exit 1; fi
if [ ! -f "experiments/exp_minimal_proof.py" ]; then echo "❌ Error: experiments/exp_minimal_proof.py not found"; exit 1; fi
if [ ! -f "experiments/exp_spatial_coherence_field.py" ]; then echo "❌ Error: experiments/exp_spatial_coherence_field.py not found"; exit 1; fi
if [ ! -f "experiments/exp_neural_coherence.py" ]; then echo "❌ Error: experiments/exp_neural_coherence.py not found"; exit 1; fi
if [ ! -f "experiments/exp_hybrid_coherence_pipeline.py" ]; then echo "❌ Error: experiments/exp_hybrid_coherence_pipeline.py not found"; exit 1; fi

run_exp "EXPERIMENT 1: CONVERGENCE SPEED" "$PYTHON experiments/exp_convergence.py"
run_exp "EXPERIMENT 2: NOISE ROBUSTNESS" "$PYTHON experiments/exp_robustness.py"
run_exp "EXPERIMENT 3: ABLATION STUDY" "$PYTHON experiments/exp_ablation.py"
run_exp "EXPERIMENT 4: FAST PROOF" "$PYTHON experiments/exp_minimal_proof.py"
run_exp "EXPERIMENT 5: SPATIAL COHERENCE FIELD" "$PYTHON experiments/exp_spatial_coherence_field.py --steps 240 --grid 96 --psi-base 27.0 --source-gain 0.7"
run_exp "EXPERIMENT 6: NEURAL COHERENCE" "$PYTHON experiments/exp_neural_coherence.py"
run_exp "EXPERIMENT 7: HYBRID COHERENCE PIPELINE" "$PYTHON experiments/exp_hybrid_coherence_pipeline.py"

echo ""
echo "═══════════════════════════════════════════════════════════════════"
echo "  TEST SUITE COMPLETE ✅"
echo "═══════════════════════════════════════════════════════════════════"
echo ""
echo "📊 Generated Results:"
echo "   • results/exp_convergence.png"
echo "   • results/exp_convergence_metrics.png"
echo "   • results/exp_robustness.png"
echo "   • results/exp_ablation.png"
echo "   • results/exp_minimal_proof_multiseed.png"
echo "   • results/exp_field_dynamics_grid96_steps240_psi27.0.png"
echo "   • results/exp_neural_coherence.png"
echo "   • results/exp_hybrid_coherence_pipeline.png"
echo ""
echo "📖 For detailed analysis, see README.md"
echo ""
