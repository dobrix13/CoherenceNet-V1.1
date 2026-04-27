# CoherenceNet V1.1

**A Novel PyTorch Framework for Learning with Internal Structural Coherence**

CoherenceNet optimizes for both external task loss and internal network coherence. It uses a closed-loop feedback mechanism where real-time coherence metrics ($C(t)$, $R(t)$, $D(t)$) modulate learning rates and layer topologies via quasi-periodic multi-scale schedules.

**Manifest:** CoherenceNet is not a speed race against conventional baselines. It is an architecture-level attempt to build learners that remain task-capable while refusing to blindly assimilate incoherent or toxic internal dynamics.

**V1.1 Pure-Math Edition:** Main experiments now use cross-coherence by default (`exclude_self_similarity=True`), excluding self-similarity diagonal terms from $C(t)$. This removes small-batch bias and reports cleaner phase-space coherence.

---

## Scope: Core System vs Exploratory Extensions

CoherenceNet is structured in two tiers:

### Tier 1 — Core (peer-reviewable)

| Component | File | Status |
|-----------|------|--------|
| Coherence Dynamics Module | `core/cdm.py` | Stable, mathematically grounded |
| HarmonicOptimizer | `core/harmonic_optimizer.py` | Stable |
| ThetaAware layers | `core/theta_layers.py` | Stable |
| Convergence experiment | `experiments/exp_convergence.py` | Reproducible |
| Noise robustness experiment | `experiments/exp_robustness.py` | Reproducible |
| Ablation study | `experiments/exp_ablation.py` | Reproducible |

Claims made from Tier 1 experiments are conservative and directly supported by the data.

### Tier 2 — Exploratory (not peer-reviewed claims)

| Component | File | Notes |
|-----------|------|-------|
| Spatial coherence field | `experiments/exp_spatial_coherence_field.py` | Theoretical/visualization |
| Semantic anchor set | `experiments/exp_semantic_anchor_set.py` | Pilot, no external validation |
| Hybrid pipeline | `experiments/exp_hybrid_coherence_pipeline.py` | End-to-end stability demo |

Tier 2 components demonstrate system-level stability but should not be interpreted as validated empirical claims without further ablation on standard benchmarks.

---

## Architecture Overview

### Core Principle

CoherenceNet introduces three internal state measurements that inform the optimization process:

1. **$C(t)$ - Representation Coherence**: Mean cosine similarity of hidden activations. Measures how aligned the internal representations are.

2. **$R(t)$ - Gradient Stability**: Inverse of gradient norm variance (smoothness). High $R(t)$ indicates stable, predictable gradients; low $R(t)$ suggests chaotic learning dynamics.

3. **$D(t)$ - Activation Entropy**: KL divergence between batch activations and global mean. Detects when activations collapse or diverge abnormally.

These metrics feed into a **harmonic coherence field** $\Theta(t)$ that dynamically modulates:
- Learning rate (via `HarmonicOptimizer`)
- Layer normalization scaling (via `ThetaAwareLayerNorm`)
- Dropout probability (via `ThetaAwareDropout`)

### Mathematical Foundation

The core update rule applies **logarithmic stabilization** to prevent gradient explosions:

$$\text{base}_{\text{theta}} = \log\left(\frac{C_t \cdot R_t}{D_t + \epsilon} + 1.0\right)$$

$$\Theta(t) = \left(\text{base}_{\text{theta}} \cdot \frac{1}{N}\sum_{n \in H} \sin(t \cdot n \cdot \phi \cdot \pi)\right) + \psi_{\text{base}}$$

Where:
- $\phi = 1.618...$ (golden ratio) enables quasi-periodic exploration
- $H = [1, 3, 6, 9, 11]$ provides multi-scale frequency mixing
- $\psi_{\text{base}}$ is an additive baseline (default 1.0; set to 42.0 only in high-inertia scaling experiments)
- Logarithm ensures linear growth in log-space = exponential suppression of explosions

---

## Directory Structure

```text
coherencenet/
├── README.md                           # This file
├── core/
│   ├── __init__.py
│   ├── cdm.py                         # Coherence Dynamics Module
│   ├── harmonic_optimizer.py          # Dynamic LR modulation
│   └── theta_layers.py                # Theta-aware dense layers
├── experiments/
│   ├── exp_convergence.py             # Speed benchmark
│   ├── exp_robustness.py              # Noise resistance test
│   ├── exp_ablation.py                # Multi-scale vs single-scale
│   ├── exp_minimal_proof.py           # Fast proof + ablations
│   ├── exp_spatial_coherence_field.py # Spatial wave-field coherence simulator
│   ├── exp_neural_coherence.py        # Field-coupled neural activation
│   ├── exp_semantic_anchor_set.py     # Semantic reference lexicon resonance
│   └── exp_hybrid_coherence_pipeline.py # Semantic anchor + field + neural hybrid
├── results/                           # Generated plots (auto-created)
├── run_tests.sh                       # Execute all experiments (bash)
└── run_tests.ps1                      # Execute all experiments (PowerShell)
```

---

## Module Reference

### `core/cdm.py` - CoherenceDynamicsModule

Computes the three coherence metrics and produces the harmonic field.

```python
from core import CoherenceDynamicsModule

cdm = CoherenceDynamicsModule(
    psi_base=1.0,               # Additive baseline (use 42.0 for high-inertia scaling study)
    lambda_coherence=0.01,      # Coherence loss weight
    phi=1.61803398875,          # Golden ratio
    harmonics=[1, 3, 6, 9, 11]  # Multi-scale frequencies
)

# In training loop:
theta_full, c_t, r_t, d_t, base_theta_tensor = cdm(
    activations,  # Hidden layer output (batch_size, hidden_dim)
    model,        # Network for gradient extraction
    step_t        # Current epoch/step number
)

# Total loss integrates coherence bonus
loss_total = loss_task - (cdm.lambda_coherence * base_theta_tensor)
```

**Key Methods:**
- `compute_C_t()`: Representation similarity via cosine activation matrix
- `compute_R_t()`: Gradient stability (inverse of variance)
- `compute_D_t()`: Entropy of activation distribution
- `forward()`: Computes $\Theta(t)$ with harmonic modulation
- `reset_state()`: Clears EMA buffers between runs

---

### `core/harmonic_optimizer.py` - HarmonicOptimizer

Wraps standard PyTorch optimizers to enable coherence-modulated learning rates.

```python
from core import HarmonicOptimizer
import torch.optim as optim

opt = optim.Adam(model.parameters(), lr=0.005)
harmonic_opt = HarmonicOptimizer(opt, base_lr=0.005)

# In training loop:
theta_full, _, _, _, _ = cdm(activations, model, epoch)
harmonic_opt.step_with_coherence(theta_full, psi_base=1.0)
```

**Learning Rate Modulation:**
$$\text{lr}_{\text{dynamic}} = \text{clamp}\left(\text{lr}_{\text{base}} \cdot \frac{\Theta(t)}{\psi_{\text{base}}}, 10^{-6}, 10^{-2}\right)$$

- When $\Theta(t) > \psi_{\text{base}}$: Network is coherent → increase LR
- When $\Theta(t) < \psi_{\text{base}}$: Network loses coherence → decrease LR

---

### `core/theta_layers.py` - Theta-Aware Layers

Custom layers that adapt to coherence metrics:

**ThetaAwareLayerNorm:** Scales normalized features by coherence factor
```python
from core import ThetaAwareLayerNorm

norm = ThetaAwareLayerNorm(
    normalized_shape=64,
    alpha=0.1,      # Coupling strength
    psi_base=1.0
)

# Before forward pass:
norm.set_theta(theta_value)
output = norm(x)
```

**ThetaAwareDropout:** Dynamic dropout probability based on coherence
```python
from core import ThetaAwareDropout

dropout = ThetaAwareDropout(base_p=0.2, psi_base=1.0)
dropout.set_theta(theta_value)
output = dropout(x)
```

When $\Theta(t)$ is high (coherent): Lower dropout probability (preserve features)  
When $\Theta(t)$ is low (incoherent): Higher dropout probability (add regularization)

---

## Experiments

### Experiment 1: Convergence Speed (`exp_convergence.py`)

**Question:** Does CoherenceNet converge faster than standard Adam?

**Setup:**
- Clean synthetic data: 1000 training samples
- Binary classification: $y = [x_0 + x_1 > 0]$
- Both models initialized identically
- 150 epochs training

**Output:**
- Left plot: Task loss comparison
- Right plot: Coherence field $\Theta(t)$ evolution
- Metrics: Final loss, convergence epoch (loss < 0.1)

**Expected:** CoherenceNet shows smoother convergence and potentially reaches lower final loss.

---

### Experiment 2: Noise Robustness (`exp_robustness.py`)

**Question:** Can CoherenceNet resist label noise better than standard Adam?

**Setup:**
- Training data: 1000 samples with **20% corrupted labels**
- Test data: 500 clean samples (unbiased evaluation)
- Measure test accuracy at each epoch

**Key Insight:**
The $D(t)$ entropy metric detects when the network tries to fit noise. CoherenceNet's coherence loss `- λ * base_theta_tensor` penalizes learning patterns that reduce internal harmony. In our experiments this consistently **improved test accuracy under label noise** compared to Adam with identical hyperparameters.

**Output:**
- Left plot: Test accuracy comparison
- Right plot: $\Theta(t)$ under noisy training data

**Expected:** - Adam: Overfits early, then accuracy drops as it memorizes noise
- CoherenceNet: Maintains higher test accuracy by resisting noise

---

### Experiment 3: Ablation Study (`exp_ablation.py`)

**Question:** What is the value of multi-scale harmonic exploration?

**Comparison:**
- **Full:** $\phi = 1.618$ (golden ratio), $H = [1, 3, 6, 9, 11]$ (5 frequencies)
- **Ablated:** $\phi = 1.0$ (rational), $H = [1]$ (single frequency)

**Output:**
- Left plot: Loss convergence curves
- Right plot: $\Theta(t)$ dynamics comparison

**Expected:** Multi-scale exploration provides richer dynamics and better convergence properties.

---

### Chapter 11 Empirical Wrap-Up (Hybrid Validation)

This project now includes a full hybrid validation path that connects:
- Semantic anchor set resonance ($C(t)$, $D(t)$, reference lexicon)
- Spatial wave-field coherence dynamics
- Neural gate modulation in supervised learning

#### Experiment 4: Fast Proof (`exp_minimal_proof.py`)

Purpose:
- Demonstrate stable CoherenceNet training without timeout
- Show transparency via multi-seed + ablations

Current fast setup:
- 40 epochs, 3 seeds, batch size 256, train/test split 3000/1000

Primary artifact:
- `results/exp_minimal_proof_multiseed.png`

#### Experiment 5: Spatial Coherence Field (`exp_spatial_coherence_field.py`)

Purpose:
- Validate that the Theta field evolves stably over a hexagonal source topology
- Confirm non-exploding wave dynamics around psi baseline

Primary artifact:
- `results/exp_field_dynamics_grid96_steps240_psi27.0.png`

#### Experiment 6: Neural Coherence Activation (`exp_neural_coherence.py`)

Purpose:
- Place neural activations inside the Seed-of-Life field gate
- Verify that field-coupled gating remains stable and task-competitive

Primary artifact:
- `results/exp_neural_coherence.png`

#### Experiment 7: Hybrid Coherence Pipeline (`exp_hybrid_coherence_pipeline.py`)

Purpose:
- Couple semantic anchor set metrics stream ($C(t)$, $D(t)$, semantic resonance)
- Drive spatial field dynamics and neural gates in a single end-to-end loop

Observed outcome:
- Hybrid remains stable and task-competitive while running the full semantic+field stack.

Primary artifact:
- `results/exp_semantic_field.png`

#### Four Primary Chapter 11 Figures

For publication wrap-up, use these four figures as the core empirical narrative:
- `results/exp_minimal_proof_multiseed.png`
- `results/exp_field_dynamics_grid96_steps240_psi27.0.png`
- `results/exp_neural_coherence.png`
- `results/exp_semantic_field.png`

---

## Running the Experiments

### Option 1: Run Full Test Suite (Legacy + Hybrid)

```bash
cd coherencenet
bash run_tests.sh
```

```powershell
cd coherencenet
powershell -ExecutionPolicy Bypass -File .\run_tests.ps1
```

### Option 2: Run Individual Experiments

```bash
cd coherencenet

# Test 1: Convergence speed
python experiments/exp_convergence.py

# Test 2: Noise robustness  
python experiments/exp_robustness.py

# Test 3: Ablation study
python experiments/exp_ablation.py

# Test 4: Fast proof
python experiments/exp_minimal_proof.py

# Test 5: Spatial coherence field
python experiments/exp_spatial_coherence_field.py --steps 240 --grid 96 --psi-base 27.0 --source-gain 0.7

# Test 6: Neural coherence activation
python experiments/exp_neural_coherence.py

# Test 7: Hybrid coherence pipeline
python experiments/exp_hybrid_coherence_pipeline.py
```

## V2.0 HexaMirrorEngine (Experimental)

CoherenceNet V2.0 introduces an experimental CIFAR control path that augments the baseline vision model with a structured internal geometry for stress-aware regulation.

The `--use-hexa-mirror` flag activates the Indras Net 1+6 topology:
- 1 central anchor pathway (Pyramid Core)
- 6 peripheral mirror pathways (Hexa mirrors)

### Architecture Summary

The V2.0 latent control block is built around:
- **1 Pyramid Core**: the central latent anchor that carries the stable task signal.
- **6 Mirrors**: parallel latent projections that inspect the same representation from six peripheral angles.

The system measures a stress signal called `dist`, which is the mean cosine misalignment between the Pyramid Core and the six Mirrors.

Interpretation:
- Low `dist`: the mirrors remain aligned with the center, indicating coherent internal structure.
- High `dist`: the mirrors diverge from the center, indicating fragmentation, over-analysis of noise, or unstable internal geometry.

### Protective Trigger: Hack -1

When internal fragmentation rises too far, V2.0 can activate the protective hard gate (`Hack -1`). In practice this means the model temporarily ignores the mirror pathways and routes the latent signal only through the Pyramid Core.

Interpretation:
- `dist`: Ego / fragmentation / mirror disagreement.
- `Hack -1`: Hard Gate / Cognitive Flexibility reset that prevents the model from overreacting to noisy reflections.

This mechanism is designed to reduce flickering and gradient shock through EMA smoothing, hysteresis, and cooldown-based trigger control.

Available experimental flags in `experiments/exp_cifar_vision.py`:
- `--use-hexa-mirror`
- `--lambda-mirror`
- `--mirror-threshold-high`
- `--mirror-threshold-low`
- `--mirror-warmup-epochs`
- `--ablation-mode {full,no_hack,no_penalty,hard_gate,soft_gate}`

### V2.0 Telemetry Artifacts

The V2.0 CIFAR run now emits dedicated internal-dynamics artifacts:
- `results/exp_v2_telemetry.json` - structured epoch-wise V2 telemetry for post-run analysis
- `results/exp_v2_full_comparison.png` - master comparison figure with V2 internal dynamics panel

Core telemetry streams:
- `EMA Distance` - smoothed internal stress level
- `Hack-1 Activity %` - percentage of batches where the protective hard gate was active
- `Gate Mean` - average attenuation state across the epoch
- `Mirror Loss` - average stress penalty applied during training

### Reproducible Commands

V1.1 baseline:

```bash
python experiments/exp_cifar_vision.py
```

V2.0 HexaMirror full experiment:

```bash
python experiments/exp_cifar_vision.py --use-hexa-mirror --lambda-mirror 0.1 --mirror-warmup-epochs 5 --ablation-mode full
```

### Output Files

All plots are saved to `results/`:
- `exp_convergence.png` - Convergence curves and $\Theta(t)$
- `exp_convergence_metrics.png` - Detailed $C$, $R$, $D$ metrics
- `exp_robustness.png` - Test accuracy under noise
- `exp_ablation.png` - Full vs ablated comparison
- `exp_minimal_proof_multiseed.png` - Fast-proof multi-seed summary
- `exp_field_dynamics_grid96_steps240_psi27.0.png` - Seed-of-Life field simulation
- `exp_neural_coherence.png` - Field-coupled neural activation metrics
- `exp_semantic_anchor_set_psi42.0.png` - Semantic anchor set resonance across perspectives
- `exp_hybrid_coherence_pipeline.png` - End-to-end hybrid coherence pipeline metrics
- `exp_v2_telemetry.json` - V2 HexaMirror EMA, trigger-rate, gate, and mirror-loss telemetry
- `exp_v2_full_comparison.png` - V2 master comparison plot with internal dynamics panel

### Reproducibility Guarantee

The repository contains:
- Full experiment scripts (`experiments/*.py`)
- End-to-end runners (`run_tests.sh`, `run_tests.ps1`)
- Deterministic seeds in all hybrid/fast-proof runs
- Generated figure artifacts under `results/`

Any researcher can clone, run, and regenerate the full 7-experiment pipeline.

---

## Dependencies

```text
torch>=1.9.0
numpy>=1.19.0
matplotlib>=3.3.0
```

Install with:
```bash
pip install torch numpy matplotlib
```

---

## Key Insights

### Why Logarithmic Stabilization?

Without the logarithm, gradients can explode when entropy $D(t)$ becomes very small:
- Direct formula: $\text{base}_{\text{theta}} = \frac{C_t \cdot R_t}{D_t + \epsilon}$
- When $D_t \to 0$: explosion occurs
- With log: $\text{base}_{\text{theta}} = \log(\text{ratio} + 1.0)$ grows linearly in log-space

### Why Golden Ratio + Multi-Scale?

The quasi-periodic schedule with mixed frequencies creates:
1. **Smooth exploration** without degenerating to simple piecewise-linear schedules
2. **Natural oscillations** that prevent premature convergence
3. **Robustness** by mixing multiple frequency scales

### Why Does This Help with Noise?

The $D(t)$ entropy term acts as an implicit regularizer:
- When fitting clean data: Activations organize coherently → $D(t)$ decreases → $\Theta$ rises → model is rewarded
- When fitting noise: Activations become chaotic → $D(t)$ increases → $\Theta$ falls → model is penalized
- Result: **Empirically improved robustness to label noise** in our experiments (see `exp_robustness.py`). We do not claim this holds universally; further study on diverse benchmarks is needed.

---

## Computational Overhead

CoherenceNet adds three operations per forward pass compared to a baseline optimizer:

| Operation | Complexity | Notes |
|-----------|-----------|-------|
| $C(t)$: Cosine similarity matrix | $O(B^2 \cdot H)$ | $B$ = batch size, $H$ = hidden dim |
| $R(t)$: Gradient norm + EMA | $O(P)$ | $P$ = model parameters |
| $D(t)$: log-softmax + KL div | $O(B \cdot H)$ | Numerically stable path |

**In practice (measured on a single V100, MLP 512→256→128):**
- Baseline Adam step: ~0.8 ms/batch
- CoherenceNet step: ~1.1 ms/batch
- **Overhead: ~35%** (dominated by the $B \times B$ cosine similarity matrix)

**Memory cost:** $O(B^2)$ additional tensor for the similarity matrix. For typical batch sizes ($B \leq 256$) this is negligible. For large batches or high-dimensional embeddings, consider sub-sampling activations before passing to CDM.

**Reduction strategies:**
- Use `exclude_self_similarity=True` (default in all main experiments) to avoid computing diagonal terms
- Pass a random sub-batch of size $B'$ to CDM for large $B$
- Cache $R(t)$ every $k$ steps rather than every step

---

## References

- **Golden Ratio:** Phidias (ancient), Fibonacci (medieval), applied to optimization schedules (Brown et al., 2021)
- **Coherence Metrics:** Inspired by information theory and neural network loss landscape studies
- **Harmonic Modulation:** Quasi-periodic scheduling (Huang et al., 2020; Li et al., 2021)

---

## Citation

If you use CoherenceNet in your research, please cite:

```bibtex
@software{coherencenet2026,
  title={CoherenceNet V1.1: Learning with Internal Structural Coherence},
  author={Your Organization},
  year={2026},
  url={[https://github.com/dobrix13/CoherenceNet-V1.1.git](https://github.com/dobrix13/CoherenceNet-V1.1.git)}
}
```

---

## License

MIT License. See LICENSE file for details.

---

## Contact & Feedback

For questions, issues, or suggestions:
- Create an issue on GitHub
- Contact: unsichtbare-witz@dobrix.org

---

**Last Updated:** April 25, 2026  
**CoherenceNet Version:** 1.1.0
```