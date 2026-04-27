param(
    [string]$PythonExe = ".\.venv\Scripts\python.exe"
)

$ErrorActionPreference = "Stop"

Write-Host "═══════════════════════════════════════════════════════════════════"
Write-Host "  CoherenceNet V1.1 - Full Test Suite (PowerShell)"
Write-Host "═══════════════════════════════════════════════════════════════════"
Write-Host ""

if (-not (Test-Path $PythonExe)) {
    $pythonCommand = Get-Command python -ErrorAction SilentlyContinue
    if ($null -eq $pythonCommand) {
        throw "Python executable not found. Activate a virtual environment or install python on PATH."
    }
    $PythonExe = $pythonCommand.Source
}

if (-not (Test-Path "results")) {
    New-Item -ItemType Directory -Path "results" | Out-Null
    Write-Host "Created results/ directory"
}

$experiments = @(
    @{ Name = "EXPERIMENT 1: CONVERGENCE SPEED"; Cmd = "experiments/exp_convergence.py" },
    @{ Name = "EXPERIMENT 2: NOISE ROBUSTNESS"; Cmd = "experiments/exp_robustness.py" },
    @{ Name = "EXPERIMENT 3: ABLATION STUDY"; Cmd = "experiments/exp_ablation.py" },
    @{ Name = "EXPERIMENT 4: FAST PROOF"; Cmd = "experiments/exp_minimal_proof.py" },
    @{ Name = "EXPERIMENT 5: SPATIAL COHERENCE FIELD"; Cmd = "experiments/exp_spatial_coherence_field.py --steps 240 --grid 96 --psi-base 27.0 --source-gain 0.7" },
    @{ Name = "EXPERIMENT 6: NEURAL COHERENCE"; Cmd = "experiments/exp_neural_coherence.py" },
    @{ Name = "EXPERIMENT 7: HYBRID COHERENCE PIPELINE"; Cmd = "experiments/exp_hybrid_coherence_pipeline.py" },
    # --- V2.0 HexaMirrorEngine Tests ---
    @{ Name = "EXPERIMENT 8: V2 HEXAMIRROR CIFAR"; Cmd = "experiments/exp_cifar_vision.py --use-hexa-mirror --lambda-mirror 0.05 --mirror-warmup-epochs 5 --ablation-mode full" }
)

foreach ($exp in $experiments) {
    Write-Host ""
    Write-Host "═══════════════════════════════════════════════════════════════════"
    Write-Host "  $($exp.Name)"
    Write-Host "═══════════════════════════════════════════════════════════════════"
    Write-Host ""

    $parts = $exp.Cmd.Split(" ")
    $script = $parts[0]
    if (-not (Test-Path $script)) {
        throw "Missing script: $script"
    }

    & $PythonExe @parts
    if ($LASTEXITCODE -ne 0) {
        throw "$($exp.Name) failed with exit code $LASTEXITCODE"
    }

    Write-Host "✅ $($exp.Name) completed successfully"
}

Write-Host ""
Write-Host "═══════════════════════════════════════════════════════════════════"
Write-Host "  TEST SUITE COMPLETE ✅"
Write-Host "═══════════════════════════════════════════════════════════════════"
Write-Host ""
Write-Host "Generated Results:"
Write-Host "  - results/exp_convergence.png"
Write-Host "  - results/exp_convergence_metrics.png"
Write-Host "  - results/exp_robustness.png"
Write-Host "  - results/exp_ablation.png"
Write-Host "  - results/exp_minimal_proof_multiseed.png"
Write-Host "  - results/exp_field_dynamics_grid96_steps240_psi27.0.png"
Write-Host "  - results/exp_neural_coherence.png"
Write-Host "  - results/exp_semantic_field.png"
Write-Host "  - results/exp_v2_telemetry.json"
Write-Host "  - results/exp_v2_full_comparison.png"
Write-Host ""
Write-Host "See README.md for interpretation and Chapter 11 wrap-up."
