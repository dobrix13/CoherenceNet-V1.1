"""
Minimal Viable Proof — CoherenceNet vs Standard Adam
======================================================
Proof-ready eksperiments, kas demonstrē θ_full efektu uz reālu uzdevumu konverģenci.
Skeptiķiem: identiski sākuma stāvokļi, godīgs loss salīdzinājums, multi-seed validācija.

Palaid:
    python experiments/exp_minimal_proof.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ============================================================
# 1. COHERENCENET KODOLS
# ============================================================

class CoherenceDynamicsModule(nn.Module):
    def __init__(self, psi_base=1.0, lambda_coherence=0.01):
        super().__init__()
        self.epsilon = 1e-8
        self.psi_base = psi_base
        self.phi = 1.61803398875
        self.harmonics = [1, 3, 6, 9, 11]
        self.lambda_coherence = lambda_coherence
        self.ema_grad_norm = None
        self.ema_theta = None

    def compute_C_t(self, activations):
        """Kosīnusa līdzība aktivāciju kopumā"""
        h_norm = F.normalize(activations, p=2, dim=1)
        sim = torch.matmul(h_norm, h_norm.t())
        n = activations.size(0)
        if n <= 1:
            return torch.tensor(1.0, device=activations.device, dtype=activations.dtype)
        off_diag = torch.sum(sim) - sim.diag().sum()
        return off_diag / (n * (n - 1))

    def compute_R_t(self, model):
        """Gradienta stabilitāte (EMA)"""
        total_norm = sum(
            p.grad.data.norm(2).item() ** 2 
            for p in model.parameters() if p.grad is not None
        ) ** 0.5
        
        if self.ema_grad_norm is None:
            self.ema_grad_norm = total_norm
            return torch.tensor(1.0)
        
        self.ema_grad_norm = 0.9 * self.ema_grad_norm + 0.1 * total_norm
        R_t = 1.0 / (abs(total_norm - self.ema_grad_norm) + self.epsilon)
        return torch.clamp(torch.tensor(R_t), min=0.1, max=10.0)

    def compute_D_t(self, activations):
        """Entropija aktivāciju sadalījumā"""
        log_p = F.log_softmax(activations, dim=-1)
        p = torch.exp(log_p)
        p_global = torch.mean(p, dim=0, keepdim=True)
        return torch.clamp(
            F.kl_div(log_p, p_global.expand_as(p), reduction='batchmean'),
            min=1e-6, max=10.0
        )

    def forward(self, activations, model, step_t):
        """Aprēķina θ_full ar harmoniku superpozīciju"""
        C_t = self.compute_C_t(activations)
        R_t = self.compute_R_t(model)
        D_t = self.compute_D_t(activations)
        
        base_theta = (C_t * R_t) / (D_t + self.epsilon)
        
        harmonic_sum = sum(
            math.sin(step_t * n * self.phi * math.pi) 
            for n in self.harmonics
        )
        harmonic_multiplier = base_theta.item() * (harmonic_sum / len(self.harmonics))
        
        theta_full = harmonic_multiplier + self.psi_base
        
        if self.ema_theta is None:
            self.ema_theta = theta_full
        else:
            self.ema_theta = 0.9 * self.ema_theta + 0.1 * theta_full
        
        return self.ema_theta, C_t.item(), R_t.item(), D_t.item(), base_theta


class HarmonicOptimizer:
    """Modulē learning rate pēc θ_full dinamikas"""
    
    def __init__(self, optimizer, base_lr):
        self.optimizer = optimizer
        self.base_lr = base_lr

    def step_with_coherence(self, theta_full, psi_base=1.0):
        coherence_ratio = theta_full / psi_base
        dynamic_lr = max(1e-6, min(1e-2, self.base_lr * coherence_ratio))
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = dynamic_lr
        self.optimizer.step()


# ============================================================
# 2. BĀZES MODEĻA ARHITEKTŪRA
# ============================================================

class SimpleNet(nn.Module):
    def __init__(self, input_dim=20, hidden_dim=64, output_dim=2):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x, return_activations=False):
        x = F.relu(self.fc1(x))
        act = F.relu(self.fc2(x))
        logits = self.fc3(act)
        if return_activations:
            return logits, act
        return logits


def create_synthetic_task(num_samples=4000, seed=None):
    """Sintētisks binārās klasifikācijas uzdevums"""
    if seed is not None:
        torch.manual_seed(seed)
    
    X = torch.randn(num_samples, 20)
    # Loģika: ja pirmās divas kolonnās vērtības summa > 0, tad klase 1
    y = (X[:, 0] + X[:, 1] > 0).long()
    return X, y


def train_model_adam(model, X, y, epochs=150, lr=0.005, batch_size=None):
    """Standarta Adam treniņš"""
    if batch_size is None:
        batch_size = len(X)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_history = []
    
    num_batches = (len(X) + batch_size - 1) // batch_size
    
    for epoch in range(epochs):
        epoch_loss = 0.0
        for batch_idx in range(num_batches):
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, len(X))
            X_batch = X[start_idx:end_idx]
            y_batch = y[start_idx:end_idx]
            
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * (end_idx - start_idx)
        
        epoch_loss /= len(X)
        loss_history.append(epoch_loss)
    
    return loss_history


def train_model_coherence(
    model,
    X,
    y,
    epochs=150,
    lr=0.005,
    batch_size=None,
    lambda_coherence=0.01,
    use_ablation_lambda=True,
    use_ablation_harmonic=True,
    warmup_epochs=10,
    d_threshold=0.25,
):
    """CoherenceNet treniņš ar theta modulāciju"""
    if batch_size is None:
        batch_size = len(X)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    cdm = CoherenceDynamicsModule(psi_base=1.0, lambda_coherence=lambda_coherence if use_ablation_lambda else 0.0)
    harmonic_opt = HarmonicOptimizer(optimizer, base_lr=lr)
    
    loss_history = []
    theta_history = []
    num_batches = (len(X) + batch_size - 1) // batch_size
    
    for epoch in range(epochs):
        epoch_loss = 0.0
        for batch_idx in range(num_batches):
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, len(X))
            X_batch = X[start_idx:end_idx]
            y_batch = y[start_idx:end_idx]
            
            optimizer.zero_grad()
            outputs, activations = model(X_batch, return_activations=True)
            loss_task = criterion(outputs, y_batch)
            
            loss_task.backward(retain_graph=True)
            theta_full, c_t, r_t, d_t, base_theta_tensor = cdm(activations, model, epoch)
            
            # Aktīvā dziedināšana ar warmup + sliekšņa filtru.
            # Tas neļauj koherences terminam dominēt agrīnā "haosa" fāzē.
            if use_ablation_lambda and use_ablation_harmonic:
                warmup_scale = min(1.0, (epoch + 1) / max(1, warmup_epochs))
                current_lambda = cdm.lambda_coherence * warmup_scale

                # Normalizēts koherences signāls, lai izvairītos no pārāk skaļa impulsa.
                base_theta_norm = torch.log1p(torch.clamp(base_theta_tensor, min=0.0))

                # Aktivizē koherenci tikai pie paaugstināta fragmentācijas līmeņa.
                chaos_gate = max(0.0, d_t - d_threshold) / max(1e-6, 1.0 - d_threshold)
                loss_coherence = -current_lambda * chaos_gate * base_theta_norm
                loss_total = loss_task + loss_coherence
            elif use_ablation_lambda:
                loss_total = loss_task
            else:
                loss_total = loss_task
            
            optimizer.zero_grad()
            loss_total.backward()
            
            if use_ablation_harmonic:
                harmonic_opt.step_with_coherence(theta_full, cdm.psi_base)
            else:
                optimizer.step()
            
            epoch_loss += loss_task.item() * (end_idx - start_idx)
        
        epoch_loss /= len(X)
        loss_history.append(epoch_loss)
        if use_ablation_harmonic:
            theta_history.append(cdm.ema_theta)
    
    return loss_history, theta_history if use_ablation_harmonic else [None] * epochs


def evaluate_accuracy(model, X, y):
    """Ātrs testa precizitātes novērtējums."""
    model.eval()
    with torch.no_grad():
        logits = model(X)
        preds = torch.argmax(logits, dim=1)
        return float((preds == y).float().mean().item())


# ============================================================
# 3. EKSPERIMENTA PALAIŠANA
# ============================================================

def run_experiment(num_seeds=3, epochs=40, batch_size=256, n_train=3000, n_test=1000):
    """Pilns experiments ar multi-seed validāciju"""
    
    print("=" * 70)
    print("MINIMAL VIABLE PROOF — CoherenceNet vs Standard Adam")
    print("=" * 70)
    print(f"Seeds: {num_seeds}  |  Epochs: {epochs}  |  Batch size: {batch_size}")
    print(f"N_train: {n_train}  |  N_test: {n_test}")
    print()
    
    # Datu ģenerēšana
    X, y = create_synthetic_task(num_samples=n_train + n_test, seed=42)
    X_train, y_train = X[:n_train], y[:n_train]
    X_test, y_test = X[n_train:n_train + n_test], y[n_train:n_train + n_test]
    
    results = {
        "adam": [],
        "coherence": [],
        "coherence_no_lambda": [],
        "coherence_no_harmonic": [],
    }
    test_acc = {
        "adam": [],
        "coherence": [],
        "coherence_no_lambda": [],
        "coherence_no_harmonic": [],
    }
    
    theta_histories = []
    
    for seed in range(num_seeds):
        print(f"▶ Seed {seed + 1}/{num_seeds}")
        
        # Sākuma stāvoklis (visi modeļi identisks)
        reference_net = SimpleNet()
        initial_state = reference_net.state_dict()
        
        # Modelis A: Klasiskais Adam
        model_A = SimpleNet()
        model_A.load_state_dict(initial_state)
        loss_A = train_model_adam(model_A, X_train, y_train, epochs=epochs, lr=0.005, batch_size=batch_size)
        results["adam"].append(loss_A)
        test_acc["adam"].append(evaluate_accuracy(model_A, X_test, y_test))
        
        # Modelis B: CoherenceNet (pilnā versija)
        model_B = SimpleNet()
        model_B.load_state_dict(initial_state)
        loss_B, theta_B = train_model_coherence(
            model_B, X_train, y_train, epochs=epochs, lr=0.005, batch_size=batch_size,
            lambda_coherence=0.01, use_ablation_lambda=True, use_ablation_harmonic=True
        )
        results["coherence"].append(loss_B)
        test_acc["coherence"].append(evaluate_accuracy(model_B, X_test, y_test))
        if theta_B[0] is not None:
            theta_histories.append(theta_B)
        
        # Modelis C: CoherenceNet BEZ lambda dziedināšanas
        model_C = SimpleNet()
        model_C.load_state_dict(initial_state)
        loss_C, _ = train_model_coherence(
            model_C, X_train, y_train, epochs=epochs, lr=0.005, batch_size=batch_size,
            lambda_coherence=0.0, use_ablation_lambda=False, use_ablation_harmonic=True
        )
        results["coherence_no_lambda"].append(loss_C)
        test_acc["coherence_no_lambda"].append(evaluate_accuracy(model_C, X_test, y_test))
        
        # Modelis D: CoherenceNet BEZ harmoniskās LR modulācijas
        model_D = SimpleNet()
        model_D.load_state_dict(initial_state)
        loss_D, _ = train_model_coherence(
            model_D, X_train, y_train, epochs=epochs, lr=0.005, batch_size=batch_size,
            lambda_coherence=0.01, use_ablation_lambda=True, use_ablation_harmonic=False
        )
        results["coherence_no_harmonic"].append(loss_D)
        test_acc["coherence_no_harmonic"].append(evaluate_accuracy(model_D, X_test, y_test))
    
    # ============================================================
    # 4. STATISTIKA UN ANALĪZE
    # ============================================================
    
    print("\n" + "=" * 70)
    print("REZULTĀTI")
    print("=" * 70)
    
    # Vidējie un std rezultāti
    for model_name, losses_list in results.items():
        losses_array = np.array(losses_list)
        final_losses = losses_array[:, -1]
        mean_final = np.mean(final_losses)
        std_final = np.std(final_losses)
        convergence_epoch = np.argmin(losses_array[-1])  # Last seed
        print(f"\n{model_name.upper()}:")
        print(f"  Final Loss  (mean ± std): {mean_final:.6f} ± {std_final:.6f}")
        print(f"  Convergence epoch: {convergence_epoch}")
        print(f"  Test Acc    (mean ± std): {np.mean(test_acc[model_name]):.4f} ± {np.std(test_acc[model_name]):.4f}")
    
    delta_coherence_vs_adam = np.mean(np.array(results["adam"])[:, -1]) - np.mean(np.array(results["coherence"])[:, -1])
    delta_ablation_lambda = np.mean(np.array(results["coherence"])[:, -1]) - np.mean(np.array(results["coherence_no_lambda"])[:, -1])
    delta_ablation_harmonic = np.mean(np.array(results["coherence"])[:, -1]) - np.mean(np.array(results["coherence_no_harmonic"])[:, -1])
    
    print(f"\n{'DELTAS':=^70}")
    print(f"  CoherenceNet advantage: {delta_coherence_vs_adam:+.6f}")
    print(f"  Lambda dziedināšanas efekts: {delta_ablation_lambda:+.6f}")
    print(f"  Harmoniskās LR efekts: {delta_ablation_harmonic:+.6f}")
    
    # ============================================================
    # 5. VIZUALIZĀCIJA
    # ============================================================
    
    output_dir = Path(__file__).parent.parent / "results"
    output_dir.mkdir(exist_ok=True)
    
    fig = plt.figure(figsize=(16, 10))
    
    # Plot 1: Loss konverģences salīdzinājums (mean + std)
    ax1 = fig.add_subplot(2, 3, 1)
    for model_name, losses_list in results.items():
        losses_array = np.array(losses_list)
        mean_loss = np.mean(losses_array, axis=0)
        std_loss = np.std(losses_array, axis=0)
        color = {"adam": "blue", "coherence": "red", "coherence_no_lambda": "orange", "coherence_no_harmonic": "green"}.get(model_name, "gray")
        ax1.plot(mean_loss, label=model_name, color=color, linewidth=2)
        ax1.fill_between(range(len(mean_loss)), mean_loss - std_loss, mean_loss + std_loss, alpha=0.2, color=color)
    
    ax1.set_title("Loss Convergence (Mean ± Std)")
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Final loss salīdzinājums
    ax2 = fig.add_subplot(2, 3, 2)
    model_names = list(results.keys())
    final_means = [np.mean(np.array(results[m])[:, -1]) for m in model_names]
    final_stds = [np.std(np.array(results[m])[:, -1]) for m in model_names]
    colors = ["blue", "red", "orange", "green"]
    ax2.bar(model_names, final_means, yerr=final_stds, capsize=5, color=colors, alpha=0.7)
    ax2.set_title("Final Loss Comparison")
    ax2.set_ylabel("Loss")
    ax2.grid(True, alpha=0.3, axis='y')
    
    # Plot 3: Theta dinamika (labais/vidējais grafiks)
    ax3 = fig.add_subplot(2, 3, 3)
    for theta_hist in theta_histories:
        ax3.plot(theta_hist, alpha=0.5, color='purple')
    if theta_histories:
        mean_theta = np.mean(theta_histories, axis=0)
        ax3.plot(mean_theta, color='purple', linewidth=3, label='Mean Θ(t)')
        ax3.legend()
    ax3.set_title("Harmonic Coherence Field: Θ(t)")
    ax3.set_xlabel("Epochs")
    ax3.set_ylabel("Θ Value")
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Ablation — Lambda dziedināšana
    ax4 = fig.add_subplot(2, 3, 4)
    ax4.plot(np.mean(np.array(results["coherence"]), axis=0), label="Full CoherenceNet", color='red', linewidth=2)
    ax4.plot(np.mean(np.array(results["coherence_no_lambda"]), axis=0), label="No Lambda (Coherence)", color='orange', linewidth=2, linestyle='--')
    ax4.set_title("Ablation: Lambda Dziedināšana")
    ax4.set_xlabel("Epochs")
    ax4.set_ylabel("Loss")
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # Plot 5: Ablation — Harmoniskā LR
    ax5 = fig.add_subplot(2, 3, 5)
    ax5.plot(np.mean(np.array(results["coherence"]), axis=0), label="Full CoherenceNet", color='red', linewidth=2)
    ax5.plot(np.mean(np.array(results["coherence_no_harmonic"]), axis=0), label="No Harmonic LR", color='green', linewidth=2, linestyle='--')
    ax5.set_title("Ablation: Harmoniskā LR Modulācija")
    ax5.set_xlabel("Epochs")
    ax5.set_ylabel("Loss")
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    
    # Plot 6: Deltās
    ax6 = fig.add_subplot(2, 3, 6)
    deltas = [delta_coherence_vs_adam, delta_ablation_lambda, delta_ablation_harmonic]
    delta_names = ["CoherenceNet\nvs Adam", "Lambda\nEffect", "Harmonic LR\nEffect"]
    colors_delta = ["red" if d > 0 else "gray" for d in deltas]
    ax6.bar(delta_names, deltas, color=colors_delta, alpha=0.7)
    ax6.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax6.set_title("Performance Deltas")
    ax6.set_ylabel("Δ Loss Improvement")
    ax6.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    fig_path = output_dir / "exp_minimal_proof_multiseed.png"
    plt.savefig(fig_path, dpi=150, bbox_inches='tight')
    print(f"\n✅ Grafiks saglabāts: {fig_path}")
    plt.close()


if __name__ == "__main__":
    # Fast Proof setup pret timeout: 3 seeds, 40 epochs, batch_size 256
    run_experiment(num_seeds=3, epochs=40, batch_size=256, n_train=3000, n_test=1000)
