"""
Self-Pruning Neural Network for CIFAR-10
=========================================
Implements a feed-forward network with learnable gate parameters that
drive themselves toward zero via L1 regularization, effectively pruning
the network during training.

Components:
  - PrunableLinear: custom linear layer with sigmoid-gated weights
  - PrunableNet: full network using PrunableLinear layers
  - Training loop with sparsity loss
  - Evaluation across multiple lambda values
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")  # headless rendering for environments without display


# ─────────────────────────────────────────────
# Part 1: PrunableLinear Layer
# ─────────────────────────────────────────────

class PrunableLinear(nn.Module):
    """
    A drop-in replacement for nn.Linear that multiplies each weight
    element-wise by a learned gate in [0, 1].

    Architecture
    ────────────
    weight      : shape (out_features, in_features) — standard weight matrix
    bias        : shape (out_features,)              — standard bias
    gate_scores : shape (out_features, in_features) — raw, unbounded scalars
                  that are passed through Sigmoid to get gates ∈ (0, 1).

    Forward pass
    ────────────
      gates         = sigmoid(gate_scores)          ∈ (0, 1)
      pruned_weight = weight * gates                element-wise product
      output        = x @ pruned_weight.T + bias    standard linear op

    Gradients flow through both `weight` and `gate_scores` automatically
    because all operations are differentiable in PyTorch.

    Sparsity intuition
    ──────────────────
    Adding an L1 penalty on `gates` pushes them toward 0. Once a gate
    saturates near 0, sigmoid's gradient also approaches 0, making it
    very hard to un-prune — creating stable, sparse representations.
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # Standard learnable parameters
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias   = nn.Parameter(torch.zeros(out_features))

        # Gate scores: same shape as weight, registered as parameters so
        # the optimizer updates them alongside the regular weights.
        self.gate_scores = nn.Parameter(torch.empty(out_features, in_features))

        self._init_parameters()

    def _init_parameters(self):
        """
        Kaiming uniform for weights (standard for ReLU networks).
        Gate scores initialised near 0 → sigmoid ≈ 0.5, so all gates
        start half-open — neither pruned nor fully active.
        """
        nn.init.kaiming_uniform_(self.weight, a=np.sqrt(5))
        nn.init.zeros_(self.gate_scores)   # sigmoid(0) = 0.5

        # Bias fan-in init (mirrors nn.Linear behaviour)
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
        bound = 1.0 / np.sqrt(fan_in) if fan_in > 0 else 0
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 1. Convert raw gate scores → gates in (0, 1)
        gates = torch.sigmoid(self.gate_scores)

        # 2. Element-wise multiply weights with their corresponding gates
        #    This is the "soft pruning" step.
        pruned_weights = self.weight * gates

        # 3. Standard linear operation: x @ W^T + b
        #    F.linear handles batched input correctly.
        return F.linear(x, pruned_weights, self.bias)

    def get_gates(self) -> torch.Tensor:
        """Return the current gate values (detached from the graph)."""
        return torch.sigmoid(self.gate_scores).detach()

    def sparsity(self, threshold: float = 1e-2) -> float:
        """Fraction of gates currently below `threshold` (i.e., pruned)."""
        gates = self.get_gates()
        return (gates < threshold).float().mean().item()

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}"


# ─────────────────────────────────────────────
# Part 1 (cont.): Network definition
# ─────────────────────────────────────────────

class PrunableNet(nn.Module):
    """
    Feed-forward network for CIFAR-10 (32×32 RGB → 10 classes).

    All linear layers are PrunableLinear so every weight has an
    associated learnable gate.

    Architecture:
      Input  : 3072  (flattened 32×32×3)
      Hidden1: 1024  + BatchNorm + ReLU + Dropout
      Hidden2: 512   + BatchNorm + ReLU + Dropout
      Hidden3: 256   + BatchNorm + ReLU
      Output : 10
    """

    def __init__(self, dropout: float = 0.3):
        super().__init__()

        self.flatten = nn.Flatten()

        # PrunableLinear layers — these carry the gate_scores parameters
        self.fc1 = PrunableLinear(3072, 1024)
        self.fc2 = PrunableLinear(1024, 512)
        self.fc3 = PrunableLinear(512,  256)
        self.fc4 = PrunableLinear(256,  10)

        # Supporting layers (no gate parameters here)
        self.bn1 = nn.BatchNorm1d(1024)
        self.bn2 = nn.BatchNorm1d(512)
        self.bn3 = nn.BatchNorm1d(256)

        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.flatten(x)

        x = self.fc1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.drop(x)

        x = self.fc2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.drop(x)

        x = self.fc3(x)
        x = self.bn3(x)
        x = F.relu(x)

        x = self.fc4(x)   # logits — no activation; use CrossEntropyLoss
        return x

    def prunable_layers(self):
        """Iterate over all PrunableLinear layers in the network."""
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                yield module

    def sparsity_loss(self) -> torch.Tensor:
        """
        L1 norm of ALL gate values across every PrunableLinear layer.

        Why L1 encourages sparsity:
        ──────────────────────────
        The L1 penalty adds a constant gradient of ±λ to each gate,
        regardless of its magnitude. This means even tiny gate values
        still receive a push toward zero — unlike L2 which produces a
        gradient proportional to the value itself and merely shrinks
        weights without zeroing them. Combined with the sigmoid's
        near-zero gradient when gate_scores ≪ 0, the gate stays pinned
        at 0 once it gets close.
        """
        total = torch.tensor(0.0, requires_grad=True)
        for layer in self.prunable_layers():
            gates = torch.sigmoid(layer.gate_scores)
            total = total + gates.sum()
        return total

    def overall_sparsity(self, threshold: float = 1e-2) -> float:
        """Fraction of all gates below `threshold` across the whole network."""
        all_gates = torch.cat([
            layer.get_gates().flatten()
            for layer in self.prunable_layers()
        ])
        return (all_gates < threshold).float().mean().item()

    def total_gates(self) -> int:
        return sum(
            layer.gate_scores.numel()
            for layer in self.prunable_layers()
        )

    def all_gate_values(self) -> np.ndarray:
        """Return all gate values as a flat numpy array (for plotting)."""
        all_gates = torch.cat([
            layer.get_gates().flatten()
            for layer in self.prunable_layers()
        ])
        return all_gates.cpu().numpy()


# ─────────────────────────────────────────────
# Part 3: Data loading
# ─────────────────────────────────────────────

def get_cifar10_loaders(batch_size: int = 128):
    """
    Download CIFAR-10 and return (train_loader, test_loader).
    Normalisation uses the standard CIFAR-10 channel means and stds.
    """
    mean = (0.4914, 0.4822, 0.4465)
    std  = (0.2470, 0.2435, 0.2616)

    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_set = datasets.CIFAR10(root="./data", train=True,
                                 download=True, transform=train_transform)
    test_set  = datasets.CIFAR10(root="./data", train=False,
                                 download=True, transform=test_transform)

    train_loader = DataLoader(train_set, batch_size=batch_size,
                              shuffle=True,  num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_set,  batch_size=256,
                              shuffle=False, num_workers=2, pin_memory=True)
    return train_loader, test_loader


# ─────────────────────────────────────────────
# Part 3: Training loop
# ─────────────────────────────────────────────

def train_one_epoch(
    model: PrunableNet,
    loader: DataLoader,
    optimizer: optim.Optimizer,
    device: torch.device,
    lambda_sparsity: float,
) -> tuple[float, float, float]:
    """
    Run one full pass over the training data.

    Total Loss = CrossEntropyLoss + λ × SparsityLoss

    Returns: (avg_total_loss, avg_cls_loss, avg_sparsity_loss)
    """
    model.train()
    total_loss_sum = cls_loss_sum = sp_loss_sum = 0.0
    n_batches = len(loader)

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()

        # Forward pass
        logits = model(images)

        # Classification loss
        cls_loss = F.cross_entropy(logits, labels)

        # Sparsity regularisation
        sp_loss = model.sparsity_loss()

        # Combined loss
        loss = cls_loss + lambda_sparsity * sp_loss

        # Backward + update
        loss.backward()
        optimizer.step()

        total_loss_sum += loss.item()
        cls_loss_sum   += cls_loss.item()
        sp_loss_sum    += sp_loss.item()

    return (
        total_loss_sum / n_batches,
        cls_loss_sum   / n_batches,
        sp_loss_sum    / n_batches,
    )


@torch.no_grad()
def evaluate(
    model: PrunableNet,
    loader: DataLoader,
    device: torch.device,
) -> tuple[float, float]:
    """
    Evaluate on the given loader.
    Returns: (accuracy_percent, avg_cross_entropy_loss)
    """
    model.eval()
    correct = total = 0
    loss_sum = 0.0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        loss_sum += F.cross_entropy(logits, labels, reduction="sum").item()
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total   += labels.size(0)

    return 100.0 * correct / total, loss_sum / total


def train_and_evaluate(
    lambda_sparsity: float,
    train_loader: DataLoader,
    test_loader:  DataLoader,
    device: torch.device,
    n_epochs: int = 30,
    lr: float = 1e-3,
    verbose: bool = True,
) -> dict:
    """
    Train a PrunableNet with the given λ and return a result dict.
    """
    model = PrunableNet(dropout=0.3).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)

    history = {"total_loss": [], "cls_loss": [], "sp_loss": [], "val_acc": []}

    if verbose:
        print(f"\n{'='*60}")
        print(f"  Training with λ = {lambda_sparsity:.5f}")
        print(f"  Total gates: {model.total_gates():,}")
        print(f"{'='*60}")

    for epoch in range(1, n_epochs + 1):
        t_loss, c_loss, s_loss = train_one_epoch(
            model, train_loader, optimizer, device, lambda_sparsity
        )
        val_acc, _ = evaluate(model, test_loader, device)
        scheduler.step()

        history["total_loss"].append(t_loss)
        history["cls_loss"].append(c_loss)
        history["sp_loss"].append(s_loss)
        history["val_acc"].append(val_acc)

        if verbose and (epoch % 5 == 0 or epoch == 1):
            sparsity = model.overall_sparsity() * 100
            print(
                f"  Epoch {epoch:3d}/{n_epochs}  "
                f"TotalLoss={t_loss:.4f}  "
                f"ClsLoss={c_loss:.4f}  "
                f"SpLoss={s_loss:.2f}  "
                f"ValAcc={val_acc:.2f}%  "
                f"Sparsity={sparsity:.1f}%"
            )

    final_acc, _ = evaluate(model, test_loader, device)
    final_sparsity = model.overall_sparsity() * 100

    if verbose:
        print(f"\n  ✓ Final Test Accuracy : {final_acc:.2f}%")
        print(f"  ✓ Final Sparsity Level: {final_sparsity:.1f}%")

    return {
        "lambda":    lambda_sparsity,
        "model":     model,
        "history":   history,
        "test_acc":  final_acc,
        "sparsity":  final_sparsity,
    }


# ─────────────────────────────────────────────
# Part 3: Plotting utilities
# ─────────────────────────────────────────────

def plot_gate_distribution(model: PrunableNet, lambda_val: float, save_path: str):
    """
    Histogram of all gate values for a trained model.
    A successful run shows a bimodal distribution:
      - large spike near 0 (pruned weights)
      - secondary cluster away from 0 (active weights)
    """
    gates = model.all_gate_values()
    sparsity = (gates < 1e-2).mean() * 100

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(gates, bins=100, color="steelblue", edgecolor="none", alpha=0.85)
    ax.set_xlabel("Gate value", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title(
        f"Gate value distribution  |  λ={lambda_val}  |  Sparsity={sparsity:.1f}%",
        fontsize=13,
    )
    ax.axvline(0.01, color="crimson", linestyle="--", linewidth=1.2,
               label="Prune threshold (0.01)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  → Saved gate distribution plot: {save_path}")


def plot_training_curves(results: list[dict], save_path: str):
    """
    Side-by-side accuracy and sparsity curves for all λ values.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    colors = ["#2196F3", "#FF9800", "#4CAF50", "#E91E63"]
    for i, r in enumerate(results):
        c = colors[i % len(colors)]
        lbl = f"λ={r['lambda']}"
        axes[0].plot(r["history"]["val_acc"],   color=c, label=lbl)
        # Compute per-epoch sparsity from gate_scores is expensive; we skip
        # in-training tracking and just mark the final point.

    axes[0].set_title("Validation Accuracy over Epochs")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Bar chart: final sparsity per λ
    lambdas  = [str(r["lambda"]) for r in results]
    sparsity = [r["sparsity"]    for r in results]
    bars = axes[1].bar(lambdas, sparsity, color=colors[:len(results)], alpha=0.85)
    axes[1].set_title("Final Sparsity Level per λ")
    axes[1].set_xlabel("λ (sparsity weight)")
    axes[1].set_ylabel("Sparsity (%)")
    axes[1].set_ylim(0, 100)
    for bar, val in zip(bars, sparsity):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1,
            f"{val:.1f}%", ha="center", va="bottom", fontsize=10
        )
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  → Saved training curves plot: {save_path}")


def print_results_table(results: list[dict]):
    """Print a formatted summary table."""
    print("\n" + "="*55)
    print(f"{'Lambda':>10}  {'Test Accuracy':>15}  {'Sparsity Level':>15}")
    print("-"*55)
    for r in results:
        print(
            f"{r['lambda']:>10.5f}  "
            f"{r['test_acc']:>14.2f}%  "
            f"{r['sparsity']:>14.1f}%"
        )
    print("="*55)


# ─────────────────────────────────────────────
# Main entry point
# ─────────────────────────────────────────────

def main():
    import os
    os.makedirs("outputs", exist_ok=True)

    # ── Device selection ──────────────────────────────────────────────
    device = torch.device(
        "cuda"  if torch.cuda.is_available() else
        "mps"   if torch.backends.mps.is_available() else
        "cpu"
    )
    print(f"Using device: {device}")

    # ── Data ─────────────────────────────────────────────────────────
    print("\nLoading CIFAR-10 …")
    train_loader, test_loader = get_cifar10_loaders(batch_size=128)
    print(f"  Train batches : {len(train_loader)}")
    print(f"  Test  batches : {len(test_loader)}")

    # ── Experiment: three λ values (low / medium / high) ─────────────
    #   low    → nearly no pruning; model retains accuracy
    #   medium → balanced trade-off
    #   high   → aggressive pruning; potential accuracy drop
    lambda_values = [0.0001, 0.001, 0.01]
    n_epochs      = 30          # increase to 50–60 for better accuracy

    results = []
    for lam in lambda_values:
        result = train_and_evaluate(
            lambda_sparsity=lam,
            train_loader=train_loader,
            test_loader=test_loader,
            device=device,
            n_epochs=n_epochs,
            verbose=True,
        )
        results.append(result)

        # Gate distribution plot for each λ
        plot_gate_distribution(
            result["model"],
            lambda_val=lam,
            save_path=f"outputs/gate_dist_lambda_{lam}.png",
        )

    # ── Summary ──────────────────────────────────────────────────────
    print_results_table(results)

    # Training curves + sparsity bar chart
    plot_training_curves(results, save_path="outputs/training_curves.png")

    # Highlight the "best" model (highest accuracy × sparsity product)
    best = max(results, key=lambda r: r["test_acc"] * r["sparsity"])
    print(f"\nBest balanced model: λ={best['lambda']}  "
          f"Acc={best['test_acc']:.2f}%  Sparsity={best['sparsity']:.1f}%")

    # Detailed gate-distribution plot for best model
    plot_gate_distribution(
        best["model"],
        lambda_val=best["lambda"],
        save_path="outputs/gate_dist_best_model.png",
    )

    print("\nAll outputs saved to ./outputs/")


if __name__ == "__main__":
    main()
