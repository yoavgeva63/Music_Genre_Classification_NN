"""
EXPERIMENT 1: Architecture Comparison - MLP vs CNN
Theoretical Goal: Prove that CNNs capture spatial patterns better than MLPs

Theory:
- MLPs flatten the input, destroying spatial relationships
- CNNs use filters to preserve and learn local patterns (frequency bands over time)
- Expected: CNN >> MLP in accuracy
"""

import torch
import numpy as np
import os
import csv

# ==================== CONFIGURATION ====================
# Auto-detect if running locally or in Colab
if os.path.exists("../Data/processed"):
    DATA_PATH = "../Data/processed"  # Local
else:
    DATA_PATH = "Data/processed"      # Colab

EPOCHS = 30
LEARNING_RATE = 0.001
BATCH_SIZE = 32
SAVE_LOG = "logs/exp1_architecture.csv"

# Detect GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

os.makedirs("logs", exist_ok=True)

print("=" * 60)
print("EXPERIMENT 1: MLP vs CNN ARCHITECTURE COMPARISON")
print("=" * 60)
print(f"Device: {device}")

# ==================== LOAD DATA ====================
print("\nLoading data...")
X_train = torch.tensor(np.load(os.path.join(DATA_PATH, "train", "spectrograms.npy")), dtype=torch.float32)
y_train = torch.tensor(np.load(os.path.join(DATA_PATH, "train", "labels.npy")), dtype=torch.long)

X_val = torch.tensor(np.load(os.path.join(DATA_PATH, "val", "spectrograms.npy")), dtype=torch.float32)
y_val = torch.tensor(np.load(os.path.join(DATA_PATH, "val", "labels.npy")), dtype=torch.long)

X_test = torch.tensor(np.load(os.path.join(DATA_PATH, "test", "spectrograms.npy")), dtype=torch.float32)
y_test = torch.tensor(np.load(os.path.join(DATA_PATH, "test", "labels.npy")), dtype=torch.long)

print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

# Get dimensions
n_train, height, width = X_train.shape
num_classes = 10

# Normalize
mean = X_train.mean()
std = X_train.std()
X_train = (X_train - mean) / std
X_val = (X_val - mean) / std
X_test = (X_test - mean) / std

# ==================== TRAINING HELPER FUNCTION ====================
def train_and_evaluate(model, model_name, X_train_input, X_val_input, X_test_input):
    """Train model and return metrics"""
    # Move model to device (GPU or CPU)
    model = model.to(device)

    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    print(f"\n{'='*60}")
    print(f"Training: {model_name}")
    print(f"{'='*60}")

    num_batches = len(X_train_input) // BATCH_SIZE
    train_losses = []
    val_accs = []

    for epoch in range(EPOCHS):
        # Training
        model.train()
        epoch_loss = 0.0

        indices = torch.randperm(len(X_train_input))
        X_shuffled = X_train_input[indices]
        y_shuffled = y_train[indices]

        for batch_idx in range(num_batches):
            start = batch_idx * BATCH_SIZE
            end = start + BATCH_SIZE

            # Move batch to device
            X_batch = X_shuffled[start:end].to(device)
            y_batch = y_shuffled[start:end].to(device)

            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = loss_fn(outputs, y_batch)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        avg_loss = epoch_loss / num_batches
        train_losses.append(avg_loss)

        # Validation
        model.eval()
        with torch.no_grad():
            # Move validation data to device
            val_outputs = model(X_val_input.to(device))
            _, predicted = torch.max(val_outputs, dim=1)
            val_acc = 100 * (predicted == y_val.to(device)).sum().item() / len(y_val)
            val_accs.append(val_acc)

        print(f"Epoch {epoch+1}/{EPOCHS} - loss={avg_loss:.4f}, val_acc={val_acc:.2f}%")

    # Test
    model.eval()
    with torch.no_grad():
        # Move test data to device
        test_outputs = model(X_test_input.to(device))
        _, test_pred = torch.max(test_outputs, dim=1)
        test_acc = 100 * (test_pred == y_test.to(device)).sum().item() / len(y_test)

    final_val_acc = val_accs[-1]
    best_val_acc = max(val_accs)

    print(f"\nResults:")
    print(f"  Final val acc: {final_val_acc:.2f}%")
    print(f"  Best val acc:  {best_val_acc:.2f}%")
    print(f"  Test acc:      {test_acc:.2f}%")

    return {
        'final_val_acc': final_val_acc,
        'best_val_acc': best_val_acc,
        'test_acc': test_acc,
        'train_losses': train_losses,
        'val_accs': val_accs
    }

# ==================== PREPARE INPUTS ====================
# CNN: Add channel dimension
X_train_cnn = X_train.unsqueeze(1)  # N x H x W -> N x 1 x H x W
X_val_cnn = X_val.unsqueeze(1)
X_test_cnn = X_test.unsqueeze(1)

# MLP: Flatten
X_train_mlp = X_train.view(X_train.shape[0], -1)  # N x H x W -> N x (H*W)
X_val_mlp = X_val.view(X_val.shape[0], -1)
X_test_mlp = X_test.view(X_test.shape[0], -1)

print(f"\nInput shapes:")
print(f"  CNN: {X_train_cnn.shape}")
print(f"  MLP: {X_train_mlp.shape}")

# ==================== MODEL 1: MLP ====================
print("\n" + "=" * 60)
print("BUILDING MLP (BASELINE)")
print("=" * 60)

mlp = torch.nn.Sequential(
    torch.nn.Flatten(),                    # Already flat: H*W
    torch.nn.Linear(height * width, 512),  # H*W -> 512
    torch.nn.ReLU(),                       # 512
    torch.nn.Linear(512, 256),             # 512 -> 256
    torch.nn.ReLU(),                       # 256
    torch.nn.Linear(256, 128),             # 256 -> 128
    torch.nn.ReLU(),                       # 128
    torch.nn.Linear(128, num_classes)      # 128 -> 10
)

print(mlp)

# Train MLP
mlp_results = train_and_evaluate(mlp, "MLP (Multi-Layer Perceptron)",
                                  X_train_mlp, X_val_mlp, X_test_mlp)

# ==================== MODEL 2: CNN ====================
print("\n" + "=" * 60)
print("BUILDING CNN")
print("=" * 60)

cnn = torch.nn.Sequential(
    # Input: 1 x 128 x W
    torch.nn.Conv2d(1, 32, kernel_size=3, padding=1),  # 32 x 128 x W
    torch.nn.ReLU(),                                   # 32 x 128 x W
    torch.nn.MaxPool2d(2, 2),                          # 32 x 64 x W/2

    torch.nn.Conv2d(32, 64, kernel_size=3, padding=1), # 64 x 64 x W/2
    torch.nn.ReLU(),                                   # 64 x 64 x W/2
    torch.nn.MaxPool2d(2, 2),                          # 64 x 32 x W/4

    torch.nn.Conv2d(64, 128, kernel_size=3, padding=1),# 128 x 32 x W/4
    torch.nn.ReLU(),                                   # 128 x 32 x W/4
    torch.nn.MaxPool2d(2, 2),                          # 128 x 16 x W/8

    torch.nn.AdaptiveAvgPool2d((1, 1)),                # 128 x 1 x 1
    torch.nn.Flatten(),                                # 128
    torch.nn.Linear(128, 64),                          # 128 -> 64
    torch.nn.ReLU(),                                   # 64
    torch.nn.Linear(64, num_classes)                   # 64 -> 10
)

print(cnn)

# Train CNN
cnn_results = train_and_evaluate(cnn, "CNN (Convolutional Neural Network)",
                                  X_train_cnn, X_val_cnn, X_test_cnn)

# ==================== SAVE RESULTS TO CSV ====================
print(f"\nSaving results to {SAVE_LOG}...")

results = [
    {
        'model': 'MLP',
        'architecture': 'Multi-Layer Perceptron (Flatten + Dense)',
        'final_val_acc': mlp_results['final_val_acc'],
        'best_val_acc': mlp_results['best_val_acc'],
        'test_acc': mlp_results['test_acc']
    },
    {
        'model': 'CNN',
        'architecture': 'Convolutional Neural Network (Conv2D + Pool)',
        'final_val_acc': cnn_results['final_val_acc'],
        'best_val_acc': cnn_results['best_val_acc'],
        'test_acc': cnn_results['test_acc']
    }
]

with open(SAVE_LOG, 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=['model', 'architecture', 'final_val_acc', 'best_val_acc', 'test_acc'])
    writer.writeheader()
    writer.writerows(results)

# ==================== RESULTS COMPARISON ====================
print("\n" + "=" * 60)
print("EXPERIMENT 1 RESULTS")
print("=" * 60)

print("\nComparison Table:")
print(f"{'Model':<10} {'Final Val Acc':<15} {'Best Val Acc':<15} {'Test Acc':<12}")
print("-" * 55)
for r in results:
    print(f"{r['model']:<10} {r['final_val_acc']:>13.2f}% {r['best_val_acc']:>13.2f}% {r['test_acc']:>10.2f}%")

# Calculate improvements
val_improvement = cnn_results['final_val_acc'] - mlp_results['final_val_acc']
test_improvement = cnn_results['test_acc'] - mlp_results['test_acc']

print(f"\nImprovement (CNN over MLP):")
print(f"  Validation: {val_improvement:+.2f}%")
print(f"  Test:       {test_improvement:+.2f}%")

# ==================== THEORETICAL INTERPRETATION ====================
print("\n" + "=" * 60)
print("THEORETICAL INTERPRETATION")
print("=" * 60)

if cnn_results['test_acc'] > mlp_results['test_acc']:
    print(f"✓ CONFIRMED: CNN outperforms MLP")
    print(f"\nTest Accuracy:")
    print(f"  MLP: {mlp_results['test_acc']:.2f}%")
    print(f"  CNN: {cnn_results['test_acc']:.2f}%")
    print(f"  Improvement: {test_improvement:.2f}%")

    print(f"\nExplanation:")
    print(f"  - MLPs flatten spectrograms, destroying spatial structure")
    print(f"  - Adjacent frequencies and time frames are treated independently")
    print(f"  - CNNs preserve the 2D structure (frequency x time)")
    print(f"  - Convolutional filters learn local patterns (e.g., harmonic structures)")
    print(f"  - This validates SPATIAL INVARIANCE theory in audio processing")

    if test_improvement >= 10:
        print(f"\n  → Strong evidence: {test_improvement:.1f}% improvement demonstrates")
        print(f"     that spatial patterns are CRITICAL for music classification")
    elif test_improvement >= 5:
        print(f"\n  → Moderate evidence: {test_improvement:.1f}% improvement shows")
        print(f"     spatial structure provides meaningful advantages")
    else:
        print(f"\n  → Weak evidence: {test_improvement:.1f}% improvement suggests")
        print(f"     spatial structure provides some benefits")

else:
    print(f"✗ UNEXPECTED: MLP matched or exceeded CNN")
    print(f"\nTest Accuracy:")
    print(f"  MLP: {mlp_results['test_acc']:.2f}%")
    print(f"  CNN: {cnn_results['test_acc']:.2f}%")

    print(f"\nPossible explanations:")
    print(f"  - Genre classification may rely more on global statistics than local patterns")
    print(f"  - MLP may have sufficient capacity to memorize spectral signatures")
    print(f"  - CNN may need deeper architecture or more training")
    print(f"  - This suggests spatial invariance is less critical for this specific task")

print("\n" + "=" * 60)
print("EXPERIMENT 1 COMPLETE")
print(f"Results saved to: {SAVE_LOG}")
print("=" * 60)
