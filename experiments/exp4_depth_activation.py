"""
EXPERIMENT 4: Depth and Activation Function Study - COLAB VERSION
Theoretical Goal: Demonstrate the Vanishing Gradient Problem

Theory:
- Sigmoid activation saturates (outputs near 0 or 1), causing vanishing gradients
- ReLU does not saturate for positive values, maintains gradient flow
- Deeper networks amplify the problem
- Expected: ReLU >> Sigmoid, especially as depth increases

COLAB OPTIMIZATIONS:
- GPU memory clearing between experiments
- Individual CSV result files
- No __file__ dependency
- Uses utils.py functions
"""

import torch
from utils import (
    get_data_path, load_data, normalize_data, get_device,
    save_results_csv, create_default_config, clear_gpu_memory
)
import os
import csv

# ==================== RESULT SAVING ====================
def save_individual_result(model_name, result_dict, save_dir="experiments/logs/results_individual"):
    """Save individual model results to separate CSV file"""
    os.makedirs(save_dir, exist_ok=True)
    # Clean filename
    filename = model_name.lower().replace('-', '_')
    filepath = os.path.join(save_dir, f"exp4_{filename}.csv")

    with open(filepath, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=result_dict.keys())
        writer.writeheader()
        writer.writerow(result_dict)

    print(f"  📄 Individual results saved to: {filepath}")

# ==================== CONFIGURATION ====================
DATA_PATH = get_data_path()
device = get_device()

config = create_default_config()
config['epochs'] = 30
config['early_stopping_patience'] = 10
config['batch_size'] = 32

SAVE_LOG = "experiments/logs/exp4_depth_activation.csv"
os.makedirs("experiments/logs", exist_ok=True)
os.makedirs("experiments/logs/results_individual", exist_ok=True)
os.makedirs("models", exist_ok=True)

print("=" * 60)
print("EXPERIMENT 4: DEPTH & ACTIVATION FUNCTION STUDY")
print("=" * 60)

# ==================== LOAD AND PREPARE DATA ====================
print("\nLoading data...")
X_train, y_train, X_val, y_val, X_test, y_test = load_data(DATA_PATH)
X_train, X_val, X_test = normalize_data(X_train, X_val, X_test)

# Prepare CNN inputs (add channel dimension)
X_train_cnn = X_train.unsqueeze(1)
X_val_cnn = X_val.unsqueeze(1)
X_test_cnn = X_test.unsqueeze(1)

num_classes = 10

print(f"✓ Input shape: {X_train_cnn.shape}")
print(f"✓ Device: {device}")

# ==================== MODEL BUILDER ====================

def build_cnn(depth, activation_fn, dropout=0.3):
    """
    Build a CNN with specified depth and activation function

    Args:
        depth (int): Number of convolutional blocks (2, 4, or 6)
        activation_fn (torch.nn.Module): Activation function class (ReLU or Sigmoid)
        dropout (float): Dropout rate (default 0.3 from Exp3)

    Returns:
        torch.nn.Sequential: CNN model
    """
    layers = []
    in_channels = 1
    out_channels = 32

    # Build conv blocks based on depth
    for i in range(depth):
        layers.extend([
            torch.nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            activation_fn(),
            torch.nn.MaxPool2d(2, 2)
        ])

        in_channels = out_channels
        out_channels = min(out_channels * 2, 256)  # Cap at 256 channels

    # Classifier with dropout (using best config from Exp3)
    layers.extend([
        torch.nn.AdaptiveAvgPool2d((1, 1)),
        torch.nn.Flatten(),
        torch.nn.Dropout(dropout),
        torch.nn.Linear(in_channels, 64),
        activation_fn(),
        torch.nn.Dropout(dropout),
        torch.nn.Linear(64, num_classes)
    ])

    return torch.nn.Sequential(*layers)

def train_and_evaluate_depth(model, model_name):
    """Train model and return results with early stopping"""
    model = model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {total_params:,}")

    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])

    train_losses = []
    val_accs = []
    best_val_acc = 0.0
    best_epoch = 0
    best_model_state = None
    epochs_without_improvement = 0

    num_batches = len(X_train_cnn) // config['batch_size']

    for epoch in range(config['epochs']):
        # Training
        model.train()
        epoch_loss = 0.0

        indices = torch.randperm(len(X_train_cnn))
        X_shuffled = X_train_cnn[indices]
        y_shuffled = y_train[indices]

        for batch_idx in range(num_batches):
            start = batch_idx * config['batch_size']
            end = start + config['batch_size']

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
            val_outputs = model(X_val_cnn.to(device))
            _, predicted = torch.max(val_outputs, dim=1)
            val_acc = 100 * (predicted == y_val.to(device)).sum().item() / len(y_val)
            val_accs.append(val_acc)

        # Track best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_model_state = model.state_dict().copy()
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch+1}/{config['epochs']} - loss={avg_loss:.4f}, val_acc={val_acc:.2f}% (best={best_val_acc:.2f}%)")

        # Early stopping
        if epochs_without_improvement >= config['early_stopping_patience']:
            print(f"Early stopping at epoch {epoch+1}")
            break

    # Load best model
    if best_model_state:
        model.load_state_dict(best_model_state)

    # Test evaluation
    model.eval()
    with torch.no_grad():
        test_outputs = model(X_test_cnn.to(device))
        _, test_pred = torch.max(test_outputs, dim=1)
        test_acc = 100 * (test_pred == y_test.to(device)).sum().item() / len(y_test)

    # Calculate final validation accuracy
    with torch.no_grad():
        final_val_outputs = model(X_val_cnn.to(device))
        _, final_val_pred = torch.max(final_val_outputs, dim=1)
        final_val_acc = 100 * (final_val_pred == y_val.to(device)).sum().item() / len(y_val)

    print(f"\n✓ Results:")
    print(f"  Best val acc:  {best_val_acc:.2f}% (epoch {best_epoch+1})")
    print(f"  Final val acc: {final_val_acc:.2f}%")
    print(f"  Test acc:      {test_acc:.2f}%")
    print(f"  Overfitting gap: {best_val_acc - test_acc:.2f}%")

    return {
        'final_val_acc': final_val_acc,
        'best_val_acc': best_val_acc,
        'test_acc': test_acc,
        'best_epoch': best_epoch + 1,
        'parameters': total_params,
        'overfitting_gap': round(best_val_acc - test_acc, 2)
    }

# ==================== EXPERIMENT SETUP ====================
# Test: 2, 4, 6 layers with both Sigmoid and ReLU
depths = [2, 4, 6]
activations = [
    ("Sigmoid", torch.nn.Sigmoid),
    ("ReLU", torch.nn.ReLU)
]

results = []

# ==================== RUN EXPERIMENTS ====================

for exp_idx, (depth, (act_name, act_fn)) in enumerate(
    [(d, a) for d in depths for a in activations], 1
):
    model_name = f"CNN-{depth}layers-{act_name}"

    print(f"\n{'='*60}")
    print(f"EXPERIMENT {exp_idx}/{len(depths) * len(activations)}: {model_name}")
    print(f"  Depth: {depth} conv blocks")
    print(f"  Activation: {act_name}")
    print(f"{'='*60}")

    # Clear GPU memory before training
    clear_gpu_memory()

    # Build model
    model = build_cnn(depth, act_fn, dropout=0.3)

    # Train and evaluate
    result = train_and_evaluate_depth(model, model_name)

    # Store results
    result_dict = {
        'model': model_name,
        'depth': depth,
        'activation': act_name,
        'parameters': result['parameters'],
        'final_val_acc': result['final_val_acc'],
        'best_val_acc': result['best_val_acc'],
        'test_acc': result['test_acc'],
        'best_epoch': result['best_epoch'],
        'overfitting_gap': result['overfitting_gap']
    }

    results.append(result_dict)

    # Save individual result
    save_individual_result(model_name, result_dict)

    # Save model
    torch.save({
        'model_state_dict': model.state_dict(),
        'metadata': {
            'model': model_name,
            'depth': depth,
            'activation': act_name,
            'test_acc': result['test_acc']
        }
    }, f"models/exp4_{model_name.lower().replace('-', '_')}.pth")

    # CRITICAL: Delete model and clear memory after training
    del model
    clear_gpu_memory()
    print(f"\n✓ {model_name} complete, memory cleared")

# ==================== SAVE ALL RESULTS ====================
save_results_csv(
    results,
    SAVE_LOG,
    fieldnames=['model', 'depth', 'activation', 'parameters', 'final_val_acc', 'best_val_acc', 'test_acc', 'best_epoch', 'overfitting_gap']
)

print(f"\n📊 All results saved to: {SAVE_LOG}")
print(f"📁 Individual results saved to: experiments/logs/results_individual/")

# ==================== ANALYSIS ====================
print("\n" + "=" * 60)
print("EXPERIMENT 4 RESULTS")
print("=" * 60)

print("\nComparison Table:")
print(f"{'Model':<25} {'Depth':<8} {'Activation':<12} {'Test Acc':<12} {'Best Val':<12} {'Gap':<8}")
print("-" * 85)
for r in results:
    print(f"{r['model']:<25} {r['depth']:<8} {r['activation']:<12} {r['test_acc']:>10.2f}% {r['best_val_acc']:>10.2f}% {r['overfitting_gap']:>6.2f}%")

# Analysis by depth
print("\n" + "=" * 60)
print("ANALYSIS BY DEPTH")
print("=" * 60)

for depth in depths:
    print(f"\nDepth = {depth} conv blocks:")
    sigmoid_results = [r for r in results if r['depth'] == depth and r['activation'] == 'Sigmoid']
    relu_results = [r for r in results if r['depth'] == depth and r['activation'] == 'ReLU']

    if sigmoid_results and relu_results:
        sigmoid_acc = sigmoid_results[0]['test_acc']
        relu_acc = relu_results[0]['test_acc']
        difference = relu_acc - sigmoid_acc

        print(f"  Sigmoid: {sigmoid_acc:.2f}%")
        print(f"  ReLU:    {relu_acc:.2f}%")
        print(f"  Difference: {difference:+.2f}%")

        if relu_acc > sigmoid_acc:
            print(f"  → ReLU outperforms Sigmoid by {difference:.2f}%")
        elif difference < -1.0:
            print(f"  → Unexpected: Sigmoid performed better")
        else:
            print(f"  → Similar performance")

# Theoretical interpretation
print("\n" + "=" * 60)
print("THEORETICAL INTERPRETATION")
print("=" * 60)

# Check if ReLU consistently beats Sigmoid
relu_better_count = sum(
    1 for depth in depths
    for sigmoid_r in [r for r in results if r['depth'] == depth and r['activation'] == 'Sigmoid']
    for relu_r in [r for r in results if r['depth'] == depth and r['activation'] == 'ReLU']
    if relu_r['test_acc'] > sigmoid_r['test_acc']
)

if relu_better_count >= len(depths) * 0.67:  # At least 2 out of 3
    print("✓ CONFIRMED: ReLU consistently outperforms Sigmoid")
    print("\nExplanation:")
    print("  - Sigmoid saturates at 0 and 1, causing gradients to vanish")
    print("  - ReLU maintains gradient flow for positive activations")
    print("  - Deeper networks amplify the vanishing gradient problem")
    print("  - ReLU allows effective training of deeper architectures")
else:
    print("⚠ MIXED RESULTS: Sigmoid and ReLU showed comparable performance")
    print("\nPossible reasons:")
    print("  - Network not deep enough to show strong vanishing gradient effect")
    print("  - Learning rate or initialization may favor sigmoid")
    print("  - Dropout regularization may mitigate gradient issues")

# Check depth effect
print("\n" + "=" * 60)
print("DEPTH EFFECT ANALYSIS")
print("=" * 60)

for act_name in ["Sigmoid", "ReLU"]:
    act_results = [r for r in results if r['activation'] == act_name]
    act_results.sort(key=lambda x: x['depth'])

    print(f"\n{act_name} across depths:")
    for r in act_results:
        print(f"  {r['depth']} conv blocks: {r['test_acc']:.2f}% test")

    # Check if accuracy decreases with depth for Sigmoid
    if act_name == "Sigmoid" and len(act_results) >= 2:
        accs = [r['test_acc'] for r in act_results]
        if accs[0] > accs[-1]:
            print(f"  → Performance degraded with depth ({accs[0]:.2f}% → {accs[-1]:.2f}%)")
            print(f"     This suggests vanishing gradient problem!")
        elif accs[-1] > accs[0]:
            print(f"  → Performance improved with depth ({accs[0]:.2f}% → {accs[-1]:.2f}%)")
        else:
            print(f"  → Stable across depths")

# Find best configuration
best_result = max(results, key=lambda x: x['test_acc'])

print("\n" + "=" * 60)
print("RECOMMENDATIONS")
print("=" * 60)
print(f"\nBest configuration:")
print(f"  Model: {best_result['model']}")
print(f"  Depth: {best_result['depth']} conv blocks")
print(f"  Activation: {best_result['activation']}")
print(f"  Test Accuracy: {best_result['test_acc']:.2f}%")
print(f"  Parameters: {best_result['parameters']:,}")

print("\n" + "=" * 60)
print("EXPERIMENT 4 COMPLETE")
print(f"Results saved to: {SAVE_LOG}")
print("=" * 60)
