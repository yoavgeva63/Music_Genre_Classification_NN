"""
EXPERIMENT 3: Regularization Study - COLAB VERSION
Theoretical Goal: Demonstrate how regularization prevents overfitting

Theory:
- High-capacity models can memorize training data (overfitting)
- Dropout randomly drops neurons, forcing redundancy and robustness
- L2 regularization (weight decay) penalizes large weights, encouraging simplicity
- Expected: Regularized models generalize better (higher val acc, smaller train-val gap)

This experiment uses the BEST CNN architecture from Experiment 2 and tests:
- No regularization (baseline)
- Dropout rates: 0.3, 0.5
- L2 regularization (weight decay)
- Combined dropout + L2

COLAB OPTIMIZATIONS:
- GPU memory clearing between experiments
- Individual CSV result files
- No __file__ dependency
"""

import torch
from utils import (
    get_data_path, load_data, normalize_data, get_device,
    save_results_csv, create_default_config, clear_gpu_memory
)
import os
import csv

# ==================== RESULT SAVING ====================
def save_individual_result(exp_name, result_dict, save_dir="experiments/logs/results_individual"):
    """Save individual experiment results to separate CSV file"""
    os.makedirs(save_dir, exist_ok=True)
    # Clean filename
    filename = exp_name.lower().replace(' ', '_').replace('+', 'plus').replace('(', '').replace(')', '').replace('.', '')
    filepath = os.path.join(save_dir, f"exp3_{filename}.csv")

    with open(filepath, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=result_dict.keys())
        writer.writeheader()
        writer.writerow(result_dict)

    print(f"  📄 Individual results saved to: {filepath}")

# ==================== CONFIGURATION ====================
DATA_PATH = get_data_path()
device = get_device()

config = create_default_config()
config['epochs'] = 40  # More epochs to see overfitting
config['early_stopping_patience'] = 12
config['batch_size'] = 32

SAVE_LOG = "experiments/logs/exp3_regularization.csv"
os.makedirs("experiments/logs", exist_ok=True)
os.makedirs("experiments/logs/results_individual", exist_ok=True)
os.makedirs("models", exist_ok=True)

print("=" * 60)
print("EXPERIMENT 3: REGULARIZATION STUDY")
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

def build_cnn_with_dropout(filters, hidden_size, dropout_rate=0.0):
    """
    Build CNN with optional dropout regularization

    Args:
        filters (list): Filter progression, e.g., [32, 64, 128]
        hidden_size (int): Hidden layer size before output
        dropout_rate (float): Dropout probability (0.0 = no dropout)

    Returns:
        torch.nn.Sequential: CNN with dropout
    """
    layers = []

    # Convolutional blocks
    in_channels = 1
    for out_channels in filters:
        layers.extend([
            torch.nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(2, 2)
        ])
        in_channels = out_channels

    # Classifier with dropout
    layers.extend([
        torch.nn.AdaptiveAvgPool2d((1, 1)),
        torch.nn.Flatten(),
        torch.nn.Dropout(dropout_rate),  # Dropout after pooling
        torch.nn.Linear(filters[-1], hidden_size),
        torch.nn.ReLU(),
        torch.nn.Dropout(dropout_rate),  # Dropout after first FC
        torch.nn.Linear(hidden_size, num_classes)
    ])

    return torch.nn.Sequential(*layers)

# ==================== EXPERIMENT CONFIGURATIONS ====================

# UPDATE THESE based on best result from Experiment 2!
# If CNN-Medium was best: [32, 64, 128] with hidden=64
# If CNN-Small was best: [16, 32, 64] with hidden=32
BEST_FILTERS = [32, 64, 128]  # ← UPDATE THIS from Exp2 results
BEST_HIDDEN = 64              # ← UPDATE THIS from Exp2 results

print(f"\nUsing best architecture from Exp2:")
print(f"  Filters: {BEST_FILTERS}")
print(f"  Hidden size: {BEST_HIDDEN}")

experiments = [
    # (name, dropout_rate, weight_decay)
    ("No Regularization", 0.0, 0.0),
    ("Dropout 0.3", 0.3, 0.0),
    ("Dropout 0.5", 0.5, 0.0),
    ("L2 Only (1e-4)", 0.0, 1e-4),
    ("Dropout 0.3 + L2", 0.3, 1e-4),
    ("Dropout 0.5 + L2", 0.5, 1e-4),
]

results = []

# ==================== RUN EXPERIMENTS ====================

for exp_idx, (exp_name, dropout, weight_decay) in enumerate(experiments, 1):
    print(f"\n{'='*60}")
    print(f"EXPERIMENT {exp_idx}/{len(experiments)}: {exp_name}")
    print(f"  Dropout: {dropout}")
    print(f"  Weight Decay: {weight_decay}")
    print(f"{'='*60}")

    # Clear GPU memory before training
    clear_gpu_memory()

    # Build model
    model = build_cnn_with_dropout(BEST_FILTERS, BEST_HIDDEN, dropout_rate=dropout)
    model = model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {total_params:,}")

    # Setup training
    loss_fn = torch.nn.CrossEntropyLoss()

    if weight_decay > 0:
        optimizer = torch.optim.Adam(model.parameters(),
                                    lr=config['learning_rate'],
                                    weight_decay=weight_decay)
    else:
        optimizer = torch.optim.Adam(model.parameters(),
                                    lr=config['learning_rate'])

    # Training loop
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

    # Calculate final validation accuracy (at last epoch)
    with torch.no_grad():
        final_val_outputs = model(X_val_cnn.to(device))
        _, final_val_pred = torch.max(final_val_outputs, dim=1)
        final_val_acc = 100 * (final_val_pred == y_val.to(device)).sum().item() / len(y_val)

    print(f"\n✓ Results:")
    print(f"  Best val acc:  {best_val_acc:.2f}% (epoch {best_epoch+1})")
    print(f"  Final val acc: {final_val_acc:.2f}%")
    print(f"  Test acc:      {test_acc:.2f}%")
    print(f"  Overfitting gap: {best_val_acc - test_acc:.2f}%")

    # Save model
    torch.save({
        'model_state_dict': model.state_dict(),
        'metadata': {
            'experiment': exp_name,
            'dropout': dropout,
            'weight_decay': weight_decay,
            'best_val_acc': best_val_acc,
            'test_acc': test_acc,
            'best_epoch': best_epoch + 1
        }
    }, f"models/exp3_{exp_name.lower().replace(' ', '_').replace('+', 'plus').replace('(', '').replace(')', '').replace('.', '')}.pth")

    # Save results
    result_dict = {
        'model': exp_name,
        'dropout': dropout,
        'weight_decay': weight_decay,
        'parameters': total_params,
        'final_val_acc': final_val_acc,
        'best_val_acc': best_val_acc,
        'test_acc': test_acc,
        'best_epoch': best_epoch + 1,
        'overfitting_gap': round(best_val_acc - test_acc, 2)
    }

    results.append(result_dict)

    # Save individual result
    save_individual_result(exp_name, result_dict)

    # CRITICAL: Delete model and clear memory after training
    del model
    del optimizer
    del best_model_state
    clear_gpu_memory()
    print(f"\n✓ {exp_name} complete, memory cleared")

# ==================== SAVE ALL RESULTS ====================
save_results_csv(
    results,
    SAVE_LOG,
    fieldnames=['model', 'dropout', 'weight_decay', 'parameters', 'final_val_acc', 'best_val_acc', 'test_acc', 'best_epoch', 'overfitting_gap']
)

print(f"\n📊 All results saved to: {SAVE_LOG}")
print(f"📁 Individual results saved to: experiments/logs/results_individual/")

# ==================== ANALYSIS ====================
print("\n" + "=" * 60)
print("EXPERIMENT 3 RESULTS")
print("=" * 60)

print("\nComparison Table:")
print(f"{'Model':<25} {'Dropout':<10} {'L2':<12} {'Best Val':<12} {'Test Acc':<12} {'Gap':<8}")
print("-" * 85)
for r in results:
    l2_str = f"{r['weight_decay']:.0e}" if r['weight_decay'] > 0 else "None"
    print(f"{r['model']:<25} {r['dropout']:<10.1f} {l2_str:<12} {r['best_val_acc']:>10.2f}% {r['test_acc']:>10.2f}% {r['overfitting_gap']:>6.2f}%")

# Find best regularization
best_result = max(results, key=lambda x: x['test_acc'])
baseline = results[0]

print("\n" + "=" * 60)
print("REGULARIZATION EFFECTIVENESS")
print("=" * 60)

print(f"\nBaseline (No Regularization):")
print(f"  Test Accuracy: {baseline['test_acc']:.2f}%")
print(f"  Overfitting Gap: {baseline['overfitting_gap']:.2f}%")

print(f"\nBest Regularization: {best_result['model']}")
print(f"  Test Accuracy: {best_result['test_acc']:.2f}%")
print(f"  Overfitting Gap: {best_result['overfitting_gap']:.2f}%")
print(f"  Improvement: {best_result['test_acc'] - baseline['test_acc']:+.2f}%")

# Analyze each regularization type
print("\n" + "=" * 60)
print("REGULARIZATION TYPE ANALYSIS")
print("=" * 60)

dropout_only = [r for r in results if r['dropout'] > 0 and r['weight_decay'] == 0]
l2_only = [r for r in results if r['dropout'] == 0 and r['weight_decay'] > 0]
combined = [r for r in results if r['dropout'] > 0 and r['weight_decay'] > 0]

if dropout_only:
    best_dropout = max(dropout_only, key=lambda x: x['test_acc'])
    print(f"\nBest Dropout Only: {best_dropout['model']}")
    print(f"  Test Acc: {best_dropout['test_acc']:.2f}%")
    print(f"  Improvement over baseline: {best_dropout['test_acc'] - baseline['test_acc']:+.2f}%")

if l2_only:
    best_l2 = max(l2_only, key=lambda x: x['test_acc'])
    print(f"\nBest L2 Only: {best_l2['model']}")
    print(f"  Test Acc: {best_l2['test_acc']:.2f}%")
    print(f"  Improvement over baseline: {best_l2['test_acc'] - baseline['test_acc']:+.2f}%")

if combined:
    best_combined = max(combined, key=lambda x: x['test_acc'])
    print(f"\nBest Combined: {best_combined['model']}")
    print(f"  Test Acc: {best_combined['test_acc']:.2f}%")
    print(f"  Improvement over baseline: {best_combined['test_acc'] - baseline['test_acc']:+.2f}%")

# ==================== THEORETICAL INTERPRETATION ====================
print("\n" + "=" * 60)
print("THEORETICAL INTERPRETATION")
print("=" * 60)

if best_result['test_acc'] > baseline['test_acc']:
    print("\n✓ CONFIRMED: Regularization improves generalization")
    print("\nExplanation:")
    print("  - Dropout forces neurons to learn robust, independent features")
    print("  - L2 regularization (weight decay) prevents extreme weight values")
    print("  - Combined regularization can provide complementary benefits")
    print("  - Prevents overfitting to training data patterns")

    improvement = best_result['test_acc'] - baseline['test_acc']
    if improvement >= 3:
        print(f"\n  → Strong effect: {improvement:.2f}% improvement")
        print("     Baseline model was significantly overfitting")
    elif improvement >= 1:
        print(f"\n  → Moderate effect: {improvement:.2f}% improvement")
        print("     Regularization provides meaningful benefit")
    else:
        print(f"\n  → Weak effect: {improvement:.2f}% improvement")
        print("     Model was not heavily overfitting")
else:
    print("\n⚠ UNEXPECTED: Regularization did not improve test accuracy")
    print("\nPossible explanations:")
    print("  - Baseline model already generalizes well (not overfitting)")
    print("  - Regularization may be too strong, causing underfitting")
    print("  - Network capacity may be too small to benefit from regularization")

print("\n" + "=" * 60)
print("RECOMMENDATIONS")
print("=" * 60)
print(f"\nBest configuration for final model:")
print(f"  Architecture: CNN {BEST_FILTERS}")
print(f"  Hidden size: {BEST_HIDDEN}")
print(f"  Dropout: {best_result['dropout']}")
print(f"  Weight Decay: {best_result['weight_decay']}")
print(f"  Expected Test Accuracy: ~{best_result['test_acc']:.1f}%")

print("\n" + "=" * 60)
print("EXPERIMENT 3 COMPLETE")
print(f"Results saved to: {SAVE_LOG}")
print("=" * 60)
