"""
EXPERIMENT 5: Data Augmentation - COLAB VERSION
Theoretical Goal: Demonstrate that data diversity improves generalization

Theory:
- Augmentation creates synthetic variations of training data
- Forces model to learn invariant features (robust to transformations)
- Effectively increases training set size without collecting more data
- Expected: Augmented models generalize better (higher test accuracy)

Augmentation Techniques:
1. Time Stretching: Speed up/slow down (±10%)
2. Pitch Shifting: Shift pitch (±2 semitones)
3. Time Masking: Randomly mask time frames (SpecAugment)
4. Frequency Masking: Randomly mask frequency bands (SpecAugment)

COLAB OPTIMIZATIONS:
- GPU memory clearing between experiments
- Individual CSV result files
- No __file__ dependency
- Uses utils.py functions
"""

import os
import sys

# Fix for Colab directory issue
try:
    # Try to change to the correct directory if not already there
    if 'music_clasification_model' in os.listdir('/gdrive/MyDrive'):
        os.chdir('/gdrive/MyDrive/music_clasification_model')
except:
    pass  # Local environment or already in correct directory

import torch
import numpy as np
from utils import (
    get_data_path, load_data, normalize_data, get_device,
    save_results_csv, create_default_config, clear_gpu_memory
)
import os
import csv

# ==================== AUGMENTATION FUNCTIONS ====================

def time_stretch_spec(spec, rate_range=(0.9, 1.1)):
    """
    Time stretch by resampling along time dimension

    Args:
        spec: Spectrogram tensor (batch, channels, freq, time)
        rate_range: Tuple of (min_rate, max_rate)

    Returns:
        Stretched spectrogram (same shape as input)
    """
    rate = np.random.uniform(rate_range[0], rate_range[1])

    if rate == 1.0:
        return spec

    # Use interpolation to stretch/compress time dimension
    original_time = spec.shape[-1]
    new_time = int(original_time * rate)

    # Interpolate
    stretched = torch.nn.functional.interpolate(
        spec,
        size=(spec.shape[-2], new_time),
        mode='bilinear',
        align_corners=False
    )

    # Crop or pad to original size
    if new_time > original_time:
        # Crop
        start = (new_time - original_time) // 2
        stretched = stretched[:, :, :, start:start+original_time]
    elif new_time < original_time:
        # Pad
        pad_total = original_time - new_time
        pad_left = pad_total // 2
        pad_right = pad_total - pad_left
        stretched = torch.nn.functional.pad(stretched, (pad_left, pad_right, 0, 0))

    return stretched

def pitch_shift_spec(spec, shift_range=(-2, 2)):
    """
    Pitch shift by rolling frequency dimension

    Args:
        spec: Spectrogram tensor (batch, channels, freq, time)
        shift_range: Tuple of (min_shift, max_shift) in bins

    Returns:
        Pitch-shifted spectrogram
    """
    shift = np.random.randint(shift_range[0], shift_range[1] + 1)

    if shift == 0:
        return spec

    # Roll along frequency dimension
    return torch.roll(spec, shifts=shift, dims=-2)

def time_mask(spec, max_mask_time=20, num_masks=1):
    """
    SpecAugment: Mask random time frames

    Args:
        spec: Spectrogram tensor (batch, channels, freq, time)
        max_mask_time: Maximum width of time mask
        num_masks: Number of masks to apply

    Returns:
        Time-masked spectrogram
    """
    spec = spec.clone()
    time_dim = spec.shape[-1]

    for _ in range(num_masks):
        mask_width = np.random.randint(1, max_mask_time)
        mask_start = np.random.randint(0, max(1, time_dim - mask_width))
        spec[:, :, :, mask_start:mask_start+mask_width] = 0

    return spec

def freq_mask(spec, max_mask_freq=10, num_masks=1):
    """
    SpecAugment: Mask random frequency bands

    Args:
        spec: Spectrogram tensor (batch, channels, freq, time)
        max_mask_freq: Maximum width of frequency mask
        num_masks: Number of masks to apply

    Returns:
        Frequency-masked spectrogram
    """
    spec = spec.clone()
    freq_dim = spec.shape[-2]

    for _ in range(num_masks):
        mask_width = np.random.randint(1, max_mask_freq)
        mask_start = np.random.randint(0, max(1, freq_dim - mask_width))
        spec[:, :, mask_start:mask_start+mask_width, :] = 0

    return spec

def augment_batch(X_batch, augmentation_config):
    """
    Apply augmentations to a batch

    Args:
        X_batch: Batch of spectrograms (batch, channels, freq, time)
        augmentation_config: Dict specifying which augmentations to apply

    Returns:
        Augmented batch
    """
    if augmentation_config.get('time_stretch', False):
        X_batch = time_stretch_spec(X_batch, rate_range=(0.9, 1.1))

    if augmentation_config.get('pitch_shift', False):
        X_batch = pitch_shift_spec(X_batch, shift_range=(-2, 2))

    if augmentation_config.get('time_mask', False):
        X_batch = time_mask(X_batch, max_mask_time=20, num_masks=1)

    if augmentation_config.get('freq_mask', False):
        X_batch = freq_mask(X_batch, max_mask_freq=10, num_masks=1)

    return X_batch

# ==================== RESULT SAVING ====================
def save_individual_result(exp_name, result_dict, save_dir="experiments/logs/results_individual"):
    """Save individual experiment results to separate CSV file"""
    os.makedirs(save_dir, exist_ok=True)
    filename = exp_name.lower().replace(' ', '_').replace('+', 'plus').replace('(', '').replace(')', '').replace('.', '')
    filepath = os.path.join(save_dir, f"exp5_{filename}.csv")

    with open(filepath, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=result_dict.keys())
        writer.writeheader()
        writer.writerow(result_dict)

    print(f"  📄 Individual results saved to: {filepath}")

# ==================== CONFIGURATION ====================
DATA_PATH = get_data_path()
device = get_device()

config = create_default_config()
config['epochs'] = 50  # More data = more epochs needed
config['early_stopping_patience'] = 15  # Longer patience
config['batch_size'] = 32

SAVE_LOG = "experiments/logs/exp5_data_augmentation.csv"
os.makedirs("experiments/logs", exist_ok=True)
os.makedirs("experiments/logs/results_individual", exist_ok=True)
os.makedirs("models", exist_ok=True)

print("=" * 60)
print("EXPERIMENT 5: DATA AUGMENTATION")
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

def build_cnn_with_dropout(filters, hidden_size, dropout_rate=0.3):
    """Build CNN with dropout (best config from Exp3)"""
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
        torch.nn.Dropout(dropout_rate),
        torch.nn.Linear(filters[-1], hidden_size),
        torch.nn.ReLU(),
        torch.nn.Dropout(dropout_rate),
        torch.nn.Linear(hidden_size, num_classes)
    ])

    return torch.nn.Sequential(*layers)

# ==================== EXPERIMENT CONFIGURATIONS ====================

# Use best architecture from Exp3
BEST_FILTERS = [32, 64, 128]
BEST_HIDDEN = 64
DROPOUT = 0.3

print(f"\nUsing best architecture from Exp3:")
print(f"  Filters: {BEST_FILTERS}")
print(f"  Hidden size: {BEST_HIDDEN}")
print(f"  Dropout: {DROPOUT}")

experiments = [
    # (name, augmentation_config)
    ("No Augmentation", {}),
    ("Time Stretch", {'time_stretch': True}),
    ("Pitch Shift", {'pitch_shift': True}),
    ("SpecAugment", {'time_mask': True, 'freq_mask': True}),
    ("Combined Moderate", {'time_stretch': True, 'pitch_shift': True, 'time_mask': True, 'freq_mask': True}),
]

results = []

# ==================== TRAINING FUNCTION ====================

def train_with_augmentation(model, model_name, augmentation_config):
    """Train model with data augmentation"""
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

            # Apply augmentation (only if augmentation_config is not empty)
            if augmentation_config:
                X_batch = augment_batch(X_batch, augmentation_config)

            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = loss_fn(outputs, y_batch)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        avg_loss = epoch_loss / num_batches
        train_losses.append(avg_loss)

        # Validation (NO augmentation)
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

    # Test evaluation (NO augmentation)
    model.eval()
    with torch.no_grad():
        test_outputs = model(X_test_cnn.to(device))
        _, test_pred = torch.max(test_outputs, dim=1)
        test_acc = 100 * (test_pred == y_test.to(device)).sum().item() / len(y_test)

    # Final validation accuracy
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

# ==================== RUN EXPERIMENTS ====================

for exp_idx, (exp_name, aug_config) in enumerate(experiments, 1):
    print(f"\n{'='*60}")
    print(f"EXPERIMENT {exp_idx}/{len(experiments)}: {exp_name}")
    print(f"  Augmentations: {list(aug_config.keys()) if aug_config else 'None'}")
    print(f"{'='*60}")

    # Clear GPU memory before training
    clear_gpu_memory()

    # Build model
    model = build_cnn_with_dropout(BEST_FILTERS, BEST_HIDDEN, dropout_rate=DROPOUT)

    # Train and evaluate
    result = train_with_augmentation(model, exp_name, aug_config)

    # Store results
    result_dict = {
        'model': exp_name,
        'augmentations': ', '.join(aug_config.keys()) if aug_config else 'None',
        'parameters': result['parameters'],
        'final_val_acc': result['final_val_acc'],
        'best_val_acc': result['best_val_acc'],
        'test_acc': result['test_acc'],
        'best_epoch': result['best_epoch'],
        'overfitting_gap': result['overfitting_gap']
    }

    results.append(result_dict)

    # Save individual result
    save_individual_result(exp_name, result_dict)

    # Save model
    torch.save({
        'model_state_dict': model.state_dict(),
        'metadata': {
            'experiment': exp_name,
            'augmentations': aug_config,
            'best_val_acc': result['best_val_acc'],
            'test_acc': result['test_acc'],
            'best_epoch': result['best_epoch']
        }
    }, f"models/exp5_{exp_name.lower().replace(' ', '_')}.pth")

    # CRITICAL: Delete model and clear memory after training
    del model
    clear_gpu_memory()
    print(f"\n✓ {exp_name} complete, memory cleared")

# ==================== SAVE ALL RESULTS ====================
save_results_csv(
    results,
    SAVE_LOG,
    fieldnames=['model', 'augmentations', 'parameters', 'final_val_acc', 'best_val_acc', 'test_acc', 'best_epoch', 'overfitting_gap']
)

print(f"\n📊 All results saved to: {SAVE_LOG}")
print(f"📁 Individual results saved to: experiments/logs/results_individual/")

# ==================== ANALYSIS ====================
print("\n" + "=" * 60)
print("EXPERIMENT 5 RESULTS")
print("=" * 60)

print("\nComparison Table:")
print(f"{'Model':<25} {'Augmentations':<35} {'Test Acc':<12} {'Best Val':<12} {'Gap':<8}")
print("-" * 95)
for r in results:
    print(f"{r['model']:<25} {r['augmentations']:<35} {r['test_acc']:>10.2f}% {r['best_val_acc']:>10.2f}% {r['overfitting_gap']:>6.2f}%")

# Find best augmentation
best_result = max(results, key=lambda x: x['test_acc'])
baseline = results[0]

print("\n" + "=" * 60)
print("AUGMENTATION EFFECTIVENESS")
print("=" * 60)

print(f"\nBaseline (No Augmentation):")
print(f"  Test Accuracy: {baseline['test_acc']:.2f}%")
print(f"  Overfitting Gap: {baseline['overfitting_gap']:.2f}%")

print(f"\nBest Augmentation: {best_result['model']}")
print(f"  Test Accuracy: {best_result['test_acc']:.2f}%")
print(f"  Overfitting Gap: {best_result['overfitting_gap']:.2f}%")
print(f"  Improvement: {best_result['test_acc'] - baseline['test_acc']:+.2f}%")

# ==================== THEORETICAL INTERPRETATION ====================
print("\n" + "=" * 60)
print("THEORETICAL INTERPRETATION")
print("=" * 60)

if best_result['test_acc'] > baseline['test_acc']:
    improvement = best_result['test_acc'] - baseline['test_acc']
    print("\n✓ CONFIRMED: Data augmentation improves generalization")
    print("\nExplanation:")
    print("  - Augmentation creates synthetic training variations")
    print("  - Forces model to learn invariant features (robust to transformations)")
    print("  - Effectively increases training set size")
    print("  - Acts as regularization through data diversity")

    if improvement >= 3:
        print(f"\n  → Strong effect: {improvement:.2f}% improvement")
        print("     Augmentation is highly effective for this task")
    elif improvement >= 1:
        print(f"\n  → Moderate effect: {improvement:.2f}% improvement")
        print("     Augmentation provides meaningful benefit")
    else:
        print(f"\n  → Weak effect: {improvement:.2f}% improvement")
        print("     Model may already be well-regularized (Dropout 0.3)")

else:
    print("\n⚠ UNEXPECTED: Augmentation did not improve test accuracy")
    print("\nPossible explanations:")
    print("  - Model already well-regularized with Dropout 0.3")
    print("  - Augmentations may be too aggressive")
    print("  - Dataset may not benefit from these specific augmentations")

print("\n" + "=" * 60)
print("COMPARISON TO EXP3 BASELINE")
print("=" * 60)

exp3_best = 74.36  # From Exp3: Dropout 0.3
print(f"\nExp3 Best (Dropout 0.3): {exp3_best:.2f}%")
print(f"Exp5 Best ({best_result['model']}): {best_result['test_acc']:.2f}%")
print(f"Overall Improvement: {best_result['test_acc'] - exp3_best:+.2f}%")

if best_result['test_acc'] > exp3_best:
    print(f"\n✓ NEW BEST! Augmentation + Dropout is the winning combination")
else:
    print(f"\n→ Dropout alone remains the best approach")

print("\n" + "=" * 60)
print("RECOMMENDATIONS")
print("=" * 60)
print(f"\nBest configuration for final model:")
print(f"  Architecture: CNN {BEST_FILTERS}")
print(f"  Hidden size: {BEST_HIDDEN}")
print(f"  Dropout: {DROPOUT}")
print(f"  Augmentation: {best_result['augmentations']}")
print(f"  Expected Test Accuracy: ~{best_result['test_acc']:.1f}%")

print("\n" + "=" * 60)
print("EXPERIMENT 5 COMPLETE")
print(f"Results saved to: {SAVE_LOG}")
print("=" * 60)
