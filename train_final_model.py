"""
Train Final Model: CNN-Medium + Dropout 0.3 + Pitch Shift Augmentation

This script trains the final selected model configuration and saves it as final_best_model.pth
Based on results from Experiments 1-5, this is the optimal configuration:
- Architecture: CNN-Medium [32, 64, 128]
- Regularization: Dropout 0.3
- Augmentation: Pitch Shift (±2 semitones)
- Hidden size: 64
- Expected test accuracy: ~76.56%
"""

import os

# For Colab directory handling
try:
    if 'music_clasification_model' in os.listdir('/gdrive/MyDrive'):
        os.chdir('/gdrive/MyDrive/music_clasification_model')
except:
    pass  # Local environment or already in correct directory

import torch
import numpy as np
from utils import (
    get_data_path, load_data, normalize_data, get_device,
    create_default_config
)
from datetime import datetime

print("=" * 60)
print("TRAINING FINAL MODEL")
print("=" * 60)

# ==================== CONFIGURATION ====================
DATA_PATH = get_data_path()
device = get_device()

config = create_default_config()

SAVE_PATH = "models/final_best_model.pth"
os.makedirs("models", exist_ok=True)

print(f"\nConfiguration:")
print(f"  Device: {device}")
print(f"  Epochs: {config['epochs']}")
print(f"  Batch size: {config['batch_size']}")
print(f"  Learning rate: {config['learning_rate']}")
print(f"  Early stopping patience: {config['early_stopping_patience']}")

# ==================== LOAD DATA ====================
print(f"\nLoading data from: {DATA_PATH}")
X_train, y_train, X_val, y_val, X_test, y_test = load_data(DATA_PATH)
X_train, X_val, X_test = normalize_data(X_train, X_val, X_test)

# Prepare CNN inputs (add channel dimension at index 1)
X_train_cnn = X_train.unsqueeze(1)
X_val_cnn = X_val.unsqueeze(1)
X_test_cnn = X_test.unsqueeze(1)

print(f"✓ Data loaded")
print(f"  Train: {X_train_cnn.shape}")
print(f"  Val: {X_val_cnn.shape}")
print(f"  Test: {X_test_cnn.shape}")

# ==================== AUGMENTATION FUNCTION ====================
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

# ==================== BUILD MODEL ====================
def build_final_model():
    """Build the final model: CNN-Medium + Dropout 0.3"""
    filters = [32, 64, 128]
    hidden_size = 64
    dropout_rate = 0.3
    num_classes = 10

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

    # Classifier with dropout and one hidden layer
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

print(f"\nBuilding model...")
model = build_final_model()
model = model.to(device)

total_params = sum(p.numel() for p in model.parameters())
print(f"✓ Model built")
print(f"  Architecture: CNN-Medium [32, 64, 128] + Dropout 0.3")
print(f"  Augmentation: Pitch Shift (±2 semitones)")
print(f"  Parameters: {total_params:,}")

# ==================== TRAINING ====================
print(f"\n{'='*60}")
print(f"TRAINING")
print(f"{'='*60}")

# CrossEntropyLoss is standard for multi-class classification
loss_fn = torch.nn.CrossEntropyLoss()
# Adam is an adaptive learning rate optimization algorithm
optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])

# Initialize lists to track metrics for plotting learning curves later
train_losses = []
train_accs = []
val_accs = []

# Initialize variables for "Model Checkpointing" (saving the best version)
best_val_acc = 0.0
best_epoch = 0
best_model_state = None
epochs_without_improvement = 0

num_batches = len(X_train_cnn) // config['batch_size']

training_start_time = datetime.now()

for epoch in range(config['epochs']):
    # 1. TRAIN MODE
    model.train()
    epoch_loss = 0.0
    correct_train = 0
    total_train = 0

    # 2. SHUFFLE DATA
    indices = torch.randperm(len(X_train_cnn))
    X_shuffled = X_train_cnn[indices]
    y_shuffled = y_train[indices]

    # 3. BATCH TRAINING
    for batch_idx in range(num_batches):
        start = batch_idx * config['batch_size']
        end = start + config['batch_size']

        X_batch = X_shuffled[start:end].to(device)
        y_batch = y_shuffled[start:end].to(device)

        # 4. DATA AUGMENTATION: Apply Pitch Shift here
        X_batch = pitch_shift_spec(X_batch, shift_range=(-2, 2))

        # 5. FORWARD & BACKWARD PASS
        optimizer.zero_grad()            # Clear old gradients from previous step
        outputs = model(X_batch)         # Forward pass: Compute predictions
        loss = loss_fn(outputs, y_batch) # Compute error (Loss)
        loss.backward()                  # Backward pass: Calculate gradients (Backpropagation)
        optimizer.step()                 # Update weights using the optimizer

        epoch_loss += loss.item()

        # Calculate batch accuracy for reporting
        _, predicted = torch.max(outputs, dim=1)
        correct_train += (predicted == y_batch).sum().item()
        total_train += y_batch.size(0)

    # Calculate average loss and accuracy for the full epoch
    avg_loss = epoch_loss / num_batches
    train_acc = 100 * correct_train / total_train
    train_losses.append(avg_loss)
    train_accs.append(train_acc)

    # Validation
    model.eval() # Disable gradient calculation to save memory and speed up val
    with torch.no_grad():
        val_outputs = model(X_val_cnn.to(device))
        _, predicted = torch.max(val_outputs, dim=1)
        val_acc = 100 * (predicted == y_val.to(device)).sum().item() / len(y_val)
        val_accs.append(val_acc)

    # Search for best model
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        best_epoch = epoch
        # Save a copy of the weights (deepcopy)
        best_model_state = model.state_dict().copy() 
        epochs_without_improvement = 0 # Reset patience counter
        print(f"Epoch {epoch+1}/{config['epochs']} - loss={avg_loss:.4f}, train_acc={train_acc:.2f}%, val_acc={val_acc:.2f}% ★ NEW BEST")
    else:
        epochs_without_improvement += 1
        # Print status update every 5 epochs
        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch+1}/{config['epochs']} - loss={avg_loss:.4f}, train_acc={train_acc:.2f}%, val_acc={val_acc:.2f}% (best={best_val_acc:.2f}%)")

    # Early Stopping Check
    if epochs_without_improvement >= config['early_stopping_patience']:
        print(f"\nEarly stopping at epoch {epoch+1}")
        print(f"No improvement for {config['early_stopping_patience']} epochs")
        break

training_end_time = datetime.now()
training_duration = (training_end_time - training_start_time).total_seconds()

# ==================== EVALUATION ====================
print(f"\n{'='*60}")
print(f"EVALUATION")
print(f"{'='*60}")

# Load best model
if best_model_state:
    model.load_state_dict(best_model_state)
    print(f"\n✓ Loaded best model from epoch {best_epoch+1}")

# Test evaluation
model.eval()
with torch.no_grad():
    test_outputs = model(X_test_cnn.to(device))
    _, test_pred = torch.max(test_outputs, dim=1)
    test_acc = 100 * (test_pred == y_test.to(device)).sum().item() / len(y_test)

# Final validation accuracy (to measure overfitting)
with torch.no_grad():
    final_val_outputs = model(X_val_cnn.to(device))
    _, final_val_pred = torch.max(final_val_outputs, dim=1)
    final_val_acc = 100 * (final_val_pred == y_val.to(device)).sum().item() / len(y_val)

# Training accuracy at best epoch (approximate from last epoch)
final_train_acc = train_accs[-1]

print(f"\nFinal Results:")
print(f"  Training accuracy:   {final_train_acc:.2f}%")
print(f"  Best val accuracy:   {best_val_acc:.2f}% (epoch {best_epoch+1})")
print(f"  Final val accuracy:  {final_val_acc:.2f}%")
print(f"  Test accuracy:       {test_acc:.2f}%")
print(f"\nOverfitting Analysis:")
print(f"  Train-Val gap:       {final_train_acc - best_val_acc:.2f}%")
print(f"  Val-Test gap:        {best_val_acc - test_acc:.2f}%")
print(f"\nTraining Info:")
print(f"  Total epochs:        {epoch+1}")
print(f"  Best epoch:          {best_epoch+1}")
print(f"  Training time:       {training_duration:.1f} seconds ({training_duration/60:.1f} minutes)")

# ==================== SAVE MODEL ====================
print(f"\n{'='*60}")
print(f"SAVING MODEL")
print(f"{'='*60}")

metadata = {
    'architecture': 'CNN-Medium [32, 64, 128] + Dropout 0.3 + Pitch Shift',
    'filters': [32, 64, 128],
    'hidden_size': 64,
    'dropout': 0.3,
    'augmentation': 'Pitch Shift (±2 semitones)',
    'parameters': total_params,
    'test_accuracy': round(test_acc, 2),
    'best_val_accuracy': round(best_val_acc, 2),
    'overfitting_gap': round(best_val_acc - test_acc, 2),
    'best_epoch': best_epoch + 1,
    'total_epochs': epoch + 1,
    'training_time_seconds': round(training_duration, 1),
    'learning_rate': config['learning_rate'],
    'batch_size': config['batch_size'],
    'optimizer': 'Adam',
    'date_trained': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
}

torch.save({
    'model_state_dict': model.state_dict(),
    'metadata': metadata,
    'train_losses': train_losses,
    'train_accs': train_accs,
    'val_accs': val_accs,
    'config': config
}, SAVE_PATH)

print(f"\n✓ Model saved to: {SAVE_PATH}")
print(f"\nMetadata saved:")
for key, value in metadata.items():
    print(f"  {key}: {value}")

# ==================== SUMMARY ====================
print(f"\n{'='*60}")
print(f"TRAINING COMPLETE")
print(f"{'='*60}")
print(f"\nFinal Model Performance:")
print(f"  ✓ Test Accuracy: {test_acc:.2f}%")
print(f"  ✓ Parameters: {total_params:,}")
print(f"  ✓ Training Time: {training_duration/60:.1f} minutes")
print(f"  ✓ Saved as: {SAVE_PATH}")

print("\n" + "=" * 60)
