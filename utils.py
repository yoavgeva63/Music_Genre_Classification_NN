"""
Utility functions for music classification experiments

This module provides shared functionality for:
- Data loading and preprocessing
- Model training and evaluation
- Model saving/loading
- Results logging
- Metric calculation
"""

import torch
import numpy as np
import os
import csv
import gc
from sklearn.metrics import confusion_matrix, classification_report, precision_recall_fscore_support


# ==================== GPU MEMORY MANAGEMENT ====================

def clear_gpu_memory():
    """
    Clear GPU memory between model trainings

    Performs garbage collection and clears CUDA cache to free up GPU memory.
    Useful when training multiple models sequentially to prevent OOM errors.

    Prints current GPU memory usage if CUDA is available.
    """
    gc.collect()
    torch.cuda.empty_cache()
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1e9
        reserved = torch.cuda.memory_reserved() / 1e9
        print(f"  GPU Memory: {allocated:.2f} GB allocated, {reserved:.2f} GB reserved")


# ==================== DATA LOADING ====================

def load_data(data_path):
    """
    Load preprocessed spectrogram data and labels

    Args:
        data_path (str): Path to processed data directory

    Returns:
        tuple: (X_train, y_train, X_val, y_val, X_test, y_test)
               All as torch tensors
    """
    print("Loading data...")

    X_train = torch.tensor(np.load(os.path.join(data_path, "train", "spectrograms.npy")), dtype=torch.float32)
    y_train = torch.tensor(np.load(os.path.join(data_path, "train", "labels.npy")), dtype=torch.long)

    X_val = torch.tensor(np.load(os.path.join(data_path, "val", "spectrograms.npy")), dtype=torch.float32)
    y_val = torch.tensor(np.load(os.path.join(data_path, "val", "labels.npy")), dtype=torch.long)

    X_test = torch.tensor(np.load(os.path.join(data_path, "test", "spectrograms.npy")), dtype=torch.float32)
    y_test = torch.tensor(np.load(os.path.join(data_path, "test", "labels.npy")), dtype=torch.long)

    print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

    return X_train, y_train, X_val, y_val, X_test, y_test


def normalize_data(X_train, X_val, X_test):
    """
    Normalize data using training set statistics

    Args:
        X_train, X_val, X_test: torch tensors

    Returns:
        tuple: Normalized (X_train, X_val, X_test)
    """
    mean = X_train.mean()
    std = X_train.std()

    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std
    X_test = (X_test - mean) / std

    print(f"Normalized: mean={mean:.4f}, std={std:.4f}")

    return X_train, X_val, X_test


def get_data_path():
    """
    Auto-detect data path (local vs Colab)

    Returns:
        str: Path to processed data directory
    """
    if os.path.exists("../Data/processed"):
        return "../Data/processed"  # Local
    else:
        return "Data/processed"     # Colab


# ==================== MODEL SAVING/LOADING ====================

def save_model(model, filepath, metadata=None):
    """
    Save trained model weights and optional metadata

    Args:
        model: PyTorch model
        filepath (str): Path to save model (e.g., 'models/best_cnn.pth')
        metadata (dict): Optional metadata (e.g., accuracy, epoch, hyperparameters)
    """
    # Create directory if needed
    os.makedirs(os.path.dirname(filepath), exist_ok=True)

    # Save model state and metadata
    save_dict = {
        'model_state_dict': model.state_dict()
    }

    if metadata:
        save_dict['metadata'] = metadata

    torch.save(save_dict, filepath)
    print(f"Model saved to: {filepath}")


def load_model(model, filepath, device='cpu'):
    """
    Load trained model weights

    Args:
        model: PyTorch model (must match architecture)
        filepath (str): Path to saved model
        device (str): 'cpu' or 'cuda'

    Returns:
        tuple: (model, metadata) - loaded model and metadata dict (if available)
    """
    checkpoint = torch.load(filepath, map_location=device)

    # Load model weights
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    
    # Get metadata if available
    metadata = checkpoint.get('metadata', None)

    print(f"Model loaded from: {filepath}")
    if metadata:
        print(f"Metadata: {metadata}")

    return model, metadata


# ==================== TRAINING ====================

def train_and_evaluate(model, model_name, X_train_input, y_train, X_val_input, y_val,
                       X_test_input, y_test, device, config, save_path=None):
    """
    Train model with early stopping and save best model

    Args:
        model: PyTorch model
        model_name (str): Name for logging
        X_train_input, y_train: Training data
        X_val_input, y_val: Validation data
        X_test_input, y_test: Test data
        device: torch.device
        config (dict): Training configuration
            - epochs (int)
            - learning_rate (float)
            - batch_size (int)
            - optimizer (str): 'adam', 'sgd', 'adamw'
            - early_stopping_patience (int): epochs to wait (0 = disabled)
        save_path (str): Path to save best model (None = don't save)

    Returns:
        dict: Results including accuracies, losses, and best model
    """
    # Move model to device
    model = model.to(device)

    # Setup loss and optimizer
    loss_fn = torch.nn.CrossEntropyLoss()

    if config['optimizer'] == 'adam':
        optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])
    elif config['optimizer'] == 'sgd':
        optimizer = torch.optim.SGD(model.parameters(), lr=config['learning_rate'],
                                    momentum=0.9, nesterov=True)
    elif config['optimizer'] == 'adamw':
        optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'])
    else:
        raise ValueError(f"Unknown optimizer: {config['optimizer']}")

    print(f"\n{'='*60}")
    print(f"Training: {model_name}")
    print(f"{'='*60}")
    print(f"Config: {config}")

    num_batches = len(X_train_input) // config['batch_size']
    train_losses = []
    val_accs = []

    # Early stopping variables
    best_val_acc = 0.0
    best_epoch = 0
    best_model_state = None
    epochs_without_improvement = 0

    for epoch in range(config['epochs']):
        # ==================== TRAINING ====================
        model.train()
        epoch_loss = 0.0

        # Shuffle data
        indices = torch.randperm(len(X_train_input))
        X_shuffled = X_train_input[indices]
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

        # ==================== VALIDATION ====================
        model.eval()
        with torch.no_grad():
            val_outputs = model(X_val_input.to(device))
            _, predicted = torch.max(val_outputs, dim=1)
            val_acc = 100 * (predicted == y_val.to(device)).sum().item() / len(y_val)
            val_accs.append(val_acc)

        # ==================== TRACK BEST MODEL ====================
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_model_state = model.state_dict().copy()
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        print(f"Epoch {epoch+1}/{config['epochs']} - loss={avg_loss:.4f}, val_acc={val_acc:.2f}% "
              f"(best={best_val_acc:.2f}% @ epoch {best_epoch+1})")

        # ==================== EARLY STOPPING ====================
        if config.get('early_stopping_patience', 0) > 0:
            if epochs_without_improvement >= config['early_stopping_patience']:
                print(f"\nEarly stopping triggered! No improvement for {config['early_stopping_patience']} epochs")
                print(f"Best validation accuracy: {best_val_acc:.2f}% at epoch {best_epoch+1}")
                break

    # ==================== LOAD BEST MODEL ====================
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        print(f"\nLoaded best model from epoch {best_epoch+1}")

    # ==================== TEST EVALUATION ====================
    model.eval()
    with torch.no_grad():
        test_outputs = model(X_test_input.to(device))
        _, test_pred = torch.max(test_outputs, dim=1)
        test_acc = 100 * (test_pred == y_test.to(device)).sum().item() / len(y_test)

    final_val_acc = val_accs[-1]

    print(f"\nResults:")
    print(f"  Final val acc:  {final_val_acc:.2f}%")
    print(f"  Best val acc:   {best_val_acc:.2f}% (epoch {best_epoch+1})")
    print(f"  Test acc:       {test_acc:.2f}%")

    # ==================== SAVE BEST MODEL ====================
    if save_path:
        metadata = {
            'model_name': model_name,
            'best_val_acc': best_val_acc,
            'test_acc': test_acc,
            'best_epoch': best_epoch + 1,
            'config': config
        }
        save_model(model, save_path, metadata)

    return {
        'final_val_acc': final_val_acc,
        'best_val_acc': best_val_acc,
        'test_acc': test_acc,
        'best_epoch': best_epoch,
        'train_losses': train_losses,
        'val_accs': val_accs,
        'model': model  # Return best model
    }


# ==================== RESULTS LOGGING ====================

def save_results_csv(results, filepath, fieldnames=None):
    """
    Save experiment results to CSV

    Args:
        results (list): List of result dictionaries
        filepath (str): Path to CSV file
        fieldnames (list): Column names (if None, use keys from first result)
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)

    if fieldnames is None:
        fieldnames = list(results[0].keys())

    with open(filepath, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print(f"Results saved to: {filepath}")


def print_comparison_table(results, title="RESULTS"):
    """
    Print formatted comparison table

    Args:
        results (list): List of result dictionaries with keys:
                       'model', 'final_val_acc', 'best_val_acc', 'test_acc'
    """
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)

    print(f"\n{'Model':<25} {'Final Val':<12} {'Best Val':<12} {'Test Acc':<12}")
    print("-" * 65)
    for r in results:
        print(f"{r['model']:<25} {r['final_val_acc']:>10.2f}% {r['best_val_acc']:>10.2f}% {r['test_acc']:>10.2f}%")


# ==================== METRICS FOR PRESENTATION ====================

def calculate_detailed_metrics(model, X_test, y_test, device, class_names=None):
    """
    Calculate detailed metrics for presentation

    Args:
        model: Trained PyTorch model
        X_test: Test data
        y_test: Test labels
        device: torch.device
        class_names (list): List of class names (optional)

    Returns:
        dict: Dictionary containing:
            - accuracy (float)
            - confusion_matrix (numpy array)
            - classification_report (str)
            - per_class_accuracy (dict)
            - precision, recall, f1 (numpy arrays)
    """
    model.eval()
    model = model.to(device)

    with torch.no_grad():
        outputs = model(X_test.to(device))
        _, predictions = torch.max(outputs, dim=1)
        predictions = predictions.cpu().numpy()

    y_true = y_test.cpu().numpy() if isinstance(y_test, torch.Tensor) else y_test

    # Overall accuracy
    accuracy = 100 * (predictions == y_true).sum() / len(y_true)

    # Confusion matrix
    cm = confusion_matrix(y_true, predictions)

    # Per-class accuracy
    per_class_acc = cm.diagonal() / cm.sum(axis=1) * 100

    # Precision, recall, F1
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, predictions, average=None, zero_division=0
    )

    # Classification report
    if class_names is None:
        class_names = [f"Class_{i}" for i in range(len(np.unique(y_true)))]

    report = classification_report(y_true, predictions, target_names=class_names, zero_division=0)

    return {
        'accuracy': accuracy,
        'confusion_matrix': cm,
        'classification_report': report,
        'per_class_accuracy': {class_names[i]: per_class_acc[i] for i in range(len(class_names))},
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'support': support,
        'class_names': class_names
    }


def print_detailed_metrics(metrics):
    """
    Print detailed metrics in readable format

    Args:
        metrics (dict): Output from calculate_detailed_metrics()
    """
    print("\n" + "=" * 60)
    print("DETAILED METRICS")
    print("=" * 60)

    print(f"\nOverall Accuracy: {metrics['accuracy']:.2f}%")

    print("\nPer-Class Accuracy:")
    for class_name, acc in metrics['per_class_accuracy'].items():
        print(f"  {class_name:<15}: {acc:>6.2f}%")

    print("\nClassification Report:")
    print(metrics['classification_report'])

    print("\nConfusion Matrix:")
    print(metrics['confusion_matrix'])


# ==================== GTZAN CLASS NAMES ====================

GTZAN_GENRES = [
    'blues', 'classical', 'country', 'disco', 'hiphop',
    'jazz', 'metal', 'pop', 'reggae', 'rock'
]


# ==================== CONFIGURATION HELPERS ====================

def create_default_config():
    """
    Create default training configuration

    Returns:
        dict: Default config
    """
    return {
        'epochs': 40,
        'learning_rate': 0.001,
        'batch_size': 32,
        'optimizer': 'adam',
        'early_stopping_patience': 12  # Stop if no improvement for 10 epochs
    }


def get_device():
    """
    Get available device (GPU or CPU)

    Returns:
        torch.device: Available device
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    return device