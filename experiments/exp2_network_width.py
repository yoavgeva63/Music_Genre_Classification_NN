"""
EXPERIMENT 2: Network Width Study (Neuron/Filter Count)
COLAB VERSION - MEMORY OPTIMIZED + INDIVIDUAL RESULT SAVING

Includes:
- GPU memory clearing between models to prevent OOM errors
- Individual CSV files for each model's results
- Combined comparison CSV at the end
"""

import torch
from utils import (
    get_data_path, load_data, normalize_data, get_device,
    train_and_evaluate, save_results_csv, print_comparison_table,
    create_default_config, GTZAN_GENRES, clear_gpu_memory
)
import os
import csv

# ==================== RESULT SAVING ====================
def save_individual_result(model_name, result_dict, save_dir="experiments/logs/results_individual"):
    """Save individual model results to separate CSV file"""
    os.makedirs(save_dir, exist_ok=True)
    filepath = os.path.join(save_dir, f"{model_name.lower().replace('-', '_')}.csv")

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

SAVE_LOG = "experiments/logs/exp2_network_width.csv"
os.makedirs("experiments/logs", exist_ok=True)
os.makedirs("models", exist_ok=True)

print("=" * 60)
print("EXPERIMENT 2: NETWORK WIDTH STUDY")
print("=" * 60)

# ==================== LOAD AND PREPARE DATA ====================
X_train, y_train, X_val, y_val, X_test, y_test = load_data(DATA_PATH)
X_train, X_val, X_test = normalize_data(X_train, X_val, X_test)

# Get dimensions
height, width = X_train.shape[1], X_train.shape[2]
num_classes = 10

# Prepare inputs
X_train_cnn = X_train.unsqueeze(1)
X_val_cnn = X_val.unsqueeze(1)
X_test_cnn = X_test.unsqueeze(1)

X_train_mlp = X_train.view(X_train.shape[0], -1)
X_val_mlp = X_val.view(X_val.shape[0], -1)
X_test_mlp = X_test.view(X_test.shape[0], -1)

print(f"\nInput shapes:")
print(f"  CNN: {X_train_cnn.shape}")
print(f"  MLP: {X_train_mlp.shape}")

# ==================== MODEL BUILDERS ====================

def build_cnn(filters, hidden_size, model_name):
    """Build CNN with specified filter progression"""
    layers = []
    in_channels = 1
    for out_channels in filters:
        layers.extend([
            torch.nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(2, 2)
        ])
        in_channels = out_channels

    layers.extend([
        torch.nn.AdaptiveAvgPool2d((1, 1)),
        torch.nn.Flatten(),
        torch.nn.Linear(filters[-1], hidden_size),
        torch.nn.ReLU(),
        torch.nn.Linear(hidden_size, num_classes)
    ])

    model = torch.nn.Sequential(*layers)
    print(f"\n{model_name} Architecture:")
    print(f"  Conv filters: {filters}")
    print(f"  Hidden size: {hidden_size}")
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Total parameters: {total_params:,}")
    return model


def build_mlp(hidden_sizes, model_name):
    """Build MLP with specified hidden layer sizes"""
    layers = [torch.nn.Flatten()]
    in_features = height * width
    for hidden_size in hidden_sizes:
        layers.extend([
            torch.nn.Linear(in_features, hidden_size),
            torch.nn.ReLU()
        ])
        in_features = hidden_size
    layers.append(torch.nn.Linear(in_features, num_classes))

    model = torch.nn.Sequential(*layers)
    print(f"\n{model_name} Architecture:")
    print(f"  Hidden layers: {hidden_sizes}")
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Total parameters: {total_params:,}")
    return model


# ==================== CNN EXPERIMENTS ====================
print("\n" + "=" * 60)
print("PART 1: CNN FILTER COUNTS")
print("=" * 60)

cnn_configs = [
    ("CNN-Small", [16, 32, 64], 32),
    ("CNN-Medium", [32, 64, 128], 64),
    ("CNN-Large", [64, 128, 256], 128)
]

cnn_results = []

for model_name, filters, hidden_size in cnn_configs:
    print(f"\n{'='*60}")
    print(f"Training: {model_name}")
    print(f"{'='*60}")

    # Clear GPU memory before training
    clear_gpu_memory()

    model = build_cnn(filters, hidden_size, model_name)

    # Reduce batch size for large models to fit in GPU
    if model_name == "CNN-Large":
        config['batch_size'] = 16
        print("  ⚠️  Using smaller batch size (16) for large model")
    else:
        config['batch_size'] = 32

    result = train_and_evaluate(
        model=model,
        model_name=model_name,
        X_train_input=X_train_cnn,
        y_train=y_train,
        X_val_input=X_val_cnn,
        y_val=y_val,
        X_test_input=X_test_cnn,
        y_test=y_test,
        device=device,
        config=config,
        save_path=f"models/{model_name.lower().replace('-', '_')}.pth"
    )

    result_dict = {
        'model': model_name,
        'architecture': f"CNN {filters}",
        'parameters': sum(p.numel() for p in model.parameters()),
        'final_val_acc': result['final_val_acc'],
        'best_val_acc': result['best_val_acc'],
        'test_acc': result['test_acc'],
        'best_epoch': result['best_epoch'] + 1  # +1 for human-readable epoch number
    }

    cnn_results.append(result_dict)

    # Save individual model results
    save_individual_result(model_name, result_dict)

    # CRITICAL: Delete model and clear memory after training
    del model
    del result
    clear_gpu_memory()
    print(f"\n✓ {model_name} complete, memory cleared")

# ==================== MLP EXPERIMENTS ====================
print("\n" + "=" * 60)
print("PART 2: MLP HIDDEN LAYER SIZES")
print("=" * 60)

mlp_configs = [
    ("MLP-Small", [256, 128, 64]),
    ("MLP-Medium", [512, 256, 128]),
    ("MLP-Large", [1024, 512, 256, 128])
]

mlp_results = []

for model_name, hidden_sizes in mlp_configs:
    print(f"\n{'='*60}")
    print(f"Training: {model_name}")
    print(f"{'='*60}")

    # Clear GPU memory before training
    clear_gpu_memory()

    model = build_mlp(hidden_sizes, model_name)

    # Reduce batch size for large models to fit in GPU
    if model_name == "MLP-Large":
        config['batch_size'] = 16
        print("  ⚠️  Using smaller batch size (16) for large model")
    else:
        config['batch_size'] = 32

    result = train_and_evaluate(
        model=model,
        model_name=model_name,
        X_train_input=X_train_mlp,
        y_train=y_train,
        X_val_input=X_val_mlp,
        y_val=y_val,
        X_test_input=X_test_mlp,
        y_test=y_test,
        device=device,
        config=config,
        save_path=f"models/{model_name.lower().replace('-', '_')}.pth"
    )

    result_dict = {
        'model': model_name,
        'architecture': f"MLP {hidden_sizes}",
        'parameters': sum(p.numel() for p in model.parameters()),
        'final_val_acc': result['final_val_acc'],
        'best_val_acc': result['best_val_acc'],
        'test_acc': result['test_acc'],
        'best_epoch': result['best_epoch'] + 1  # +1 for human-readable epoch number
    }

    mlp_results.append(result_dict)

    # Save individual model results
    save_individual_result(model_name, result_dict)

    # CRITICAL: Delete model and clear memory after training
    del model
    del result
    clear_gpu_memory()
    print(f"\n✓ {model_name} complete, memory cleared")

# ==================== SAVE ALL RESULTS ====================
all_results = cnn_results + mlp_results

save_results_csv(
    all_results,
    SAVE_LOG,
    fieldnames=['model', 'architecture', 'parameters', 'final_val_acc', 'best_val_acc', 'test_acc', 'best_epoch']
)

print(f"\n📊 All results saved to: {SAVE_LOG}")
print(f"📁 Individual results saved to: experiments/logs/individual/")

# ==================== ANALYSIS ====================
print("\n" + "=" * 60)
print("EXPERIMENT 2 RESULTS")
print("=" * 60)

print("\nCNN Results:")
print(f"{'Model':<15} {'Filters':<20} {'Params':<12} {'Test Acc':<12}")
print("-" * 65)
for r in cnn_results:
    print(f"{r['model']:<15} {r['architecture']:<20} {r['parameters']:>10,} {r['test_acc']:>10.2f}%")

print("\nMLP Results:")
print(f"{'Model':<15} {'Hidden Layers':<25} {'Params':<12} {'Test Acc':<12}")
print("-" * 70)
for r in mlp_results:
    print(f"{r['model']:<15} {r['architecture']:<25} {r['parameters']:>10,} {r['test_acc']:>10.2f}%")

# Find best models
best_cnn = max(cnn_results, key=lambda x: x['test_acc'])
best_mlp = max(mlp_results, key=lambda x: x['test_acc'])

print("\n" + "=" * 60)
print("CAPACITY ANALYSIS")
print("=" * 60)

print("\nBest CNN:")
print(f"  Model: {best_cnn['model']}")
print(f"  Architecture: {best_cnn['architecture']}")
print(f"  Parameters: {best_cnn['parameters']:,}")
print(f"  Test Accuracy: {best_cnn['test_acc']:.2f}%")

print("\nBest MLP:")
print(f"  Model: {best_mlp['model']}")
print(f"  Architecture: {best_mlp['architecture']}")
print(f"  Parameters: {best_mlp['parameters']:,}")
print(f"  Test Accuracy: {best_mlp['test_acc']:.2f}%")

# ==================== THEORETICAL INTERPRETATION ====================
print("\n" + "=" * 60)
print("THEORETICAL INTERPRETATION")
print("=" * 60)

cnn_small_acc = cnn_results[0]['test_acc']
cnn_medium_acc = cnn_results[1]['test_acc']
cnn_large_acc = cnn_results[2]['test_acc']

print("\nCNN Capacity Trend:")
print(f"  Small  ({cnn_results[0]['parameters']:,} params): {cnn_small_acc:.2f}%")
print(f"  Medium ({cnn_results[1]['parameters']:,} params): {cnn_medium_acc:.2f}%")
print(f"  Large  ({cnn_results[2]['parameters']:,} params): {cnn_large_acc:.2f}%")

if cnn_large_acc > cnn_medium_acc > cnn_small_acc:
    print("\n  → Monotonic improvement: Larger capacity helps!")
    print("     Model is NOT overfitting. Consider even larger networks or regularization.")
elif cnn_medium_acc >= cnn_large_acc and cnn_medium_acc >= cnn_small_acc:
    print("\n  → Medium capacity is optimal!")
    print("     Large model may be overfitting. Consider adding dropout.")
elif cnn_small_acc > cnn_medium_acc:
    print("\n  → Unexpected: Smaller network performs better")
    print("     Possible overfitting in larger models. Regularization needed.")

mlp_small_acc = mlp_results[0]['test_acc']
mlp_medium_acc = mlp_results[1]['test_acc']
mlp_large_acc = mlp_results[2]['test_acc']

print("\nMLP Capacity Trend:")
print(f"  Small  ({mlp_results[0]['parameters']:,} params): {mlp_small_acc:.2f}%")
print(f"  Medium ({mlp_results[1]['parameters']:,} params): {mlp_medium_acc:.2f}%")
print(f"  Large  ({mlp_results[2]['parameters']:,} params): {mlp_large_acc:.2f}%")

if mlp_large_acc > mlp_medium_acc > mlp_small_acc:
    print("\n  → Monotonic improvement: Larger capacity helps!")
elif mlp_medium_acc >= mlp_large_acc and mlp_medium_acc >= mlp_small_acc:
    print("\n  → Medium capacity is optimal!")
    print("     MLPs are prone to overfitting on spatial data.")
elif mlp_small_acc > mlp_medium_acc:
    print("\n  → Smaller MLP generalizes better")
    print("     MLPs struggle with high-dimensional input (flattened spectrograms).")

print("\n" + "=" * 60)
print("KEY FINDINGS")
print("=" * 60)
print(f"\n1. Best CNN ({best_cnn['model']}) achieves {best_cnn['test_acc']:.2f}% accuracy")
print(f"2. Best MLP ({best_mlp['model']}) achieves {best_mlp['test_acc']:.2f}% accuracy")
print(f"3. CNN advantage: {best_cnn['test_acc'] - best_mlp['test_acc']:+.2f}%")

if best_cnn['test_acc'] > best_mlp['test_acc']:
    print("\n✓ CNNs continue to outperform MLPs regardless of capacity")
    print("  → Spatial structure is more important than raw parameter count")
else:
    print("\n⚠ Unexpected: Large MLP matched CNN performance")
    print("  → May indicate overfitting or need for regularization")

print("\n" + "=" * 60)
print("NEXT STEPS")
print("=" * 60)
print(f"\nRecommended architecture for future experiments:")
print(f"  {best_cnn['model']}: {best_cnn['architecture']}")
print(f"\nNext experiment should test:")
print(f"  - Dropout regularization (0.0, 0.3, 0.5)")
print(f"  - With the best architecture from this experiment")

print("\n" + "=" * 60)
print("EXPERIMENT 2 COMPLETE")
print(f"Results saved to: {SAVE_LOG}")
print("=" * 60)
