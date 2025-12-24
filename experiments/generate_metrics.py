"""
Generate Performance Metrics for Final Model

This script:
1. Loads the final trained model
2. Evaluates on test set
3. Generates confusion matrix
4. Calculates per-genre accuracy
5. Saves visualizations for presentation

Usage:
    python experiments/generate_metrics.py
"""

import os

# Fix for Colab directory issue
try:
    if 'music_clasification_model' in os.listdir('/gdrive/MyDrive'):
        os.chdir('/gdrive/MyDrive/music_clasification_model')
except:
    pass  # Local environment or already in correct directory

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report

# Import utilities
from utils import get_data_path, load_data, normalize_data, get_device

# Genre names (GTZAN)
GENRES = ['blues', 'classical', 'country', 'disco', 'hiphop',
          'jazz', 'metal', 'pop', 'reggae', 'rock']

print("=" * 60)
print("GENERATING PERFORMANCE METRICS")
print("=" * 60)

# ==================== LOAD MODEL ====================
def build_final_model():
    """Build the final model architecture"""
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

MODEL_PATH = "models/final_best_model.pth"
device = get_device()

print(f"\nLoading model from: {MODEL_PATH}")
if not os.path.exists(MODEL_PATH):
    print(f"⚠ Model file not found!")
    print(f"Please train the model first:")
    print(f"  python experiments/train_final_model.py")
    exit(1)

checkpoint = torch.load(MODEL_PATH, map_location=device)
model = build_final_model()
model.load_state_dict(checkpoint['model_state_dict'])
model.to(device)
model.eval()

print(f"✓ Model loaded successfully")

# Print metadata
if 'metadata' in checkpoint:
    print(f"\nModel Metadata:")
    for key, value in checkpoint['metadata'].items():
        print(f"  {key}: {value}")

# ==================== LOAD DATA ====================
DATA_PATH = get_data_path()
print(f"\nLoading test data from: {DATA_PATH}")
X_train, y_train, X_val, y_val, X_test, y_test = load_data(DATA_PATH)
X_train, X_val, X_test = normalize_data(X_train, X_val, X_test)

X_test_cnn = X_test.unsqueeze(1)
print(f"✓ Test data loaded: {X_test_cnn.shape}")

# ==================== PREDICTIONS ====================
print(f"\nGenerating predictions on test set...")
with torch.no_grad():
    test_outputs = model(X_test_cnn.to(device))
    probabilities = torch.nn.functional.softmax(test_outputs, dim=1)
    _, predictions = torch.max(test_outputs, dim=1)

y_true = y_test.cpu().numpy()
y_pred = predictions.cpu().numpy()
probs = probabilities.cpu().numpy()

test_acc = 100 * (predictions == y_test.to(device)).sum().item() / len(y_test)
print(f"✓ Test Accuracy: {test_acc:.2f}%")

# ==================== CONFUSION MATRIX ====================
print(f"\nGenerating confusion matrix...")
cm = confusion_matrix(y_true, y_pred)

# Normalize confusion matrix to percentages
cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100

# Create figure
plt.figure(figsize=(12, 10))
sns.heatmap(cm_normalized, annot=True, fmt='.1f', cmap='Blues',
            xticklabels=GENRES, yticklabels=GENRES,
            cbar_kws={'label': 'Percentage (%)'},
            vmin=0, vmax=100)
plt.title(f'Confusion Matrix - Test Accuracy: {test_acc:.2f}%', fontsize=16, fontweight='bold')
plt.ylabel('True Genre', fontsize=14)
plt.xlabel('Predicted Genre', fontsize=14)
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()

# Save
os.makedirs("figures", exist_ok=True)
plt.savefig("figures/confusion_matrix.png", dpi=300, bbox_inches='tight')
print(f"✓ Confusion matrix saved to: figures/confusion_matrix.png")
plt.close()

# ==================== PER-GENRE ACCURACY ====================
print(f"\nCalculating per-genre accuracy...")

# Calculate accuracy for each genre
per_genre_accuracy = []
per_genre_counts = []
per_genre_correct = []

for genre_idx, genre_name in enumerate(GENRES):
    # Find samples of this genre
    genre_mask = (y_true == genre_idx)
    genre_samples = y_true[genre_mask]
    genre_predictions = y_pred[genre_mask]

    # Calculate accuracy
    correct = (genre_samples == genre_predictions).sum()
    total = len(genre_samples)
    accuracy = 100 * correct / total if total > 0 else 0

    per_genre_accuracy.append(accuracy)
    per_genre_counts.append(total)
    per_genre_correct.append(correct)

    print(f"  {genre_name:<12} {correct:>3}/{total:<3} = {accuracy:>6.2f}%")

# ==================== CONFUSION PAIRS ====================
print(f"\nMost confused genre pairs:")

# Find off-diagonal elements (confusions)
confusions = []
for i in range(len(GENRES)):
    for j in range(len(GENRES)):
        if i != j and cm[i, j] > 0:
            confusions.append({
                'true': GENRES[i],
                'predicted': GENRES[j],
                'count': cm[i, j],
                'percentage': cm_normalized[i, j]
            })

# Sort by count
confusions_sorted = sorted(confusions, key=lambda x: x['count'], reverse=True)

print(f"\nTop 10 confusions:")
for idx, conf in enumerate(confusions_sorted[:10], 1):
    print(f"  {idx:2}. {conf['true']:<12} → {conf['predicted']:<12} "
          f"{conf['count']:>3} times ({conf['percentage']:>5.1f}%)")

# ==================== PER-GENRE BAR CHART ====================
print(f"\nGenerating per-genre accuracy chart...")

# Sort genres by accuracy
sorted_indices = np.argsort(per_genre_accuracy)[::-1]  # Descending order
sorted_genres = [GENRES[i] for i in sorted_indices]
sorted_accuracies = [per_genre_accuracy[i] for i in sorted_indices]

# Create bar chart
plt.figure(figsize=(12, 6))
colors = ['#2E86AB' if acc >= test_acc else '#A23B72' for acc in sorted_accuracies]
bars = plt.bar(range(len(sorted_genres)), sorted_accuracies, color=colors, alpha=0.8, edgecolor='black')

# Add value labels on bars
for idx, (bar, acc) in enumerate(zip(bars, sorted_accuracies)):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
             f'{acc:.1f}%', ha='center', va='bottom', fontweight='bold', fontsize=10)

# Add average line
plt.axhline(y=test_acc, color='red', linestyle='--', linewidth=2, label=f'Overall Accuracy: {test_acc:.2f}%')

plt.xlabel('Genre', fontsize=14, fontweight='bold')
plt.ylabel('Accuracy (%)', fontsize=14, fontweight='bold')
plt.title('Per-Genre Classification Accuracy', fontsize=16, fontweight='bold')
plt.xticks(range(len(sorted_genres)), sorted_genres, rotation=45, ha='right')
plt.ylim(0, 105)
plt.legend(loc='lower left', fontsize=12)
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()

plt.savefig("figures/per_genre_accuracy.png", dpi=300, bbox_inches='tight')
print(f"✓ Per-genre accuracy chart saved to: figures/per_genre_accuracy.png")
plt.close()

# ==================== CLASSIFICATION REPORT ====================
print(f"\nFull Classification Report:")
print("=" * 80)
report = classification_report(y_true, y_pred, target_names=GENRES, digits=4)
print(report)

# Save report to file
with open("figures/classification_report.txt", "w") as f:
    f.write("Classification Report - Final Model\n")
    f.write("=" * 80 + "\n\n")
    f.write(f"Overall Test Accuracy: {test_acc:.2f}%\n\n")
    f.write(report)
    f.write("\n\nPer-Genre Accuracy:\n")
    f.write("-" * 80 + "\n")
    for genre_idx, genre_name in enumerate(GENRES):
        f.write(f"{genre_name:<12} {per_genre_correct[genre_idx]:>3}/{per_genre_counts[genre_idx]:<3} = {per_genre_accuracy[genre_idx]:>6.2f}%\n")

print(f"✓ Classification report saved to: figures/classification_report.txt")

# ==================== CONFIDENCE DISTRIBUTION ====================
print(f"\nGenerating confidence distribution...")

# Get confidence (max probability) for each prediction
confidences = probs.max(axis=1) * 100

# Separate correct and incorrect predictions
correct_mask = (y_pred == y_true)
correct_confidences = confidences[correct_mask]
incorrect_confidences = confidences[~correct_mask]

plt.figure(figsize=(12, 5))

# Subplot 1: Histogram
plt.subplot(1, 2, 1)
plt.hist(correct_confidences, bins=30, alpha=0.7, label='Correct', color='green', edgecolor='black')
plt.hist(incorrect_confidences, bins=30, alpha=0.7, label='Incorrect', color='red', edgecolor='black')
plt.xlabel('Confidence (%)', fontsize=12, fontweight='bold')
plt.ylabel('Count', fontsize=12, fontweight='bold')
plt.title('Prediction Confidence Distribution', fontsize=14, fontweight='bold')
plt.legend()
plt.grid(axis='y', alpha=0.3)

# Subplot 2: Box plot
plt.subplot(1, 2, 2)
box_data = [correct_confidences, incorrect_confidences]
bp = plt.boxplot(box_data, labels=['Correct', 'Incorrect'], patch_artist=True,
                 boxprops=dict(facecolor='lightblue', color='black'),
                 medianprops=dict(color='red', linewidth=2))
bp['boxes'][0].set_facecolor('lightgreen')
bp['boxes'][1].set_facecolor('lightcoral')
plt.ylabel('Confidence (%)', fontsize=12, fontweight='bold')
plt.title('Confidence by Prediction Result', fontsize=14, fontweight='bold')
plt.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig("figures/confidence_distribution.png", dpi=300, bbox_inches='tight')
print(f"✓ Confidence distribution saved to: figures/confidence_distribution.png")
plt.close()

print(f"\nConfidence Statistics:")
print(f"  Correct predictions:   mean={correct_confidences.mean():.2f}%, median={np.median(correct_confidences):.2f}%")
print(f"  Incorrect predictions: mean={incorrect_confidences.mean():.2f}%, median={np.median(incorrect_confidences):.2f}%")

# ==================== SUMMARY METRICS ====================
print(f"\n{'='*60}")
print(f"SUMMARY")
print(f"{'='*60}")

print(f"\nOverall Performance:")
print(f"  Test Accuracy: {test_acc:.2f}%")
print(f"  Correct: {(y_pred == y_true).sum()}/{len(y_true)}")

print(f"\nBest Performing Genres (Top 3):")
for idx in range(min(3, len(sorted_genres))):
    print(f"  {idx+1}. {sorted_genres[idx]:<12} {sorted_accuracies[idx]:.2f}%")

print(f"\nWorst Performing Genres (Bottom 3):")
for idx in range(max(0, len(sorted_genres)-3), len(sorted_genres)):
    offset = idx - (len(sorted_genres) - 3)
    print(f"  {offset+1}. {sorted_genres[idx]:<12} {sorted_accuracies[idx]:.2f}%")

print(f"\nTop Confusion Pairs:")
for idx, conf in enumerate(confusions_sorted[:3], 1):
    print(f"  {idx}. {conf['true']} → {conf['predicted']} ({conf['count']} times)")

print(f"\nGenerated Files:")
print(f"  ✓ figures/confusion_matrix.png")
print(f"  ✓ figures/per_genre_accuracy.png")
print(f"  ✓ figures/confidence_distribution.png")
print(f"  ✓ figures/classification_report.txt")

print(f"\nThese figures are ready for your presentation!")
print("=" * 60)
