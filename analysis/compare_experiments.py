"""
Analysis Script: Compare All Experiments
Generates plots and tables for the project report
"""

import pandas as pd
import matplotlib.pyplot as plt
import os

# ==================== CONFIGURATION ====================
LOG_DIR = "../experiments/logs"
OUTPUT_DIR = "plots"

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 60)
print("EXPERIMENTAL RESULTS ANALYSIS")
print("=" * 60)

# ==================== LOAD RESULTS ====================
print("\nLoading experiment results...")

# Experiment 2: Depth & Activation
exp2_file = os.path.join(LOG_DIR, "exp2_depth_activation.csv")
if os.path.exists(exp2_file):
    df_exp2 = pd.read_csv(exp2_file)
    print(f"✓ Loaded Experiment 2: {len(df_exp2)} models")
else:
    print(f"✗ Experiment 2 results not found at {exp2_file}")
    df_exp2 = None

# Experiment 3: Regularization
exp3_file = os.path.join(LOG_DIR, "exp3_regularization.csv")
if os.path.exists(exp3_file):
    df_exp3 = pd.read_csv(exp3_file)
    print(f"✓ Loaded Experiment 3: {len(df_exp3)} models")
else:
    print(f"✗ Experiment 3 results not found at {exp3_file}")
    df_exp3 = None

# ==================== EXPERIMENT 2 PLOTS ====================
if df_exp2 is not None:
    print("\n" + "=" * 60)
    print("EXPERIMENT 2: DEPTH & ACTIVATION ANALYSIS")
    print("=" * 60)

    # Plot 1: Activation comparison across depths
    plt.figure(figsize=(10, 6))

    for activation in df_exp2['activation'].unique():
        subset = df_exp2[df_exp2['activation'] == activation]
        plt.plot(subset['depth'], subset['final_val_acc'],
                marker='o', linewidth=2, markersize=8, label=activation)

    plt.xlabel('Network Depth (Number of Conv Blocks)', fontsize=12)
    plt.ylabel('Validation Accuracy (%)', fontsize=12)
    plt.title('Effect of Network Depth on Different Activation Functions', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.xticks(df_exp2['depth'].unique())

    plot_path = os.path.join(OUTPUT_DIR, "exp2_depth_activation.png")
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved plot: {plot_path}")
    plt.close()

    # Plot 2: Bar chart comparison
    plt.figure(figsize=(12, 6))

    x = range(len(df_exp2))
    bars = plt.bar(x, df_exp2['final_val_acc'],
                   color=['#e74c3c' if act == 'Sigmoid' else '#3498db'
                          for act in df_exp2['activation']])

    plt.xlabel('Model Configuration', fontsize=12)
    plt.ylabel('Validation Accuracy (%)', fontsize=12)
    plt.title('Comparison of All Depth-Activation Configurations', fontsize=14, fontweight='bold')
    plt.xticks(x, df_exp2['model'], rotation=45, ha='right')
    plt.grid(True, axis='y', alpha=0.3)

    # Add value labels on bars
    for i, bar in enumerate(bars):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}%', ha='center', va='bottom', fontsize=9)

    plot_path = os.path.join(OUTPUT_DIR, "exp2_bar_comparison.png")
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved plot: {plot_path}")
    plt.close()

    # Summary table
    print("\nExperiment 2 Summary:")
    print(df_exp2.to_string(index=False))

# ==================== EXPERIMENT 3 PLOTS ====================
if df_exp3 is not None:
    print("\n" + "=" * 60)
    print("EXPERIMENT 3: REGULARIZATION ANALYSIS")
    print("=" * 60)

    # Plot 1: Train vs Val Accuracy (showing overfitting)
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))

    x = range(len(df_exp3))
    width = 0.35

    bars1 = ax.bar([i - width/2 for i in x], df_exp3['final_train_acc'],
                   width, label='Train Accuracy', color='#2ecc71', alpha=0.8)
    bars2 = ax.bar([i + width/2 for i in x], df_exp3['final_val_acc'],
                   width, label='Validation Accuracy', color='#3498db', alpha=0.8)

    ax.set_xlabel('Regularization Strategy', fontsize=12)
    ax.set_ylabel('Accuracy (%)', fontsize=12)
    ax.set_title('Train vs Validation Accuracy: Effect of Regularization', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(df_exp3['model'], rotation=15, ha='right')
    ax.legend(fontsize=11)
    ax.grid(True, axis='y', alpha=0.3)

    # Add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.1f}%', ha='center', va='bottom', fontsize=8)

    plot_path = os.path.join(OUTPUT_DIR, "exp3_train_val_comparison.png")
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved plot: {plot_path}")
    plt.close()

    # Plot 2: Overfitting Gap
    plt.figure(figsize=(10, 6))

    colors = ['#e74c3c' if gap > 10 else '#2ecc71' for gap in df_exp3['overfitting_gap']]
    bars = plt.bar(range(len(df_exp3)), df_exp3['overfitting_gap'], color=colors, alpha=0.8)

    plt.xlabel('Regularization Strategy', fontsize=12)
    plt.ylabel('Overfitting Gap (Train Acc - Val Acc) %', fontsize=12)
    plt.title('Overfitting Gap Analysis', fontsize=14, fontweight='bold')
    plt.xticks(range(len(df_exp3)), df_exp3['model'], rotation=15, ha='right')
    plt.axhline(y=10, color='orange', linestyle='--', linewidth=2, label='Overfitting Threshold (10%)')
    plt.grid(True, axis='y', alpha=0.3)
    plt.legend(fontsize=11)

    # Add value labels
    for i, bar in enumerate(bars):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}%', ha='center', va='bottom', fontsize=9)

    plot_path = os.path.join(OUTPUT_DIR, "exp3_overfitting_gap.png")
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved plot: {plot_path}")
    plt.close()

    # Summary table
    print("\nExperiment 3 Summary:")
    print(df_exp3.to_string(index=False))

# ==================== SUMMARY REPORT ====================
print("\n" + "=" * 60)
print("SUMMARY REPORT FOR PROJECT")
print("=" * 60)

if df_exp2 is not None:
    print("\n1. SPATIAL INVARIANCE (Experiment 1 - assumed CNN > MLP)")
    print("   Expected: CNN exploits spatial patterns in spectrograms")

    print("\n2. VANISHING GRADIENT PROBLEM (Experiment 2)")
    relu_results = df_exp2[df_exp2['activation'] == 'ReLU']['final_val_acc'].values
    sigmoid_results = df_exp2[df_exp2['activation'] == 'Sigmoid']['final_val_acc'].values

    if len(relu_results) > 0 and len(sigmoid_results) > 0:
        avg_relu = relu_results.mean()
        avg_sigmoid = sigmoid_results.mean()
        print(f"   Average ReLU accuracy: {avg_relu:.2f}%")
        print(f"   Average Sigmoid accuracy: {avg_sigmoid:.2f}%")
        print(f"   Difference: {avg_relu - avg_sigmoid:+.2f}%")

        if avg_relu > avg_sigmoid:
            print("   ✓ Confirmed: ReLU mitigates vanishing gradients")

if df_exp3 is not None:
    print("\n3. REGULARIZATION FOR GENERALIZATION (Experiment 3)")
    baseline = df_exp3[df_exp3['model'].str.contains('Baseline')].iloc[0]
    best_reg = df_exp3[df_exp3['model'] != baseline['model']].loc[df_exp3['final_val_acc'].idxmax()]

    print(f"   Baseline overfitting gap: {baseline['overfitting_gap']:.2f}%")
    print(f"   Best regularization: {best_reg['model']}")
    print(f"   Regularized gap: {best_reg['overfitting_gap']:.2f}%")
    print(f"   Gap reduction: {baseline['overfitting_gap'] - best_reg['overfitting_gap']:.2f}%")
    print(f"   Val accuracy improvement: {best_reg['final_val_acc'] - baseline['final_val_acc']:+.2f}%")

    if best_reg['overfitting_gap'] < baseline['overfitting_gap']:
        print("   ✓ Confirmed: Regularization improves generalization")

print("\n" + "=" * 60)
print("PLOTS GENERATED:")
print("=" * 60)
for plot_file in os.listdir(OUTPUT_DIR):
    if plot_file.endswith('.png'):
        print(f"  - {os.path.join(OUTPUT_DIR, plot_file)}")

print("\n" + "=" * 60)
print("ANALYSIS COMPLETE")
print("Use these plots and tables in your project report!")
print("=" * 60)