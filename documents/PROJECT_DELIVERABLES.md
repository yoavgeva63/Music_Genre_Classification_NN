# Project Deliverables - Music Genre Classification

This document outlines all deliverables required for the university assignment.

---

## Overview

You need to submit:
1. **PowerPoint Presentation** (11 slides)
2. **Python Code** (all experiment files + final model)
3. **run.py Script** (for demo/inference)
4. **README.md** (code documentation)

---

## Deliverable 1: PowerPoint Presentation (11 Slides)

### Suggested Slide Structure:

#### Slide 1: Title Slide
- Project title: "Music Genre Classification Using Deep Learning"
- Your name, course, date
- Brief subtitle: "CNN-based approach on GTZAN dataset"

#### Slide 2: Problem Statement
- **Problem**: Automatic music genre classification
- **Dataset**: GTZAN (10 genres, 100 songs each)
- **Input**: Mel spectrograms (128 × 216)
- **Output**: Genre prediction (10 classes)

#### Slide 3: Dataset & Preprocessing
- GTZAN dataset overview
- Train/Val/Test split: 600/200/200 songs
- Preprocessing pipeline:
  - Audio → Mel spectrogram
  - Normalization (mean=0, std=1)
  - Shape: (128, 216) - frequency × time

#### Slide 4: Experiment 1 - Architecture Comparison
- **Question**: MLP vs CNN?
- **Results**:
  - MLP: 58.42% test accuracy (14M params)
  - CNN: 71.37% test accuracy (350K params)
- **Conclusion**: CNNs preserve spatial structure → **+12.94% improvement**

#### Slide 5: Experiment 2 - Network Capacity
- **Question**: How many filters?
- **Results**:
  - CNN-Small [16,32,64]: 66.85% (26K params)
  - CNN-Medium [32,64,128]: 70.70% (102K params)
  - CNN-Large [64,128,256]: OOM (GPU limit)
- **Conclusion**: Medium capacity optimal for hardware

#### Slide 6: Experiment 3 - Regularization
- **Question**: How to prevent overfitting?
- **Results**:
  - No Regularization: 69.54% test, 7.97% gap
  - Dropout 0.3: **74.36% test, 2.60% gap**
  - Dropout 0.5: 70.63% test
  - Combined (Dropout + L2): 72.95% test
- **Conclusion**: Dropout 0.3 dramatically reduces overfitting → **+4.82% improvement**

#### Slide 7: Final Model Architecture
```
Input: Spectrogram (128 × 216)
     ↓
Conv Block 1: [32 filters] → ReLU → MaxPool
     ↓
Conv Block 2: [64 filters] → ReLU → MaxPool
     ↓
Conv Block 3: [128 filters] → ReLU → MaxPool
     ↓
Adaptive Pooling → Flatten
     ↓
Dropout (0.3) → Dense (64) → ReLU
     ↓
Dropout (0.3) → Dense (10)
     ↓
Output: 10 genre probabilities
```
- **Parameters**: 101,578
- **Optimizer**: Adam (lr=0.001)
- **Training**: 40 epochs, early stopping (patience=12)

#### Slide 8: Final Model Performance
- **Test Accuracy**: 74.36%
- **Validation Accuracy**: 76.96%
- **Overfitting Gap**: 2.60% (excellent generalization)
- **Parameters**: 101,578 (efficient)

**Comparison to Baseline**:
- vs MLP: +15.94%
- vs CNN (no regularization): +4.82%
- vs CNN-Small: +7.51%

#### Slide 9: Per-Genre Performance
[Table showing accuracy for each genre]
- Include confusion matrix visualization
- Highlight best/worst performing genres
- Discuss why certain genres are harder (e.g., rock vs metal similarity)

#### Slide 10: Key Insights & Theoretical Validation
**What We Learned**:
1. **CNNs >> MLPs** for spectrograms (spatial structure matters)
2. **Medium capacity** provides optimal bias-variance tradeoff
3. **Dropout 0.3** is highly effective at preventing overfitting
4. **Baseline was overfitting** (7.97% gap) - regularization crucial

**Theoretical Validation**:
- ✓ Convolutional filters learn harmonic patterns
- ✓ Dropout forces robust feature learning
- ✓ Parameter efficiency: 40x fewer params than MLP

#### Slide 11: Conclusion & Future Work
**Achievements**:
- Final model: 74.36% test accuracy
- Systematic experimental methodology
- Strong generalization (2.60% overfitting gap)

**Future Improvements**:
- Data augmentation (time/pitch shifting, SpecAugment)
- Transfer learning (pre-trained audio models)
- Ensemble methods
- Advanced architectures (ResNet-style, attention)

Expected potential gains: ~5-10% improvement

---

## Deliverable 2: Python Code

### Files to Submit:

```
music_classification_model/
├── README.md                          ← Documentation
├── run.py                             ← Inference script (demo)
├── utils.py                           ← Shared utilities
├── data/
│   └── GTZAN_tensor_data.pt          ← Dataset (if size permits)
├── models/
│   └── final_best_model.pth          ← Trained final model
├── experiments/
│   ├── exp1_architecture.py          ← MLP vs CNN
│   ├── exp2_network_width.py         ← Small/Medium/Large
│   ├── exp3_regularization.py        ← Dropout + L2
│   └── exp4_depth_activation.py      ← (Optional) Depth study
├── experiments/logs/
│   ├── exp1_architecture.csv         ← All experiment results
│   ├── exp2_network_width.csv
│   ├── exp3_regularization.csv
│   └── results_individual/           ← Individual model results
│       ├── exp2_cnn_small.csv
│       ├── exp2_cnn_medium.csv
│       └── ... (all model results)
└── documents/
    ├── EXPERIMENT_RESULTS_COMPARISON.md  ← Final model selection rationale
    └── ... (other documentation)
```

### What Each File Does:

**run.py**:
- Loads final trained model
- Takes audio file path as input
- Predicts genre and displays probabilities
- Example usage: `python run.py path/to/song.wav`

**utils.py**:
- Shared functions used across all experiments
- Data loading, normalization, device setup
- GPU memory management
- Result saving utilities

**experiments/*.py**:
- Self-contained experiment scripts
- Each can be run independently
- Saves results to CSV files
- Fully documented with theory and rationale

**models/final_best_model.pth**:
- Trained CNN-Medium + Dropout 0.3
- State dict + metadata (architecture, hyperparams, performance)
- Can be loaded with `torch.load()`

---

## Deliverable 3: run.py Script

### Purpose:
Demonstrate trained model making predictions on new audio files.

### Required Functionality:

```python
# Example usage:
python run.py path/to/song.wav
# Output:
# Predicted Genre: rock
# Confidence: 87.3%
#
# All Probabilities:
#   rock:       87.3%
#   metal:       8.1%
#   blues:       2.4%
#   ...
```

### What run.py Should Do:

1. **Load the trained model** from `models/final_best_model.pth`
2. **Accept audio file path** as command-line argument
3. **Preprocess audio**:
   - Convert to mel spectrogram (128 × 216)
   - Normalize (mean=0, std=1)
4. **Make prediction**:
   - Run through model
   - Get softmax probabilities
5. **Display results**:
   - Top prediction with confidence
   - All genre probabilities (sorted)
   - Optional: visualization of spectrogram

### Implementation Notes:
- Should handle different audio formats (wav, mp3)
- Error handling for invalid files
- Clear user instructions
- Can use librosa for audio loading

---

## Deliverable 4: README.md

### Required Sections:

#### 1. Project Overview
- Brief description of the project
- Dataset used (GTZAN)
- Final model performance summary

#### 2. Installation & Requirements
```bash
pip install torch torchaudio librosa numpy pandas
```
- Python version (e.g., 3.8+)
- GPU optional but recommended

#### 3. Dataset Setup
- Where to download GTZAN dataset
- Expected folder structure
- How to prepare `GTZAN_tensor_data.pt`

#### 4. Code Organization
```
music_classification_model/
├── run.py              # Inference script
├── utils.py            # Shared utilities
├── experiments/        # All experiments
└── models/             # Trained models
```
Brief explanation of each file's purpose

#### 5. Running Experiments
```bash
# Experiment 1: Architecture comparison
python experiments/exp1_architecture.py

# Experiment 2: Network width
python experiments/exp2_network_width.py

# Experiment 3: Regularization
python experiments/exp3_regularization.py
```
- Instructions for each experiment
- Expected output locations
- How to view results

#### 6. Using the Trained Model
```bash
python run.py path/to/audio/file.wav
```
- How to use run.py
- Example inputs/outputs
- Supported audio formats

#### 7. Final Model Details
- Architecture: CNN [32, 64, 128] + Dropout 0.3
- Test Accuracy: 74.36%
- Parameters: 101,578
- Training time: ~X minutes on T4 GPU

#### 8. Experiment Results Summary
- Link to `documents/EXPERIMENT_RESULTS_COMPARISON.md`
- Brief summary of key findings:
  - Exp1: CNN >> MLP (+12.94%)
  - Exp2: Medium capacity optimal
  - Exp3: Dropout 0.3 best (+4.82%)

#### 9. References
- GTZAN dataset paper
- PyTorch documentation
- Relevant papers on audio classification

---

## Additional Deliverables (Optional but Helpful)

### 1. Confusion Matrix
- Visualize per-genre performance
- Identify common misclassifications
- Can be generated from final model evaluation

### 2. Training Curves
- Loss vs epochs
- Validation accuracy vs epochs
- Shows convergence and overfitting behavior

### 3. Model Architecture Diagram
- Visual representation of CNN layers
- Can be created with tools like:
  - torchviz
  - draw.io
  - PowerPoint shapes

### 4. Demo Video (Optional)
- Screen recording showing:
  - Running an experiment
  - Using run.py to classify songs
  - Viewing results
- 2-3 minutes max
- Can be helpful for presentation

---

## Timeline for Completing Deliverables

### Phase 1: Finalize Experiments (1-2 hours)
- ✅ Exp1 complete (MLP vs CNN)
- ✅ Exp2 complete (Network width)
- ✅ Exp3 complete (Regularization)
- ⏳ Exp4 optional (Depth & activation) - ready but not run

### Phase 2: Train Final Model (30 mins)
- Train CNN-Medium + Dropout 0.3 from scratch
- Save as `final_best_model.pth`
- Document training time and final metrics

### Phase 3: Create run.py (1 hour)
- Implement inference pipeline
- Test with sample audio files
- Add error handling and documentation

### Phase 4: Generate Metrics (30 mins)
- Run final model on test set
- Generate confusion matrix
- Calculate per-genre accuracy
- Save visualizations for presentation

### Phase 5: Write README (1 hour)
- Document all sections
- Test all commands work
- Add clear installation instructions

### Phase 6: Create Presentation (2-3 hours)
- Fill in all 11 slides
- Add visualizations (confusion matrix, architecture diagram)
- Add per-genre performance table
- Practice presentation flow

**Total estimated time: 6-8 hours**

---

## Current Status

### Completed ✅
- ✅ Experiment 1 (MLP vs CNN)
- ✅ Experiment 2 (Network width)
- ✅ Experiment 3 (Regularization)
- ✅ Experiment results comparison document
- ✅ All experiment code Colab-ready
- ✅ Final model architecture selected

### Pending ⏳
- ⏳ Experiment 4 (optional - code ready, not run)
- ⏳ Train final model from scratch
- ⏳ Create run.py
- ⏳ Generate confusion matrix & per-genre metrics
- ⏳ Write README.md
- ⏳ Create PowerPoint presentation

---

## Next Immediate Steps

**Option A: Skip Exp4, Focus on Deliverables (RECOMMENDED)**
1. Train final model from scratch
2. Create run.py
3. Generate presentation metrics
4. Write README
5. Create slides

**Option B: Include Exp4, Then Deliverables**
1. Run Exp4 (depth & activation study)
2. Update comparison document with Exp4 results
3. Then follow Option A steps

**Decision Point**: Do you want to run Exp4 for educational value, or proceed directly to deliverables?

---

## Questions to Consider

Before proceeding, consider:

1. **Time available**: How much time do you have until submission?
2. **Exp4 value**: Is demonstrating vanishing gradient problem important for your grade?
3. **Presentation focus**: Will you emphasize experimental methodology or final results?
4. **Code demo**: Will you need to demonstrate run.py during presentation?

These answers will help determine whether to run Exp4 or proceed directly to deliverables.
