# PowerPoint Presentation Outline
## Music Genre Classification Using Deep Learning

**Total Slides**: 12
**Recommended Time**: 12-15 minutes

---

## Slide 1: Title Slide

### Content:
```
Music Genre Classification Using Deep Learning

[Your Name]
[Course Name]
[University Name]
[Date]
```

### Visual:
- Clean title with music-related icon or waveform graphic
- Subtle background (music notes, spectrograms, etc.)

---

## Slide 2: Problem Statement & Motivation

### Title: **Automatic Music Genre Classification**

### Content:
**The Problem:**
- Manual music organization is time-consuming
- Streaming services need automatic classification
- Humans are subjective; algorithms can be consistent

**Our Goal:**
- Build a deep learning model to classify music into 10 genres
- Understand which architectures work best for audio
- Achieve high accuracy with efficient models

**Dataset:** GTZAN (1,000 songs, 10 genres, 30-second clips)

### Visual:
- Icons representing different genres (guitar for rock, piano for classical, etc.)
- Diagram showing: Audio → Model → Genre Label

---

## Slide 3: Dataset & Preprocessing

### Title: **GTZAN Dataset & Mel Spectrograms**

### Content:
**GTZAN Dataset:**
- 10 genres: blues, classical, country, disco, hiphop, jazz, metal, pop, reggae, rock
- 1,000 tracks (100 per genre)
- 30-second clips at 22050 Hz

**Data Split:**
- Training: 600 songs (60%)
- Validation: 200 songs (20%)
- Test: 200 songs (20%)

**Preprocessing Pipeline:**
1. Audio waveform → Mel spectrogram
2. 128 mel bands × 216 time steps
3. Log-scale (dB)
4. Normalization (mean=0, std=1)

### Visual:
- Image showing: Waveform → Spectrogram transformation
- Example mel spectrograms from different genres
- Data split pie chart

---

## Slide 4: Experiment 1 - Architecture Comparison

### Title: **Exp 1: Do CNNs Outperform MLPs?**

### Content:
**Question:** Which architecture is better for spectrograms?

**Hypothesis:** CNNs should preserve spatial structure better than MLPs

**Results:**

| Model | Parameters | Test Accuracy |
|-------|------------|---------------|
| MLP | ~14M | 58.42% |
| CNN | ~350K | **71.37%** |

**Improvement:** +12.94% with 40× fewer parameters!

**Why CNNs Win:**
- MLPs flatten input → lose spatial structure
- CNNs preserve frequency-time relationships
- Convolutional filters learn harmonic patterns

✓ **Confirmed:** Spatial structure is critical

### Visual:
- Side-by-side comparison: MLP architecture vs CNN architecture
- Bar chart showing accuracy comparison
- Highlight: CNN wins with fewer parameters

---

## Slide 5: Experiment 2 - Network Capacity

### Title: **Exp 2: How Many Filters Are Optimal?**

### Content:
**Question:** What network capacity balances performance and efficiency?

**Hypothesis:** Too few filters → underfitting, Too many → overfitting/OOM

**Results:**

| Model | Filters | Parameters | Test Acc | Status |
|-------|---------|------------|----------|--------|
| CNN-Small | [16,32,64] | 26K | 66.85% | ✓ |
| CNN-Medium | [32,64,128] | 102K | **70.70%** | ✓ Winner |
| CNN-Large | [64,128,256] | ~400K | — | ✗ OOM |

**Key Findings:**
- CNN-Medium wins: +3.85% over Small
- CNN-Large exceeded GPU memory (hardware limit)
- Generalization good: only 1.89% overfitting gap

✓ **Conclusion:** Medium capacity provides optimal tradeoff

### Visual:
- Bar chart showing accuracy vs model size
- Visual representation of filter counts
- GPU memory bar showing CNN-Large hitting limit

---

## Slide 6: Experiment 3 - Regularization

### Title: **Exp 3: Preventing Overfitting with Dropout**

### Content:
**Question:** How can we improve generalization?

**Hypothesis:** Regularization reduces overfitting gap

**Results:**

| Configuration | Test Acc | Overfitting Gap | vs Baseline |
|--------------|----------|-----------------|-------------|
| No Regularization | 69.54% | 7.97% | — |
| **Dropout 0.3** | **74.36%** | **2.60%** | **+4.82%** |
| Dropout 0.5 | 70.63% | 5.65% | +1.10% |
| L2 Only | 70.63% | 3.35% | +1.10% |
| Dropout 0.3 + L2 | 72.95% | 1.51% | +3.42% |

**Key Findings:**
- Baseline was severely overfitting (7.97% gap)
- Dropout 0.3 best: +4.82% improvement
- Too much dropout (0.5) causes underfitting
- Dropout > L2 for this task

✓ **Breakthrough:** Regularization critical for performance!

### Visual:
- Line graph showing overfitting gap reduction
- Bar chart comparing all regularization methods
- Highlight Dropout 0.3 as winner

---

## Slide 7: Experiment 4 - Vanishing Gradients

### Title: **Exp 4: Sigmoid vs ReLU in Deep Networks**

### Content:
**Question:** Does Sigmoid suffer from vanishing gradients?

**Hypothesis:** Sigmoid performance degrades with depth, ReLU maintains stability

**Results:**

| Depth | Sigmoid | ReLU | ReLU Advantage |
|-------|---------|------|----------------|
| 2 layers | 73.14% | 72.71% | -0.43% |
| 4 layers | 64.23% | 73.87% | **+9.64%** |
| 6 layers | **38.90%** | 72.83% | **+33.93%** |

**Why Sigmoid Fails:**
- Outputs saturate near 0 or 1 → gradients vanish
- Deep networks amplify the problem (gradient multiplication)
- 6-layer Sigmoid: catastrophic failure (38.90%)

**Why ReLU Succeeds:**
- Gradient = 1 for positive activations
- No saturation, maintains gradient flow

✓ **Vanishing gradient problem: CONFIRMED!**

### Visual:
- Line graph showing Sigmoid collapse vs ReLU stability across depths
- Diagram illustrating vanishing gradients
- Dramatic highlight of 6-layer Sigmoid failure

---

## Slide 8: Experiment 5 - Data Augmentation

### Title: **Exp 5: Can We Improve with Data Augmentation?**

### Content:
**Question:** Can synthetic data variations improve generalization?

**Hypothesis:** Augmentation reduces overfitting through data diversity

**Tested Augmentations:**
- Time Stretch (±10% tempo)
- Pitch Shift (±2 semitones)
- SpecAugment (time/frequency masking)
- Combined strategies

**Results:**

| Augmentation | Test Acc | Overfitting Gap | vs No Aug |
|--------------|----------|-----------------|-----------|
| **Pitch Shift** | **76.56%** | **1.37%** | **+1.71%** |
| No Augmentation | 74.85% | 2.41% | — |
| Time Stretch | 72.47% | 3.94% | -2.38% |
| SpecAugment | 72.77% | 3.87% | -2.08% |
| Combined | 71.86% | 4.25% | -2.99% |

**Key Discovery: Less is More!**
- Single pitch shift > combined augmentations
- Over-augmentation = over-regularization
- Best overfitting gap: 1.37% (lowest across all experiments)

✓ **Breakthrough:** Simple augmentation + dropout = optimal regularization!

### Visual:
- Bar chart comparing augmentation strategies
- Highlight pitch shift as clear winner
- Show overfitting gap reduction
- Visual example of pitch shift transformation

---

## Slide 9: Final Model Architecture

### Title: **Final Model: CNN-Medium + Dropout 0.3 + Pitch Shift**

### Content:
**Architecture:**
```
Input: Spectrogram (128 × 216)
     ↓
[Pitch Shift Augmentation during training]
     ↓
Conv Block 1: 32 filters → ReLU → MaxPool
Conv Block 2: 64 filters → ReLU → MaxPool
Conv Block 3: 128 filters → ReLU → MaxPool
     ↓
Adaptive Pooling → Flatten
     ↓
Dropout(0.3) → Dense(64) → ReLU
Dropout(0.3) → Dense(10)
     ↓
Output: 10 genre probabilities
```

**Specifications:**
- Parameters: 101,578
- Augmentation: Pitch Shift (±2 semitones)
- Optimizer: Adam (lr=0.001)
- Batch Size: 32
- Training: 40 epochs, early stopping (patience=12)

### Visual:
- Clean architecture diagram with boxes and arrows
- Layer dimensions annotated
- Highlight dropout layers and augmentation step
- Show pitch shift as pre-processing step

---

## Slide 10: Final Model Performance

### Title: **Final Results & Comparison**

### Content:
**Final Model Performance:**
- **Test Accuracy:** 76.56%
- Validation Accuracy: 77.93%
- Overfitting Gap: 1.37% (best across all experiments!)
- Training Time: ~10 minutes (T4 GPU)

**Improvement Over Baselines:**

| Model | Test Acc | Improvement |
|-------|----------|-------------|
| MLP Baseline | 58.42% | — |
| CNN Baseline | 71.37% | +12.94% |
| CNN-Medium (no reg) | 69.54% | +11.12% |
| CNN-Medium + Dropout 0.3 | 74.36% | +15.94% |
| **Final Model (+ Pitch Shift)** | **76.56%** | **+18.14%** |

**What Made It Work:**
1. CNNs preserve spatial structure (+12.94%)
2. Medium capacity avoids over/underfitting
3. Dropout 0.3 prevents overfitting (+4.82%)
4. ReLU enables effective training
5. Pitch shift augmentation boosts generalization (+2.20%)

### Visual:
- Large performance metric display (76.56%)
- Bar chart showing progression across all experiments (Exp1 → Exp2 → Exp3 → Exp5)
- Checkmarks for each successful design choice
- Highlight final +18.14% improvement

---

## Slide 11: Per-Genre Performance & Insights

### Title: **Where Does the Model Excel?**

### Content:
**Per-Genre Accuracy (Actual Results):**
- **Classical: 86.67%** (best - distinct orchestral patterns)
- **Jazz: 83.77%** (complex but identifiable)
- **Metal: 83.64%** (strong distinctive features)
- **Blues: 83.03%** (characteristic blues patterns)
- **Pop: 81.21%** (good despite genre overlap)
- **Reggae: 77.58%** (identifiable rhythm)
- **Hiphop: 75.76%** (distinctive beats)
- **Disco: 64.02%** (confuses with pop/reggae)
- **Country: 62.42%** (confuses with reggae)
- **Rock: 35.15%** (worst - confuses with pop/country)

**Top Confusion Pairs:**
1. Rock → Pop (42 times, 25.5%)
2. Rock → Country (33 times, 20%)
3. Pop → Hiphop (28 times, 17%)

**Key Insights:**
- Classical music easiest to classify (86.67%)
- Rock hardest due to stylistic overlap with pop/country
- Model confidence: 85% for correct, 61% for incorrect predictions
- Acoustic signatures matter more than genre labels

### Visual:
- Confusion matrix heatmap
- Bar chart of per-genre accuracy
- Highlight best/worst genres

---

## Slide 12: Conclusion & Future Work

### Title: **Key Takeaways & Next Steps**

### Content:
**Key Achievements:**
✓ 76.56% test accuracy on GTZAN dataset
✓ Systematic experimental methodology (5 experiments)
✓ Validated 5 theoretical concepts:
  1. CNNs >> MLPs for spatial data
  2. Medium capacity optimal
  3. Dropout highly effective
  4. Vanishing gradient problem is real
  5. Data augmentation improves generalization

**Theoretical Insights:**
- Architecture choice matters more than parameter count
- Regularization critical when model capacity is high
- Activation functions affect trainability in deep networks
- Simple augmentation > complex combinations (less is more)

**Future Improvements:**
1. **Transfer Learning** (pre-trained audio models) → +5-10% expected
2. **Ensemble Methods** (combine multiple models) → +2-3% expected
3. **Advanced Architectures** (ResNet, Attention) → +3-7% expected
4. **Additional Augmentations** (mixup, cutout) → +1-2% expected

**Final Thoughts:**
- Achieved strong performance with efficient model (101K params)
- Demonstrated systematic experimental approach
- Code and models available for reproduction

### Visual:
- Summary checklist with checkmarks
- Future work roadmap diagram
- Final "Thank You" or Q&A prompt

---

## Presentation Tips

### Timing Guidelines:
- Slide 1: 30 seconds
- Slides 2-3: 1 minute each (2 min total)
- Slides 4-8: 1.5 minutes each (7.5 min total)
- Slides 9-10: 1 minute each (2 min total)
- Slide 11: 1 minute
- Slide 12: 1 minute
- **Total: 14 minutes** (leaves time for questions)

### Presentation Style:
1. **Start strong**: Clear problem statement
2. **Tell a story**: Each experiment builds on the previous
3. **Show, don't just tell**: Use visuals for every claim
4. **Highlight discoveries**: Emphasize surprising results (Exp4 vanishing gradients, Exp5 less-is-more!)
5. **End with impact**: What we learned and why it matters

### Visual Design:
- **Consistent color scheme** (e.g., blues/greens for professional look)
- **Large fonts** (minimum 20pt for body text)
- **One main point per slide**
- **Graphs over tables** when possible
- **Highlight key numbers** in bold or color

### Practice Points:
- Explain what spectrograms are (many won't know)
- Be ready to explain "overfitting" and "dropout"
- Practice transitions between experiments
- Time yourself to stay within 12 minutes
- Prepare for questions about:
  - Why these specific genres?
  - How does dropout work?
  - Could you try other datasets?
  - Real-world applications?

---

## Additional Slides (Backup)

Keep these ready in case of questions:

### Backup Slide A: Training Curves
- Show loss and accuracy over epochs
- Demonstrate convergence
- Show early stopping in action

### Backup Slide B: Detailed Architecture
- Full architecture with all layer dimensions
- Parameter count breakdown
- Computational cost analysis

### Backup Slide C: Related Work
- Other approaches to music classification
- State-of-the-art results
- How our work compares

### Backup Slide D: Limitations
- Dataset size (1,000 songs is small)
- Genre definitions are subjective
- 30-second clips may not capture full song
- Model trained on one dataset only

---

## Creating the Slides

### Recommended Tools:
1. **Microsoft PowerPoint** (most common)
2. **Google Slides** (collaborative, cloud-based)
3. **Beamer (LaTeX)** (for academic presentations)
4. **Keynote** (Mac users)

### Color Scheme Suggestions:
- **Professional Blue**: #2E86AB (primary), #A23B72 (accent), #F18F01 (highlight)
- **Academic Green**: #2D6A4F (primary), #52B788 (accent), #081C15 (text)
- **Modern Purple**: #6A4C93 (primary), #8D99AE (accent), #EDF2F4 (background)

### Fonts:
- **Titles**: Montserrat, Helvetica, or Arial Bold (24-32pt)
- **Body**: Open Sans, Calibri, or Arial (18-24pt)
- **Code**: Consolas or Courier New (14-16pt)

### Visual Assets Needed:
1. Architecture diagrams (boxes and arrows)
2. Bar charts (accuracy comparisons)
3. Line graphs (training curves, depth comparison)
4. Confusion matrix heatmap
5. Icons (music notes, genres, checkmarks)
6. Example spectrograms

### Tools for Visuals:
- **Charts**: Excel, Google Sheets, Matplotlib
- **Diagrams**: PowerPoint shapes, draw.io, Lucidchart
- **Icons**: Flaticon, Icons8, Font Awesome
- **Images**: GTZAN samples, generated spectrograms

---

## Final Checklist

Before presenting, ensure you have:
- [ ] All 12 slides completed
- [ ] Consistent design and fonts
- [ ] All visuals are clear and readable
- [ ] Numbers match the documentation (76.56% final test accuracy)
- [ ] Transitions are smooth
- [ ] Practiced timing (12-15 minutes)
- [ ] Backup slides prepared
- [ ] Demo ready (run.py working) - optional
- [ ] Printed handout or PDF backup
- [ ] Questions & answers prepared

Good luck with your presentation! 🎵🎓
