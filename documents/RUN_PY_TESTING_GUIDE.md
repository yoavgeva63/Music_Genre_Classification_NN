# run.py Testing Guide
## How to Test Your Music Genre Classification Model

**Last Updated**: December 18, 2024

---

## 🎵 What Does run.py Do?

The `run.py` script:
1. Loads your trained model (`models/final_best_model.pth`)
2. Takes an audio file (`.wav`, `.mp3`, etc.) as input
3. Converts it to a mel spectrogram
4. Predicts the music genre
5. Shows confidence scores for all 10 genres

**Expected Output**:
- Top predicted genre with confidence percentage
- Top 3 predictions with visual bars
- All 10 genre probabilities

---

## 📋 Prerequisites

### Python Packages Required:
```bash
pip install torch librosa numpy
```

### Files Needed:
- ✅ `run.py` (your inference script)
- ✅ `models/final_best_model.pth` (your trained model)
- 🎵 Audio file to test (`.wav` or `.mp3`)

---

## 🖥️ Usage Methods

### Method 1: Local Computer (Windows/Mac/Linux)

```bash
# Navigate to your project directory
cd path/to/music_clasification_model

# Run with an audio file
python run.py path/to/audio/file.wav
```

**Example**:
```bash
python run.py samples/test_rock.wav
python run.py "C:/Music/my_song.mp3"
```

---

### Method 2: Google Colab ⭐ (Recommended for Testing)

#### Step-by-Step Colab Setup:

**1. Mount Google Drive**:
```python
from google.colab import drive
drive.mount('/gdrive')
```

**2. Navigate to your project**:
```python
%cd /gdrive/MyDrive/music_clasification_model
```

**3. Install dependencies** (if needed):
```python
!pip install librosa
```

**4. Upload a test audio file**:
```python
from google.colab import files
uploaded = files.upload()
# This opens a file dialog to upload an audio file
```

**5. Run inference**:
```python
# Option A: If you uploaded a file
!python run.py uploaded_file.wav

# Option B: Use a file from Google Drive
!python run.py /gdrive/MyDrive/Music/test_song.mp3

# Option C: Use one of the GTZAN test files (if you have them)
!python run.py Data/GTZAN/genres/rock/rock.00099.wav
```

---

## 🧪 Testing Scenarios

### Scenario 1: Test with Known Genre
Test with a song where you know the genre to verify accuracy.

**Example Output**:
```
Using device: cuda
Loading model from: models/final_best_model.pth
✓ Model loaded successfully

Model Info:
  architecture: CNN-Medium [32, 64, 128] + Dropout 0.3 + Pitch Shift
  test_accuracy: 73.26
  parameters: 101578

Processing audio: samples/rock_song.wav
✓ Mel spectrogram computed: (128, 1292)
✓ Preprocessed to shape: torch.Size([1, 1, 128, 216])

============================================================
PREDICTION RESULTS
============================================================

🎵 Predicted Genre: ROCK
   Confidence: 87.45%

📊 Top 3 Predictions:
   1. rock          87.45%  ███████████████████████████████████████████
   2. metal          8.23%  ████
   3. pop            2.15%  █

📈 All Genre Probabilities:
   rock          87.45%  ▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪
   metal          8.23%  ▪▪▪▪
   pop            2.15%  ▪
   country        0.98%
   blues          0.45%
   classical      0.32%
   jazz           0.21%
   hiphop         0.12%
   disco          0.06%
   reggae         0.03%

============================================================
```

---

### Scenario 2: Test with Different Genres

Test multiple audio files from different genres:

```bash
# Test each genre
python run.py samples/blues_sample.wav
python run.py samples/classical_sample.wav
python run.py samples/jazz_sample.wav
```

**Expected**: Model should correctly identify most genres, especially:
- ✅ Classical (86.67% accuracy)
- ✅ Jazz (83.77% accuracy)
- ✅ Metal (83.64% accuracy)

---

### Scenario 3: Test Edge Cases

Test challenging scenarios:

```bash
# Short audio clip (< 30 seconds)
python run.py samples/short_clip.wav

# Low quality audio
python run.py samples/low_quality.mp3

# Ambiguous genre (rock-pop crossover)
python run.py samples/pop_rock_mix.wav
```

**Expected**:
- Short clips: Will be padded automatically
- Low quality: May have lower confidence
- Ambiguous: May show multiple genres with similar probabilities

---

## 🔍 How It Works (Technical)

### Step 1: Audio → Mel Spectrogram
```python
# Loads 30 seconds of audio at 22050 Hz
y, sr = librosa.load(audio_path, sr=22050, duration=30)

# Converts to mel spectrogram (128 mel bands)
mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)

# Converts to log scale (dB)
mel_spec_db = librosa.power_to_db(mel_spec)
```

**Result**: `(128, ~1292)` spectrogram

---

### Step 2: Preprocessing
```python
# Resize to 216 time steps (pad or crop)
if width < 216:
    mel_spec = pad(mel_spec)  # Pad with zeros
else:
    mel_spec = mel_spec[:, :216]  # Crop

# Normalize (mean=-41.26, std=15.41)
mel_spec_normalized = (mel_spec - mean) / std

# Add batch + channel dimensions: (1, 1, 128, 216)
```

---

### Step 3: Model Inference
```python
# Pass through CNN
outputs = model(input_tensor)  # Shape: (1, 10)

# Apply softmax to get probabilities
probabilities = softmax(outputs)  # Sum = 100%

# Get top prediction
predicted_genre = GENRES[argmax(probabilities)]
```

---

## 🎯 Expected Performance

Based on your final model (73.26% test accuracy):

### High Confidence Predictions (>80%):
- Classical music
- Jazz
- Metal
- Blues

### Moderate Confidence (60-80%):
- Pop
- Reggae
- Hiphop
- Disco
- Country

### Challenging (may confuse):
- **Rock** → Often confused with pop or country
  - Model accuracy for rock: 35.15%
  - Common confusion: Rock → Pop

---

## 🐛 Troubleshooting

### Error: "Model file not found"
**Solution**: Train the final model first
```bash
python experiments/train_final_model.py
```

---

### Error: "No module named 'librosa'"
**Solution**: Install librosa
```bash
pip install librosa
```

---

### Error: "Audio file not found"
**Solution**: Check the file path
```bash
# Use absolute path
python run.py C:/full/path/to/audio.wav

# Or use quotes for paths with spaces
python run.py "C:/My Music/song.wav"
```

---

### Warning: Low confidence predictions
**Possible reasons**:
1. **Audio quality** - Try higher quality audio
2. **Genre ambiguity** - Some songs genuinely span multiple genres
3. **Not in training data** - Model trained on GTZAN, may not recognize subgenres
4. **Short clips** - Use at least 30 seconds for best results

---

## 📊 Interpreting Results

### Confidence Levels:

| Confidence | Interpretation |
|------------|----------------|
| **>80%** | High confidence - very likely correct |
| **60-80%** | Good confidence - likely correct |
| **40-60%** | Moderate - genre has some characteristics |
| **<40%** | Low confidence - uncertain or mixed genre |

### Multiple High Probabilities:
If 2-3 genres have similar probabilities (e.g., rock: 45%, pop: 42%, country: 8%):
- Song may be a **genre crossover**
- Model is identifying features from multiple genres
- This is actually **good** - shows nuanced understanding

---

## 🧪 Recommended Test Cases

### 1. Classical Music
**Expected**: >85% confidence
**Why**: Distinct orchestral patterns, easiest to classify

### 2. Rock Music
**Expected**: 35-60% confidence (challenging)
**Why**: Often confused with pop/country
**Note**: This is a known limitation documented in your report

### 3. Jazz
**Expected**: >80% confidence
**Why**: Complex but identifiable improvisations

### 4. Hip-hop
**Expected**: 70-80% confidence
**Why**: Distinctive beat patterns

---

## 💡 Pro Tips

### Tip 1: Use Good Quality Audio
- **Format**: WAV or high-quality MP3
- **Sample rate**: 22050 Hz or higher
- **Duration**: At least 30 seconds

### Tip 2: Test with Known Samples
Download sample tracks from:
- GTZAN dataset (if you have access)
- Free music archives
- Your own music collection

### Tip 3: Compare with Expected Performance
Your model's per-genre accuracy:
- Classical: 86.67% ✅
- Jazz: 83.77% ✅
- Metal: 83.64% ✅
- Rock: 35.15% ⚠️ (known issue)

### Tip 4: Document Interesting Cases
For your presentation, note:
- Songs where model was very confident and correct
- Songs where model confused genres (interesting failures)
- Songs with mixed genre characteristics

---

## 📝 Testing Checklist

Before your presentation, test:
- [ ] At least one song from each of the 10 genres
- [ ] At least 3 high-quality audio files
- [ ] At least 1 ambiguous genre (rock/pop crossover)
- [ ] Verify model loads without errors
- [ ] Check that predictions make sense
- [ ] Screenshot interesting predictions for presentation

---

## 🎬 Demo for Presentation

**Quick Demo Script** (30 seconds):

```bash
# Show the command
python run.py samples/jazz_sample.wav

# Explain while it runs:
"The model converts the audio to a mel spectrogram,
processes it through our CNN,
and predicts the genre with confidence scores."

# Point out the results:
"As you can see, it correctly identifies this as jazz
with 84% confidence, which aligns with our
83.77% test accuracy for jazz."
```

---

## 📚 Additional Resources

### Where to Get Test Audio Files:

1. **Free Music Archive** (https://freemusicarchive.org)
   - Legal, free downloads
   - Multiple genres
   - Good quality

2. **GTZAN Dataset** (if you have access)
   - Use test samples you didn't train on
   - Ground truth labels available

3. **Your Own Music**
   - Personal collection
   - Know the genres
   - Relatable for audience

---

## ✅ Summary

**run.py is ready for both local and Colab use!**

**To test on Colab**:
1. Mount Drive → `drive.mount('/gdrive')`
2. Navigate → `%cd /gdrive/MyDrive/music_clasification_model`
3. Upload audio → `files.upload()`
4. Run → `!python run.py filename.wav`

**Expected**: Clear genre prediction with confidence scores

**Your model performs best on**: Classical, Jazz, Metal, Blues
**Your model struggles with**: Rock (known limitation, documented)

**You're ready for your presentation!** 🎉🎵
