"""
Music Genre Classification - Demonstration Script

This script loads a trained model and runs a demonstration on a 
pre-selected audio file included in the submission.

Usage:
    python run.py

Description:
    The script automatically looks for 'submission_data/reggae.00001.wav' 
    and 'models/final_best_model.pth'.
"""

import os
import sys
import torch
import librosa # Python library for music and audio analysis
import numpy as np

# Genre mapping (GTZAN dataset)
GENRES = ['blues', 'classical', 'country', 'disco', 'hiphop',
          'jazz', 'metal', 'pop', 'reggae', 'rock']

def load_model(model_path="model.pth", device='cpu'):
    """
    Load the trained model

    Args:
        model_path (str): Path to the saved model file
        device (str): Device to load model on ('cpu' or 'cuda')

    Returns:
        model: Loaded PyTorch model in evaluation mode
        metadata: Dictionary containing model information
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")

    checkpoint = torch.load(model_path, map_location=device)

    # Build model architecture (CNN-Medium + Dropout 0.3)
    model = build_model()
    model.load_state_dict(checkpoint['model_state_dict']) # Copy parameters from the trained model into this module
    model.eval() # Set the model to evaluation mode, disables dropout and batch normalization
    model.to(device)

    metadata = checkpoint.get('metadata', {})

    return model, metadata

def build_model():
    """
    Build the model architecture

    Architecture: CNN-Medium [32, 64, 128] + Dropout 0.3
    - 3 convolutional blocks with ReLU and MaxPool
    - Adaptive pooling + dropout + dense layers
    - Total parameters: 101,578

    Returns:
        torch.nn.Sequential: Model architecture
    """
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

    # Classifier with dropout:  adding one hidden layer and one output layer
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

def audio_to_melspectrogram(audio_path, sr=22050, n_mels=128, n_fft=2048,
                            hop_length=512, duration=30):
    """
    Convert audio file to mel spectrogram

    Args:
        audio_path (str): Path to audio file
        sr (int): Sample rate
        n_mels (int): Number of mel bands
        n_fft (int): FFT window size
        hop_length (int): Number of samples between successive frames
        duration (int): Duration to use from audio (seconds)

    Returns:
        np.ndarray: Mel spectrogram of shape (n_mels, time_steps)
    """
    # Load audio file
    try:
        y, sr = librosa.load(audio_path, sr=sr, duration=duration)
    except Exception as e:
        raise ValueError(f"Error loading audio file: {e}")

    # Compute mel spectrogram
    mel_spec = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_mels=n_mels,
        n_fft=n_fft,
        hop_length=hop_length
    )

    # Convert to log scale (dB)
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

    return mel_spec_db

def preprocess_spectrogram(mel_spec, target_width=216):
    """
    Preprocess mel spectrogram to match training data format

    Args:
        mel_spec (np.ndarray): Mel spectrogram of shape (n_mels, time_steps)
        target_width (int): Target width (time dimension)

    Returns:
        torch.Tensor: Preprocessed spectrogram ready for model input
                      Shape: (1, 1, n_mels, target_width)
    """
    # Resize to target width if necessary
    current_width = mel_spec.shape[1]
    if current_width != target_width:
        # Pad or crop to target width
        if current_width < target_width:
            # Pad with zeros on the right
            pad_width = target_width - current_width
            mel_spec = np.pad(mel_spec, ((0, 0), (0, pad_width)), mode='constant')
        else:
            # Crop to target width
            mel_spec = mel_spec[:, :target_width]

    # Normalize (assuming mean=-41.26, std=15.41 from training)
    # These values are typical for log-mel spectrograms
    mean = -41.26
    std = 15.41
    mel_spec_normalized = (mel_spec - mean) / std

    # Convert to tensor and add batch + channel dimensions
    # Shape: (1, 1, n_mels, time_steps)
    tensor = torch.FloatTensor(mel_spec_normalized).unsqueeze(0).unsqueeze(0)

    return tensor

def predict_genre(model, audio_path, device='cpu', top_k=3):
    """
    Predict genre of an audio file

    Args:
        model: Trained PyTorch model
        audio_path (str): Path to audio file
        device (str): Device to run inference on
        top_k (int): Number of top predictions to return

    Returns:
        dict: Dictionary containing predictions and probabilities
    """
    # Convert audio to mel spectrogram
    print(f"\nProcessing audio: {audio_path}")
    mel_spec = audio_to_melspectrogram(audio_path)
    print(f"✓ Mel spectrogram computed: {mel_spec.shape}")

    # Preprocess
    input_tensor = preprocess_spectrogram(mel_spec).to(device)
    print(f"✓ Preprocessed to shape: {input_tensor.shape}")

    # Predict
    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)[0]

    # Get top-k predictions
    top_probs, top_indices = torch.topk(probabilities, k=min(top_k, len(GENRES)))

    # Format results
    predictions = []
    for prob, idx in zip(top_probs, top_indices):
        predictions.append({
            'genre': GENRES[idx.item()],
            'probability': prob.item() * 100  # Convert to percentage
        })

    return {
        'top_prediction': predictions[0],
        'all_predictions': predictions,
        'full_probabilities': {GENRES[i]: probabilities[i].item() * 100
                              for i in range(len(GENRES))}
    }

def print_model_info(metadata):
    """Print model information cleanly"""
    print("\n" + "=" * 60)
    print("MODEL CONFIGURATION")
    print("=" * 60)
    
    # We pick specific keys to avoid spamming the console
    print(f"Architecture:   {metadata.get('architecture', 'Unknown')}")
    print(f"Test Accuracy:  {metadata.get('test_accuracy', 'N/A')}%")
    print(f"Parameters:     {metadata.get('parameters', 'N/A'):,}")
    print(f"Augmentation:   {metadata.get('augmentation', 'None')}")
    print("=" * 60)

def print_predictions(results):
    """
    Print prediction results in a formatted way

    Args:
        results (dict): Prediction results from predict_genre()
    """
    print("\n" + "=" * 60)
    print("PREDICTION RESULTS")
    print("=" * 60)

    # Top prediction
    top = results['top_prediction']
    print(f"\n🎵 Predicted Genre: {top['genre'].upper()}")
    print(f"   Confidence: {top['probability']:.2f}%")

    # Top 3 predictions
    print(f"\n📊 Top 3 Predictions:")
    for i, pred in enumerate(results['all_predictions'], 1):
        bar_length = int(pred['probability'] / 2)  # Scale to ~50 chars max
        bar = "█" * bar_length
        print(f"   {i}. {pred['genre']:<12} {pred['probability']:>6.2f}%  {bar}")

    # All probabilities (sorted)
    print(f"\n📈 All Genre Probabilities:")
    sorted_probs = sorted(results['full_probabilities'].items(),
                         key=lambda x: x[1], reverse=True)
    for genre, prob in sorted_probs:
        bar_length = int(prob / 2)
        bar = "▪" * bar_length
        print(f"   {genre:<12} {prob:>6.2f}%  {bar}")

    print("\n" + "=" * 60)

def main():
    """Main function to run the demo model on the pre-selected audio file"""
    # --- CONFIGURATION ---
    audio_path = "submission_data/disco.00001.wav"
    model_path = "model.pth"

    print("--- Music Genre Classification Demo ---")

    # 1. Validate Files
    if not os.path.exists(audio_path):
        print(f"\n❌ ERROR: Demo audio file not found!")
        print(f"   Looked for: {audio_path}")
        print(f"   Current directory: {os.getcwd()}")
        print("   Please ensure the 'submission_data' folder is in the same directory as this script.")
        sys.exit(1)

    # 2. Determine device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # 3. Load model
    try:
        print(f"Loading model from: {model_path}")
        model, metadata = load_model(model_path, device=device)
        print(f"✓ Model loaded successfully")

        if metadata:
            print_model_info(metadata)

    except FileNotFoundError:
        print(f"\n❌ ERROR: Model file not found at {model_path}")
        sys.exit(1)

    # 4. Predict
    try:
        results = predict_genre(model, audio_path, device=device, top_k=3)
        print_predictions(results)

    except Exception as e:
        print(f"\n❌ Error during prediction: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
