"""
Data Loading and Preprocessing Pipeline for Music Genre Classification

This script:
1. Loads GTZAN dataset (30-second audio files)
2. Splits songs into train/val/test BEFORE creating segments (prevents data leakage)
3. Creates 5-second segments with 50% overlap (11 segments per song)
4. Extracts Mel-Spectrograms (not MFCCs) for CNN input
5. Saves preprocessed data as .npy files for fast loading during training
"""

import os
import numpy as np
import librosa
import json
import random

# ==================== CONFIGURATION ====================
DATASET_PATH = "Data/genres_original"
OUTPUT_PATH = "Data/processed"
SAMPLE_RATE = 22050  # Hz (standard for music)
SEGMENT_DURATION = 5  # seconds
OVERLAP = 0.5  # 50% overlap
N_MELS = 128  # Number of mel bands (height of spectrogram)
N_FFT = 2048  # FFT window size
HOP_LENGTH = 512  # Number of samples between successive frames

# Genres in GTZAN dataset
GENRES = ['blues', 'classical', 'country', 'disco', 'hiphop',
          'jazz', 'metal', 'pop', 'reggae', 'rock']

# Known corrupted files in GTZAN
CORRUPTED_FILES = ['jazz.00054.wav']

# ==================== HELPER FUNCTIONS ====================

def stratified_split(data, labels, test_size, random_state=None):
    """
    Split data into train and test sets with stratification.
    Maintains equal label distribution across splits.

    Args:
        data: List of data items
        labels: List of corresponding labels
        test_size: Proportion for test set (0.0 to 1.0)
        random_state: Random seed for reproducibility

    Returns:
        train_data, test_data (as lists)
    """
    if random_state is not None:
        random.seed(random_state)
        np.random.seed(random_state)

    # Group indices by label
    label_to_indices = {}
    for idx, label in enumerate(labels):
        if label not in label_to_indices:
            label_to_indices[label] = []
        label_to_indices[label].append(idx)

    train_indices = []
    test_indices = []

    # Split each label group proportionally
    for label, indices in label_to_indices.items():
        # Shuffle indices for this label
        random.shuffle(indices)

        # Calculate split point
        n_test = max(1, int(len(indices) * test_size))

        test_indices.extend(indices[:n_test])
        train_indices.extend(indices[n_test:])

    # Shuffle the final splits
    random.shuffle(train_indices)
    random.shuffle(test_indices)

    train_data = [data[i] for i in train_indices]
    test_data = [data[i] for i in test_indices]

    return train_data, test_data


def create_segments_with_overlap(signal, sr, segment_duration, overlap):
    """
    Split audio signal into overlapping segments.

    Args:
        signal: Audio time series (numpy array)
        sr: Sample rate
        segment_duration: Length of each segment in seconds
        overlap: Overlap ratio (0.5 = 50%)

    Returns:
        List of audio segments
    """
    segment_samples = int(segment_duration * sr)
    hop_samples = int(segment_samples * (1 - overlap))

    segments = []
    start = 0

    while start + segment_samples <= len(signal):
        segment = signal[start:start + segment_samples]
        segments.append(segment)
        start += hop_samples

    return segments


def extract_mel_spectrogram(audio_segment, sr, n_mels, n_fft, hop_length):
    """
    Extract Mel-Spectrogram from audio segment.

    Args:
        audio_segment: Audio time series
        sr: Sample rate
        n_mels: Number of mel bands
        n_fft: FFT window size
        hop_length: Hop length for STFT

    Returns:
        Mel-spectrogram as 2D numpy array (n_mels, time_frames)
    """
    # Compute mel-spectrogram
    mel_spec = librosa.feature.melspectrogram(
        y=audio_segment,
        sr=sr,
        n_mels=n_mels,
        n_fft=n_fft,
        hop_length=hop_length
    )

    # Convert to log scale (dB) - this is important!
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

    return mel_spec_db


def load_and_split_dataset(dataset_path, test_size=0.15, val_size=0.15, random_state=1234):
    """
    Load all audio files and split BY SONG into train/val/test.
    This prevents data leakage (segments from same song in different sets).

    Args:
        dataset_path: Path to genres_original folder
        test_size: Proportion for test set
        val_size: Proportion for validation set (from remaining after test)
        random_state: Random seed for reproducibility

    Returns:
        Dictionary with train/val/test file lists
    """
    all_files = []

    print("=" * 60)
    print("STEP 1: Loading file paths and verifying dataset")
    print("=" * 60)

    # Collect all audio files
    for genre_idx, genre in enumerate(GENRES):
        genre_path = os.path.join(dataset_path, genre)

        if not os.path.exists(genre_path):
            print(f"WARNING: Genre folder not found: {genre_path}")
            continue

        files = [f for f in os.listdir(genre_path) if f.endswith('.wav')]
        print(f"{genre:12s}: {len(files)} files")

        for file in files:
            if file not in CORRUPTED_FILES:
                all_files.append({
                    'path': os.path.join(genre_path, file),
                    'genre': genre,
                    'label': genre_idx
                })

    print(f"\nTotal valid files: {len(all_files)}")

    # Split by songs
    labels = [f['label'] for f in all_files]
    train_files, test_files = stratified_split(
        all_files, labels, test_size=test_size, random_state=random_state
    )

    train_labels = [f['label'] for f in train_files]
    train_files, val_files = stratified_split(
        train_files, train_labels, test_size=val_size/(1-test_size-val_size), random_state=random_state
    )

    print(f"\nData split:")
    print(f"  Train: {len(train_files)} songs")
    print(f"  Val:   {len(val_files)} songs")
    print(f"  Test:  {len(test_files)} songs")

    return {
        'train': train_files,
        'val': val_files,
        'test': test_files
    }


def process_dataset_split(file_list, split_name, output_path,
                          sr, segment_duration, overlap, n_mels, n_fft, hop_length):
    """
    Process all files in a split (train/val/test) and save spectrograms.

    Args:
        file_list: List of file dictionaries
        split_name: 'train', 'val', or 'test'
        output_path: Where to save processed data
        (other args): Audio processing parameters

    Returns:
        Number of segments created
    """
    spectrograms = []
    labels = []

    print(f"\n{'=' * 60}")
    print(f"STEP 2: Processing {split_name.upper()} set")
    print(f"{'=' * 60}")

    for idx, file_info in enumerate(file_list):
        try:
            # Load audio file
            signal, _ = librosa.load(file_info['path'], sr=sr)

            # Create overlapping segments
            segments = create_segments_with_overlap(signal, sr, segment_duration, overlap)

            # Extract mel-spectrogram for each segment
            for segment in segments:
                mel_spec = extract_mel_spectrogram(segment, sr, n_mels, n_fft, hop_length)
                spectrograms.append(mel_spec)
                labels.append(file_info['label'])

            # Progress update every 10 files
            if (idx + 1) % 10 == 0:
                print(f"  Processed {idx + 1}/{len(file_list)} files "
                      f"({len(spectrograms)} segments so far)")

        except Exception as e:
            print(f"  ERROR loading {file_info['path']}: {e}")
            continue

    # Convert to numpy arrays
    spectrograms = np.array(spectrograms, dtype=np.float32)
    labels = np.array(labels, dtype=np.int64)

    print(f"\n{split_name.upper()} set summary:")
    print(f"  Spectrograms shape: {spectrograms.shape}")
    print(f"  Labels shape: {labels.shape}")
    print(f"  Memory size: {spectrograms.nbytes / 1024 / 1024:.2f} MB")

    # Save to disk
    split_output_path = os.path.join(output_path, split_name)
    os.makedirs(split_output_path, exist_ok=True)

    np.save(os.path.join(split_output_path, 'spectrograms.npy'), spectrograms)
    np.save(os.path.join(split_output_path, 'labels.npy'), labels)

    print(f"  Saved to: {split_output_path}")

    return len(spectrograms)


def save_metadata(output_path, params):
    """Save preprocessing parameters and genre mapping."""
    metadata = {
        'genres': GENRES,
        'num_classes': len(GENRES),
        'sample_rate': params['sr'],
        'segment_duration': params['segment_duration'],
        'overlap': params['overlap'],
        'n_mels': params['n_mels'],
        'n_fft': params['n_fft'],
        'hop_length': params['hop_length'],
        'spectrogram_shape': f"({params['n_mels']}, time_frames)"
    }

    metadata_path = os.path.join(output_path, 'metadata.json')
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=4)

    print(f"\nMetadata saved to: {metadata_path}")


# ==================== MAIN EXECUTION ====================

def main():
    """Main preprocessing pipeline."""
    print("\n" + "=" * 60)
    print("MUSIC GENRE CLASSIFICATION - DATA PREPROCESSING")
    print("=" * 60)
    print(f"Dataset: {DATASET_PATH}")
    print(f"Output: {OUTPUT_PATH}")
    print(f"Segment duration: {SEGMENT_DURATION}s with {OVERLAP*100}% overlap")
    print(f"Mel-spectrogram: {N_MELS} mel bins")

    # Check if dataset exists
    if not os.path.exists(DATASET_PATH):
        print(f"\nERROR: Dataset not found at {DATASET_PATH}")
        print("Please download GTZAN dataset first.")
        return

    # Create output directory
    os.makedirs(OUTPUT_PATH, exist_ok=True)

    # Split dataset by songs
    data_splits = load_and_split_dataset(DATASET_PATH)

    # Process each split
    params = {
        'sr': SAMPLE_RATE,
        'segment_duration': SEGMENT_DURATION,
        'overlap': OVERLAP,
        'n_mels': N_MELS,
        'n_fft': N_FFT,
        'hop_length': HOP_LENGTH
    }

    total_segments = 0
    for split_name in ['train', 'val', 'test']:
        n_segments = process_dataset_split(
            data_splits[split_name],
            split_name,
            OUTPUT_PATH,
            **params
        )
        total_segments += n_segments

    # Save metadata
    save_metadata(OUTPUT_PATH, params)

    print("\n" + "=" * 60)
    print("PREPROCESSING COMPLETE!")
    print("=" * 60)
    print(f"Total segments created: {total_segments}")
    print(f"Data saved to: {OUTPUT_PATH}")
    print("\nYou can now run training with: python train.py")


if __name__ == "__main__":
    main()