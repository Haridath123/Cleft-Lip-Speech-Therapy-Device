# Cleft Speech Assistant - Comprehensive Documentation

## Table of Contents
1. [Introduction](#introduction)
2. [Understanding the Problem](#understanding-the-problem)
3. [How This Solution Works](#how-this-solution-works)
4. [Technical Concepts Explained](#technical-concepts-explained)
5. [Project Structure](#project-structure)
6. [Dependencies Explained](#dependencies-explained)
7. [Detailed Code Walkthrough](#detailed-code-walkthrough)
   - [audio_engine.py](#audio_enginepy-detailed-explanation)
   - [compare.py](#comparepy-detailed-explanation)
   - [main.py](#mainpy-detailed-explanation)
8. [Setup Instructions](#setup-instructions)
9. [Usage Guide](#usage-guide)
10. [Troubleshooting](#troubleshooting)

---

## Introduction

The Cleft Speech Assistant is a Python-based tool designed to help individuals with cleft lip and palate practice and improve their speech pronunciation. Cleft lip and palate is a birth condition where the upper lip and/or the roof of the mouth (palate) do not form properly during pregnancy. This can affect speech production, particularly sounds that require lip closure (like 'p', 'b', 'm') or proper nasal airflow control.

This tool uses audio processing and machine learning techniques to:
- Record a "reference" or "target" pronunciation of a sound (ideally from a speech therapist or clear speaker)
- Record the user's attempt at pronouncing the same sound
- Compare the two recordings using advanced acoustic analysis
- Provide feedback on how well the user matched the target pronunciation

---

## Understanding the Problem

### Why Traditional Methods Fall Short

When learning to speak with cleft-related speech challenges, traditional methods include:
- Listening to a therapist and trying to mimic
- Using a mirror to watch lip movements
- Feeling vibrations with hands

However, these methods lack **objective feedback**. A user might think they're making the right sound, but without quantitative measurement, it's hard to know if they're improving.

### What Makes Speech Comparison Difficult?

Comparing two speech recordings is surprisingly complex because:

1. **Different Speaking Speeds**: Two people saying the same word will speak at different speeds. A direct comparison would fail because the audio waveforms don't line up in time.

2. **Different Volumes**: One person might speak louder than another. Volume differences shouldn't affect the pronunciation quality assessment.

3. **Background Noise**: Microphones pick up ambient sounds that can interfere with analysis.

4. **Microphone Quality**: Different microphones capture audio differently.

5. **Natural Variation**: Even the same person saying the same word twice will have slight variations.

Our solution addresses all these challenges using sophisticated audio processing techniques.

---

## How This Solution Works

The system follows a five-step pipeline:

### Step 1: Audio Recording
- Records audio from your microphone at 16,000 samples per second (16 kHz)
- This sampling rate is standard for speech recognition systems
- Saves the audio as a WAV file for processing

### Step 2: Audio Preprocessing
- Loads the audio file
- Removes silence from the beginning and end (so only actual speech is analyzed)
- Checks if the audio is too short or empty

### Step 3: Feature Extraction (MFCCs)
- Converts the raw audio waveform into **Mel-Frequency Cepstral Coefficients (MFCCs)**
- MFCCs represent the "shape" of the sound in a way that mimics how human ears perceive sound
- Extracts 13 static MFCCs, plus 13 "delta" (rate of change), and 13 "delta-delta" (acceleration) features
- This gives us 39 features per time frame that capture both the sound and how it changes over time

### Step 4: Dynamic Time Warping (DTW)
- Uses DTW to align the user's features with the reference features
- DTW can handle different speaking speeds by finding the optimal alignment path
- Calculates a distance score that represents how different the two sounds are

### Step 5: Scoring and Feedback
- Converts the DTW distance into a 0-100 percentage score
- Provides clinical feedback based on the score
- Higher scores indicate better pronunciation matching

---

## Technical Concepts Explained

### What is Sampling Rate?

When we record audio, we're converting continuous sound waves into discrete digital numbers. The **sampling rate** is how many times per second we measure the sound.

- **16,000 Hz (16 kHz)** means we measure the sound 16,000 times every second
- This is sufficient for human speech because the highest frequency in speech is around 8 kHz
- According to the Nyquist theorem, we need at least 2× the highest frequency, so 16 kHz is perfect for speech

### What are MFCCs?

**Mel-Frequency Cepstral Coefficients (MFCCs)** are the most widely used features in speech recognition. Here's a simple explanation:

1. **Mel Scale**: Human ears don't perceive pitch linearly. We're better at distinguishing differences in low frequencies than high frequencies. The Mel scale mimics this perceptual characteristic.

2. **Cepstrum**: The cepstrum is the result of taking the Fourier transform of the logarithm of the spectrum. It separates the source (vocal cords) from the filter (vocal tract shape). This is crucial because speech is produced by:
   - Source: Air vibrating through vocal cords (pitch)
   - Filter: Mouth and tongue shaping the sound (vowels, consonants)

3. **Coefficients**: These are the numbers that represent the shape of the sound at each moment in time.

**Why 13 MFCCs?**
- The first 12 coefficients represent the spectral envelope (the shape of the sound)
- The 13th coefficient represents overall energy
- This is a standard choice that balances detail with computational efficiency

### What are Delta and Delta-Delta Features?

- **Static MFCCs**: Represent the sound at each moment
- **Delta (first derivative)**: Represents how the sound is changing (velocity)
- **Delta-Delta (second derivative)**: Represents how the change is changing (acceleration)

This is similar to physics:
- Position = where you are
- Velocity = how fast you're moving
- Acceleration = how fast your speed is changing

Including deltas captures the dynamic nature of speech - how sounds transition into each other.

### What is Cepstral Mean Subtraction?

This normalizes the features by subtracting the mean. It's important because:
- Different microphones have different gains (volume levels)
- Different speaking distances affect volume
- CMS removes these channel effects so we're comparing the actual sound shape, not volume differences

### What is Dynamic Time Warping (DTW)?

DTW is an algorithm that finds the optimal alignment between two sequences that may vary in speed.

**Example**: If you say "hello" quickly and I say "heeelllooo" slowly, a direct comparison would fail because the waveforms don't match. DTW stretches and compresses the time axis to find the best match.

**How it works**:
1. Creates a grid where one axis is the reference audio and the other is user audio
2. Finds the path through this grid that minimizes the total distance
3. The path can go diagonally (same speed), horizontally (user is faster), or vertically (user is slower)

### What is Euclidean Distance?

Euclidean distance is the straight-line distance between two points in multi-dimensional space. For our 39-dimensional feature vectors, it measures how different two frames are.

---

## Project Structure

```
cleft-speech-assistant/
├── references/              # Folder for standard pronunciation recordings
│   └── {sound}_ref.wav     # Reference audio files (e.g., pa_ref.wav)
├── recordings/              # Folder for user attempt recordings
│   └── attempt_{sound}.wav # User attempt files (e.g., attempt_pa.wav)
├── audio_engine.py          # Core audio processing and feature extraction
├── compare.py               # DTW comparison and scoring logic
├── main.py                  # Interactive CLI runner script
├── requirements.txt         # Python dependencies
├── README.md               # This documentation file
└── .gitignore              # Git ignore rules
```

---

## Dependencies Explained

### Core Libraries

#### NumPy (numpy)
- **Purpose**: Fundamental package for numerical computing in Python
- **Usage**: 
  - Storing audio data as arrays
  - Mathematical operations on feature matrices
  - Transposing arrays for DTW comparison
- **Why it's needed**: Audio data is inherently numerical, and NumPy provides efficient array operations

#### Librosa (librosa)
- **Purpose**: Audio analysis and music information retrieval library
- **Usage**:
  - Loading audio files (`librosa.load`)
  - Trimming silence (`librosa.effects.trim`)
  - Extracting MFCCs (`librosa.feature.mfcc`)
  - Computing delta features (`librosa.feature.delta`)
- **Why it's needed**: It's the industry standard for audio feature extraction in Python

#### SciPy (scipy)
- **Purpose**: Scientific computing library built on NumPy
- **Usage**:
  - Writing WAV files (`scipy.io.wavfile.write`)
  - Euclidean distance calculation for DTW
- **Why it's needed**: Provides audio I/O and distance metrics

#### SoundDevice (sounddevice)
- **Purpose**: Play and record sound without blocking
- **Usage**:
  - Recording audio from microphone (`sd.rec`)
  - Waiting for recording to complete (`sd.wait`)
- **Why it's needed**: Provides cross-platform audio recording

#### FastDTW (fastdtw)
- **Purpose**: Fast implementation of Dynamic Time Warping
- **Usage**:
  - Computing DTW alignment path (`fastdtw`)
- **Why it's needed**: DTW is computationally expensive; FastDTW provides an approximation that's much faster while maintaining accuracy

#### Streamlit (streamlit)
- **Purpose**: Turn Python scripts into shareable web apps
- **Usage**: Future UI development (not currently used in CLI version)
- **Why it's needed**: Will enable a graphical user interface for easier use

---

## Detailed Code Walkthrough

### audio_engine.py - Detailed Explanation

This file contains the core audio processing logic. Let's examine each part in detail.

#### Import Statements (Lines 1-4)

```python
import numpy as np
import sounddevice as sd
import scipy.io.wavfile as wav
import librosa
```

- **`import numpy as np`**: Imports NumPy and gives it the alias `np` for shorter code
- **`import sounddevice as sd`**: Imports sounddevice for audio recording, aliased as `sd`
- **`import scipy.io.wavfile as wav`**: Imports WAV file I/O from SciPy, aliased as `wav`
- **`import librosa`**: Imports librosa for audio analysis (no alias, used directly)

#### Global Constant (Line 6)

```python
SAMPLE_RATE = 16000  # Standard sampling rate for speech models
```

- **Purpose**: Defines the sampling rate used throughout the application
- **Value**: 16,000 Hz (16 kHz)
- **Why this value**: 
  - Human speech frequency range: ~85 Hz to ~8,000 Hz
  - Nyquist theorem requires 2× highest frequency = 16,000 Hz
  - This is the standard for speech recognition (e.g., Google's speech API)
- **Why a constant**: Ensures consistency across all audio operations

#### Function: record_audio (Lines 9-19)

```python
def record_audio(filename: str, duration: float = 2.5):
    """Records audio from the microphone and saves as a mono WAV file."""
    print(f"🎤 Recording for {duration} seconds... Speak now!")
    audio = sd.rec(int(duration * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1, dtype='float32')
    sd.wait()
    print(" Recording complete.")
    
    # Save as 16-bit PCM WAV
    scaled_audio = (audio * 32767).astype(np.int16)
    wav.write(filename, SAMPLE_RATE, scaled_audio)
    return filename
```

**Function Signature**:
- **`filename: str`**: Path where the audio will be saved
- **`duration: float = 2.5`**: How long to record in seconds (default: 2.5 seconds)
- **Return**: The filename (for convenience)

**Line-by-Line Breakdown**:

1. **`print(f"🎤 Recording for {duration} seconds... Speak now!")`**
   - Informs the user recording is about to start
   - Uses f-string to include the duration value
   - Emoji makes it more user-friendly

2. **`audio = sd.rec(int(duration * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1, dtype='float32')`**
   - **`sd.rec()`**: Starts recording in the background (non-blocking)
   - **`int(duration * SAMPLE_RATE)`**: Calculates total number of samples
     - Example: 2.5 seconds × 16,000 samples/second = 40,000 samples
   - **`samplerate=SAMPLE_RATE`**: Sets sampling rate to 16,000 Hz
   - **`channels=1`**: Records mono (single channel) audio
     - Mono is sufficient for speech and reduces file size
   - **`dtype='float32'`: Records as 32-bit floating point numbers
     - Range: -1.0 to 1.0 (normalized audio)
     - Float32 provides good dynamic range

3. **`sd.wait()`**
   - Waits for the recording to complete
   - Since `sd.rec()` is non-blocking, we need to wait before proceeding
   - This blocks execution until recording finishes

4. **`print(" Recording complete.")`**
   - Informs the user recording is done

5. **`scaled_audio = (audio * 32767).astype(np.int16)`**
   - **Purpose**: Convert from float32 to int16 for WAV file format
   - **`audio * 32767`**: Scales from [-1.0, 1.0] to [-32767, 32767]
     - 32767 = 2^15 - 1 (maximum value for signed 16-bit integer)
   - **`.astype(np.int16)`**: Converts data type to 16-bit signed integer
   - **Why**: Standard WAV format uses 16-bit PCM

6. **`wav.write(filename, SAMPLE_RATE, scaled_audio)`**
   - **`filename`**: Output file path
   - **`SAMPLE_RATE`**: Writes sampling rate to file header
   - **`scaled_audio`**: The actual audio data
   - Creates a standard WAV file that can be played by any audio player

7. **`return filename`**
   - Returns the filename for chaining operations or confirmation

#### Function: extract_features (Lines 22-48)

```python
def extract_features(audio_path: str, n_mfcc: int = 13):
    """
    Loads audio, trims silence, and extracts MFCCs, delta, and delta-delta coefficients.
    Returns normalized feature matrix: shape (features, time_frames).
    """
    # 1. Load audio at 16kHz mono
    y, sr = librosa.load(audio_path, sr=SAMPLE_RATE)

    # 2. Trim silence (top_db=25 removes background noise/dead air)
    y_trimmed, _ = librosa.effects.trim(y, top_db=25)

    if len(y_trimmed) < 100:  # Audio too short / empty
        return None

    # 3. Extract MFCCs (25ms window = n_fft 400, 10ms hop = hop_length 160)
    mfcc = librosa.feature.mfcc(y=y_trimmed, sr=sr, n_mfcc=n_mfcc, n_fft=400, hop_length=160)

    # 4. Deltas: capture temporal changes/dynamics between sounds
    mfcc_delta = librosa.feature.delta(mfcc)
    mfcc_delta2 = librosa.feature.delta(mfcc, order=2)

    # Stack: 13 static + 13 velocity + 13 acceleration = 39 features per frame
    combined_features = np.vstack([mfcc, mfcc_delta, mfcc_delta2])

    # 5. Cepstral Mean Subtraction (normalize against mic volume/distance)
    normalized = combined_features - np.mean(combined_features, axis=1, keepdims=True)
    return normalized
```

**Function Signature**:
- **`audio_path: str`**: Path to the WAV file to analyze
- **`n_mfcc: int = 13`**: Number of MFCC coefficients to extract (default: 13)
- **Return**: Normalized feature matrix with shape (39, time_frames) or None if audio is too short

**Step-by-Step Breakdown**:

**Step 1: Load Audio (Line 28)**
```python
y, sr = librosa.load(audio_path, sr=SAMPLE_RATE)
```
- **`librosa.load()`**: Loads audio file into memory
- **`audio_path`**: Path to the WAV file
- **`sr=SAMPLE_RATE`**: Resamples audio to 16,000 Hz if needed
- **Returns**:
  - **`y`**: Audio time series (1D numpy array of float32 values)
  - **`sr`**: Sampling rate (will be 16,000)
- **Why resample**: Ensures all audio is at the same rate for consistent feature extraction

**Step 2: Trim Silence (Line 31)**
```python
y_trimmed, _ = librosa.effects.trim(y, top_db=25)
```
- **`librosa.effects.trim()`**: Removes leading and trailing silence
- **`y`**: Input audio
- **`top_db=25`**: Threshold in decibels
  - Any part of audio below this threshold (25 dB below peak) is considered silence
  - 25 dB is a good balance - removes background noise but keeps quiet speech
- **Returns**:
  - **`y_trimmed`**: Audio with silence removed
  - **`_`**: Indices of trimmed portions (ignored with underscore)
- **Why trim silence**: 
  - Reduces computation (no need to process silence)
  - Prevents silence from affecting feature statistics
  - Focuses analysis on actual speech

**Step 3: Check Audio Length (Lines 33-34)**
```python
if len(y_trimmed) < 100:  # Audio too short / empty
    return None
```
- **`len(y_trimmed)`**: Number of samples in trimmed audio
- **Threshold of 100 samples**: 
  - At 16,000 Hz, 100 samples = 0.00625 seconds
  - This is extremely short, indicating either:
    - Recording failed
    - User didn't speak
    - Audio was entirely silence
- **Returns None**: Signals to caller that extraction failed

**Step 4: Extract MFCCs (Line 37)**
```python
mfcc = librosa.feature.mfcc(y=y_trimmed, sr=sr, n_mfcc=n_mfcc, n_fft=400, hop_length=160)
```
- **`y=y_trimmed`**: The trimmed audio
- **`sr=sr`**: Sampling rate (16,000 Hz)
- **`n_mfcc=n_mfcc`**: Number of MFCC coefficients (13)
- **`n_fft=400`**: FFT window size
  - 400 samples at 16,000 Hz = 25 milliseconds
  - This is the standard window size for speech analysis
  - Long enough to capture frequency information, short enough for temporal resolution
- **`hop_length=160`**: Number of samples between successive frames
  - 160 samples at 16,000 Hz = 10 milliseconds
  - Frames overlap by 400 - 160 = 240 samples (60% overlap)
  - Overlap ensures smooth transitions between frames
- **Returns**: MFCC matrix with shape (13, time_frames)
  - Each column is one time frame
  - Each row is one MFCC coefficient

**Understanding MFCC Extraction Process**:
1. **Framing**: Audio is divided into overlapping 25ms windows
2. **Windowing**: Each frame is multiplied by a Hamming window to reduce edge effects
3. **FFT**: Fast Fourier Transform converts each frame to frequency domain
4. **Mel Filterbank**: Apply triangular filters spaced on Mel scale (mimics human hearing)
5. **Log**: Take logarithm of filterbank energies (mimics loudness perception)
6. **DCT**: Discrete Cosine Transform compresses information into coefficients
7. **Keep first 13**: These represent the spectral envelope (vocal tract shape)

**Step 5: Extract Delta Features (Lines 40-41)**
```python
mfcc_delta = librosa.feature.delta(mfcc)
mfcc_delta2 = librosa.feature.delta(mfcc, order=2)
```
- **`mfcc_delta`**: First derivative (velocity)
  - Computes difference between adjacent frames
  - Formula: delta[t] = mfcc[t+1] - mfcc[t-1] / 2
  - Captures how MFCCs change over time
- **`mfcc_delta2`**: Second derivative (acceleration)
  - **`order=2`**: Specifies second derivative
  - Computes rate of change of the delta
  - Captures curvature of MFCC trajectories
- **Both return shape (13, time_frames)**: Same dimensions as original MFCCs

**Why Deltas Matter**:
- Static MFCCs tell you "what" the sound is at each moment
- Delta tells you "how" it's changing
- Delta-delta tells you the "smoothness" of the change
- Speech is dynamic - transitions between sounds are crucial for intelligibility

**Step 6: Stack Features (Line 44)**
```python
combined_features = np.vstack([mfcc, mfcc_delta, mfcc_delta2])
```
- **`np.vstack()`**: Vertically stacks arrays
- **Stacks**: 
  - mfcc (13 rows)
  - mfcc_delta (13 rows)
  - mfcc_delta2 (13 rows)
- **Result**: Combined matrix with shape (39, time_frames)
  - 39 features per time frame
  - Each frame now contains static + dynamic information

**Step 7: Cepstral Mean Subtraction (Line 47)**
```python
normalized = combined_features - np.mean(combined_features, axis=1, keepdims=True)
```
- **`np.mean(combined_features, axis=1, keepdims=True)`**: 
  - **`axis=1`**: Compute mean across time (columns), for each feature (row)
  - **`keepdims=True`**: Keeps the dimension, resulting in shape (39, 1)
  - Computes the average value of each feature across all time frames
- **Subtraction**: Subtracts the mean from each feature
- **Purpose**: 
  - Removes DC offset (baseline)
  - Normalizes against microphone gain
  - Normalizes against speaking distance
  - Makes features invariant to channel effects
- **Result**: Features now have zero mean across time

**Return (Line 48)**
```python
return normalized
```
- Returns the normalized feature matrix
- Shape: (39, time_frames)
- Ready for DTW comparison

---

### compare.py - Detailed Explanation

This file contains the logic for comparing two audio recordings using Dynamic Time Warping.

#### Import Statements (Lines 1-3)

```python
import numpy as np
from fastdtw import fastdtw
from scipy.spatial.distance import euclidean
```
- **`import numpy as np`**: NumPy for array operations
- **`from fastdtw import fastdtw`**: Fast DTW algorithm
- **`from scipy.spatial.distance import euclidean`**: Euclidean distance metric

#### Function: calculate_similarity_score (Lines 6-28)

```python
def calculate_similarity_score(user_features: np.ndarray, ref_features: np.ndarray):
    """
    Calculates DTW distance between user and reference MFCC matrices.
    Returns:
        dtw_distance: normalized raw error distance
        score_percentage: 0 to 100 match score
    """
    # Transpose to shape (time_frames, features) for frame-by-frame comparison
    u_frames = user_features.T
    r_frames = ref_features.T

    # Compute fast DTW path using Euclidean distance between feature frames
    distance, path = fastdtw(u_frames, r_frames, dist=euclidean)

    # Normalize distance by alignment path length so longer words aren't penalized
    normalized_distance = distance / len(path)

    # Convert distance to an intuitive percentage (tuned for 39-feature MFCCs)
    # Typical normalized distances range from ~25 (near identical) to ~90+ (completely off)
    max_expected_distance = 85.0
    score = max(0.0, min(100.0, (1.0 - (normalized_distance / max_expected_distance)) * 100))

    return round(normalized_distance, 2), round(score, 1)
```

**Function Signature**:
- **`user_features: np.ndarray`**: Feature matrix from user's recording (shape: 39, time_frames)
- **`ref_features: np.ndarray`**: Feature matrix from reference recording (shape: 39, time_frames)
- **Return**: Tuple of (normalized_distance, score_percentage)

**Step-by-Step Breakdown**:

**Step 1: Transpose Features (Lines 14-15)**
```python
u_frames = user_features.T
r_frames = ref_features.T
```
- **`.T`**: Transpose operation (swap rows and columns)
- **Before transpose**: Shape (39, time_frames)
  - Each row is a feature
  - Each column is a time frame
- **After transpose**: Shape (time_frames, 39)
  - Each row is a time frame
  - Each column is a feature
- **Why transpose**: 
  - DTW compares sequences frame-by-frame
  - Each frame should be a single data point
  - With shape (time_frames, 39), each row is one frame with 39 features
  - This is the standard format for sequence comparison

**Step 2: Compute DTW (Line 18)**
```python
distance, path = fastdtw(u_frames, r_frames, dist=euclidean)
```
- **`fastdtw()`**: Fast Dynamic Time Warping algorithm
- **`u_frames`**: User's feature sequence (shape: N, 39)
- **`r_frames`**: Reference feature sequence (shape: M, 39)
- **`dist=euclidean`**: Distance metric to use
  - Euclidean distance between two 39-dimensional vectors
  - Formula: sqrt(sum((a_i - b_i)^2)) for i=1 to 39
- **Returns**:
  - **`distance`**: Total accumulated distance along optimal path
  - **`path`**: List of (i, j) tuples representing alignment
    - i: index in user sequence
    - j: index in reference sequence

**Understanding DTW Algorithm**:

DTW finds the optimal alignment between two sequences by minimizing the total distance. Here's how it works conceptually:

1. **Cost Matrix**: Create an N×M matrix where each cell (i,j) contains the distance between frame i of user and frame j of reference

2. **Accumulated Cost Matrix**: Fill matrix where each cell (i,j) contains the minimum cost to reach that cell:
   ```
   D[i,j] = cost(i,j) + min(D[i-1,j-1], D[i-1,j], D[i,j-1])
   ```
   - D[i-1,j-1]: diagonal (both sequences advance)
   - D[i-1,j]: vertical (user advances, reference repeats)
   - D[i,j-1]: horizontal (user repeats, reference advances)

3. **Path Tracing**: Start from bottom-right and trace back to top-left following minimum costs

4. **Total Distance**: Sum of costs along the optimal path

**FastDTW Optimization**:
- Standard DTW has O(N×M) complexity
- FastDTW uses a multi-resolution approach:
  1. Coarse alignment at low resolution
  2. Refine alignment at higher resolution
  3. Complexity: O(N) instead of O(N×M)
- Much faster for long sequences with minimal accuracy loss

**Step 3: Normalize Distance (Line 21)**
```python
normalized_distance = distance / len(path)
```
- **`distance`**: Total accumulated DTW distance
- **`len(path)`**: Number of steps in alignment path
- **Purpose**: 
  - Longer sequences naturally have larger accumulated distances
  - Normalizing by path length makes scores comparable across different word lengths
  - Represents "average distance per aligned frame"
- **Example**:
  - Short word: distance=500, path_length=20 → normalized=25
  - Long word: distance=1000, path_length=40 → normalized=25
  - Both have same normalized distance despite different raw distances

**Step 4: Convert to Percentage (Lines 25-26)**
```python
max_expected_distance = 85.0
score = max(0.0, min(100.0, (1.0 - (normalized_distance / max_expected_distance)) * 100))
```
- **`max_expected_distance = 85.0`**: 
  - Empirically determined threshold
  - Based on testing with 39-feature MFCCs
  - Represents the maximum expected normalized distance for completely different sounds
  - Values above 85.0 typically indicate no similarity
- **Formula breakdown**:
  1. **`normalized_distance / max_expected_distance`**: Ratio of actual to max
     - If distance=42.5, ratio=0.5 (halfway to max)
  2. **`1.0 - ratio`**: Inverts ratio
     - If ratio=0.5, result=0.5 (50% similarity)
  3. **`* 100`**: Convert to percentage
  4. **`min(100.0, ...)`**: Cap at 100% (can't exceed perfect match)
  5. **`max(0.0, ...)`**: Floor at 0% (can't be negative)
- **Example calculations**:
  - distance=25 → score = (1 - 25/85) × 100 = 70.6%
  - distance=42.5 → score = (1 - 42.5/85) × 100 = 50.0%
  - distance=85 → score = (1 - 85/85) × 100 = 0.0%
  - distance=100 → score = max(0, (1 - 100/85) × 100) = 0.0%

**Why 85.0?**
- Determined through experimentation with speech data
- Typical ranges:
  - 20-30: Near identical (same speaker, same word)
  - 30-50: Good match (different speaker, same word)
  - 50-70: Partial match (similar sounds)
  - 70-85: Poor match (different sounds)
  - 85+: No similarity

**Step 5: Round and Return (Line 28)**
```python
return round(normalized_distance, 2), round(score, 1)
```
- **`round(normalized_distance, 2)`**: Round distance to 2 decimal places
  - Example: 42.567 → 42.57
- **`round(score, 1)`**: Round score to 1 decimal place
  - Example: 70.59 → 70.6
- **Why rounding**: Cleaner output for user display

#### Function: get_feedback (Lines 31-40)

```python
def get_feedback(score: float):
    """Translates numeric similarity into clinical/coaching prompts."""
    if score >= 85:
        return "Excellent! The sound shape and clarity closely match the target."
    elif score >= 70:
        return "Good attempt. Articulation was close, but resonance or airflow differed slightly."
    elif score >= 50:
        return "Partial match. Ensure firm lip closure or check for nasal air escape."
    else:
        return "Try again. Make sure you are projecting the sound clearly through the mouth."
```

**Function Signature**:
- **`score: float`**: Similarity score from 0 to 100
- **Return**: String with clinical feedback

**Breakdown**:

**Score ≥ 85 (Lines 33-34)**
```python
if score >= 85:
    return "Excellent! The sound shape and clarity closely match the target."
```
- **Interpretation**: Near-perfect match
- **Clinical meaning**: User's articulation is very close to target
- **Common issues at this level**: Minor resonance differences (acceptable)

**Score 70-84 (Lines 35-36)**
```python
elif score >= 70:
    return "Good attempt. Articulation was close, but resonance or airflow differed slightly."
```
- **Interpretation**: Good but not excellent
- **Clinical meaning**: 
  - Articulation (how sound is formed) is correct
  - Resonance (quality of sound) differs slightly
  - Airflow (how air moves) may need adjustment
- **Common issues**: 
  - Hypernasality (too much nasal resonance)
  - Hyponasality (too little nasal resonance)
  - Weak airflow

**Score 50-69 (Lines 37-38)**
```python
elif score >= 50:
    return "Partial match. Ensure firm lip closure or check for nasal air escape."
```
- **Interpretation**: Moderate match
- **Clinical meaning**: 
  - Some aspects correct, others incorrect
  - Common cleft speech issues present
- **Specific feedback**:
  - **Firm lip closure**: Important for bilabial sounds (p, b, m)
  - **Nasal air escape**: Air leaking through nose instead of mouth
    - Common in cleft palate
    - Causes nasal-sounding speech
    - Can be checked with mirror under nose (fogging indicates escape)

**Score < 50 (Lines 39-40)**
```python
else:
    return "Try again. Make sure you are projecting the sound clearly through the mouth."
```
- **Interpretation**: Poor match
- **Clinical meaning**: 
  - Sound not matching target
  - May need to focus on basic production
- **Feedback**:
  - **Projecting sound**: Speaking with sufficient volume and clarity
  - **Through the mouth**: Ensuring oral airflow (not nasal)
  - May indicate need for therapist guidance

**Why These Thresholds?**
- Based on clinical experience and speech therapy standards
- 85%: "Mastery" level in therapy
- 70%: "Proficient" level
- 50%: "Developing" level
- Below 50%: "Beginning" level

---

### main.py - Detailed Explanation

This is the main runner script that ties everything together in an interactive CLI.

#### Import Statements (Lines 1-3)

```python
import os
from audio_engine import record_audio, extract_features
from compare import calculate_similarity_score, get_feedback
```
- **`import os`**: Operating system interface for file operations
- **`from audio_engine import ...`**: Imports recording and feature extraction functions
- **`from compare import ...`**: Imports comparison and feedback functions

#### Directory Creation (Lines 5-6)

```python
os.makedirs("references", exist_ok=True)
os.makedirs("recordings", exist_ok=True)
```
- **`os.makedirs()`**: Creates directories recursively
- **`"references"`**: Directory name for reference recordings
- **`"recordings"`**: Directory name for user attempts
- **`exist_ok=True`**: 
  - If directory exists, don't raise error
  - If directory doesn't exist, create it
- **Why at module level**: Ensures directories exist before any operations

**Why Separate Directories?**
- **references/**: Contains "gold standard" recordings
  - Should be carefully created (ideally by therapist)
  - Should not be overwritten accidentally
  - Can be shared across users
- **recordings/**: Contains temporary user attempts
  - Can be freely overwritten
  - User-specific
  - Can be deleted to save space

#### User Input (Line 8)

```python
target_sound = input("Enter the sound or word to practice (e.g., 'pa', 'ba', 'ah'): ").strip()
```
- **`input()`**: Prompts user for input and waits for response
- **Prompt string**: Tells user what to enter with examples
- **`.strip()`**: Removes leading/trailing whitespace
  - Prevents issues with accidental spaces
  - Example: " pa " → "pa"
- **Stored in `target_sound`**: Used for filename generation

#### Reference Path Construction (Line 9)

```python
ref_path = f"references/{target_sound}_ref.wav"
```
- **f-string**: Formats string with variable interpolation
- **`{target_sound}`**: Inserts user's input
- **`_ref.wav`**: Suffix to indicate reference file
- **Example**: If user enters "pa", path becomes "references/pa_ref.wav"

#### Reference Recording Logic (Lines 12-16)

```python
if not os.path.exists(ref_path):
    print(f"\nNo baseline found for '{target_sound}'. Let's record the target reference sound first.")
    input("Press Enter when ready to record the CLEAR target sound...")
    record_audio(ref_path, duration=2.0)
    print(f"Reference saved at {ref_path}.\n")
```

**Line 12: Check if reference exists**
```python
if not os.path.exists(ref_path):
```
- **`os.path.exists()`**: Checks if file exists at path
- **`not`**: Inverts condition (enters block if file DOES NOT exist)
- **Purpose**: Only record reference if it doesn't already exist

**Line 13: Inform user**
```python
print(f"\nNo baseline found for '{target_sound}'. Let's record the target reference sound first.")
```
- **`\n`**: Newline at start for spacing
- **Informs user**: No reference exists, need to create one
- **Emphasizes "CLEAR"**: Reference should be high-quality

**Line 14: Wait for user readiness**
```python
input("Press Enter when ready to record the CLEAR target sound...")
```
- **`input()`**: Waits for user to press Enter
- **No assignment**: Input value is discarded (only used for pausing)
- **Purpose**: Gives user time to prepare
- **Emphasizes "CLEAR"**: Reminder to speak clearly

**Line 15: Record reference**
```python
record_audio(ref_path, duration=2.0)
```
- **`ref_path`**: Where to save the file
- **`duration=2.0`**: Record for 2 seconds
  - Short duration for single sounds/words
  - Sufficient for most phonemes
- **Function call**: Triggers recording via audio_engine.py

**Line 16: Confirm save**
```python
print(f"Reference saved at {ref_path}.\n")
```
- **Informs user**: Where file was saved
- **`\n`**: Extra newline for spacing

#### User Recording Prompt (Lines 18-21)

```python
print(f"\nNow test your pronunciation for: '{target_sound}'")
input("Press Enter when you are ready to record your attempt...")
user_path = f"recordings/attempt_{target_sound}.wav"
record_audio(user_path, duration=2.0)
```

**Line 18: Inform user**
```python
print(f"\nNow test your pronunciation for: '{target_sound}'")
```
- **`\n`**: Spacing
- **Reminds user**: What sound they're practicing

**Line 19: Wait for readiness**
```python
input("Press Enter when you are ready to record your attempt...")
```
- **Pauses execution**: Waits for user to press Enter
- **Gives preparation time**: User can get ready

**Line 20: Construct user path**
```python
user_path = f"recordings/attempt_{target_sound}.wav"
```
- **`attempt_`**: Prefix to indicate user attempt
- **Example**: "recordings/attempt_pa.wav"
- **Different from reference**: Prevents overwriting reference

**Line 21: Record user attempt**
```python
record_audio(user_path, duration=2.0)
```
- **Same duration**: 2 seconds
- **Records to user_path**: Saves in recordings directory

#### Feature Extraction (Lines 23-25)

```python
print("\nAnalyzing acoustic patterns...")
ref_feat = extract_features(ref_path)
user_feat = extract_features(user_path)
```

**Line 23: Inform user**
```python
print("\nAnalyzing acoustic patterns...")
```
- **Informs user**: Processing is happening
- **"Acoustic patterns"**: More user-friendly than "MFCC features"

**Line 24: Extract reference features**
```python
ref_feat = extract_features(ref_path)
```
- **Calls extract_features()**: From audio_engine.py
- **Passes reference path**: Loads reference audio
- **Returns**: Feature matrix (39, time_frames) or None if failed
- **Stored in ref_feat**: Used for comparison

**Line 25: Extract user features**
```python
user_feat = extract_features(user_path)
```
- **Calls extract_features()**: From audio_engine.py
- **Passes user path**: Loads user audio
- **Returns**: Feature matrix (39, time_frames) or None if failed
- **Stored in user_feat**: Used for comparison

#### Error Handling (Lines 27-28)

```python
if user_feat is None or ref_feat is None:
    print("Error: Audio input was too silent or corrupted. Try speaking closer to the mic.")
```
- **Checks for None**: extract_features returns None if audio is too short
- **`or`**: Triggers if EITHER extraction failed
- **Error message**: 
  - "Too silent": User didn't speak loud enough
  - "Corrupted": File may be damaged
  - "Closer to mic": Practical suggestion
- **No comparison**: Exits without scoring if error

**Why This Check?**
- Prevents crashes from None values
- Provides helpful feedback to user
- Handles edge cases gracefully

#### Comparison and Feedback (Lines 29-38)

```python
else:
    distance, score = calculate_similarity_score(user_feat, ref_feat)
    feedback = get_feedback(score)

    print("\n" + "="*40)
    print(f" Target Sound      : {target_sound}")
    print(f" Acoustic Distance : {distance}")
    print(f" Accuracy Match    : {score}%")
    print(f" Feedback          : {feedback}")
    print("="*40 + "\n")
```

**Line 29: Else block**
```python
else:
```
- **Executes if**: Both extractions succeeded (neither is None)
- **Contains**: Comparison and display logic

**Line 30: Calculate similarity**
```python
distance, score = calculate_similarity_score(user_feat, ref_feat)
```
- **Calls calculate_similarity_score()**: From compare.py
- **Passes**: User features and reference features
- **Returns**: 
  - **distance**: Normalized DTW distance
  - **score**: Percentage match (0-100)
- **Unpacking**: Assigns both return values to variables

**Line 31: Get feedback**
```python
feedback = get_feedback(score)
```
- **Calls get_feedback()**: From compare.py
- **Passes**: Score percentage
- **Returns**: Clinical feedback string
- **Stored in feedback**: For display

**Lines 32-38: Display results**
```python
print("\n" + "="*40)
print(f" Target Sound      : {target_sound}")
print(f" Acoustic Distance : {distance}")
print(f" Accuracy Match    : {score}%")
print(f" Feedback          : {feedback}")
print("="*40 + "\n")
```

**Line 32: Header separator**
```python
print("\n" + "="*40)
```
- **`\n`**: Newline for spacing
- **`"="*40`**: Creates 40 equals signs
- **Purpose**: Visual separator for results section

**Line 33: Display target sound**
```python
print(f" Target Sound      : {target_sound}")
```
- **Shows**: What sound was practiced
- **Formatting**: Left-aligned label with spacing

**Line 34: Display acoustic distance**
```python
print(f" Acoustic Distance : {distance}")
```
- **Shows**: Normalized DTW distance
- **Technical metric**: For advanced users/debugging
- **Lower is better**: Closer to target

**Line 35: Display accuracy match**
```python
print(f" Accuracy Match    : {score}%")
```
- **Shows**: Percentage score
- **User-friendly**: Easy to understand
- **Higher is better**: Closer to 100% = better match

**Line 36: Display feedback**
```python
print(f" Feedback          : {feedback}")
```
- **Shows**: Clinical coaching message
- **Actionable**: Tells user what to work on
- **Contextual**: Based on score level

**Line 37: Footer separator**
```python
print("="*40 + "\n")
```
- **`"="*40`**: 40 equals signs
- **`\n`**: Newline for spacing after results

**Why This Display Format?**
- **Clear separation**: Visual boundaries around results
- **Consistent alignment**: Labels aligned for readability
- **Multiple metrics**: Both technical (distance) and user-friendly (percentage)
- **Actionable feedback**: Not just a score, but guidance

---

## Setup Instructions

### Prerequisites

- **Python 3.10 or higher**: The code uses modern Python features
- **Microphone**: Required for audio recording
- **Speakers/Headphones**: Optional, for listening to recordings

### Step 1: Clone or Download the Project

If you have this code in a repository:
```bash
git clone <repository-url>
cd cleft-speech-assistant
```

Or if you have the files, ensure they're in a folder together.

### Step 2: Create Virtual Environment

A virtual environment isolates project dependencies from your system Python.

**Windows (PowerShell)**:
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**Windows (Command Prompt)**:
```cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

**Linux/Mac**:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Why Virtual Environment?**
- Prevents dependency conflicts between projects
- Keeps system Python clean
- Makes it easy to recreate environment on another machine
- Allows easy deletion of project without affecting system

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

This installs all required packages with their dependencies.

**What gets installed**:
- librosa (1.0.0)
- scipy (1.18.1)
- numpy (2.5.4)
- fastdtw (0.3.4)
- sounddevice (0.5.6)
- streamlit (1.65.0)

**Installation Process**:
1. pip reads requirements.txt
2. Downloads each package from PyPI (Python Package Index)
3. Installs packages and their dependencies
4. Places them in .venv/lib/site-packages

### Step 4: Verify Installation

```bash
python -c "import librosa, numpy, scipy, sounddevice, fastdtw, streamlit; print('All imports successful!')"
```

If no errors appear, installation is successful.

### Step 5: Test Microphone Access

```bash
python -c "import sounddevice as sd; print(sd.query_devices())"
```

This lists available audio devices. Ensure you have an input device (microphone).

---

## Usage Guide

### Basic Usage

1. **Activate virtual environment** (if not already active):
   ```powershell
   .venv\Scripts\Activate.ps1
   ```

2. **Run the main script**:
   ```bash
   python main.py
   ```

3. **Follow the prompts**:
   - Enter the sound to practice (e.g., "pa", "ba", "ah")
   - If no reference exists, record the reference sound
   - Record your attempt
   - View the results

### Example Session

```
Enter the sound or word to practice (e.g., 'pa', 'ba', 'ah'): pa

No baseline found for 'pa'. Let's record the target reference sound first.
Press Enter when ready to record the CLEAR target sound...
🎤 Recording for 2.0 seconds... Speak now!
 Recording complete.
Reference saved at references/pa_ref.wav.

Now test your pronunciation for: 'pa'
Press Enter when you are ready to record your attempt...
🎤 Recording for 2.0 seconds... Speak now!
 Recording complete.

Analyzing acoustic patterns...

========================================
 Target Sound      : pa
 Acoustic Distance : 42.5
 Accuracy Match    : 50.0%
 Feedback          : Partial match. Ensure firm lip closure or check for nasal air escape.
========================================
```

### Practicing Multiple Sounds

You can practice different sounds sequentially:

1. Run `python main.py`
2. Practice "pa"
3. Run again, practice "ba"
4. Run again, practice "ma"
5. Each reference is saved in `references/` for future use

### Re-recording References

If you want to re-record a reference (e.g., the first one wasn't clear):

1. Delete the old reference file:
   ```bash
   del references\pa_ref.wav
   ```
2. Run `python main.py` again
3. It will prompt to record a new reference

### Listening to Recordings

You can listen to your recordings using any audio player:

- **Windows**: Double-click the WAV file
- **Command line**: `start recordings\attempt_pa.wav`
- **Python**: Use a library like `pydub` or `simpleaudio`

### Understanding Your Results

**Score Interpretation**:
- **85-100%**: Excellent - Sound matches target very closely
- **70-84%**: Good - Minor differences in resonance or airflow
- **50-69%**: Fair - Some aspects correct, check lip closure and nasal escape
- **0-49%**: Poor - Focus on clear projection through the mouth

**Acoustic Distance**:
- Lower is better
- Represents average feature difference per frame
- Typical range: 20-90
- Below 30: Very close match
- 30-50: Good match
- 50-70: Moderate match
- Above 70: Poor match

---

## Troubleshooting

### Common Issues and Solutions

#### Issue: "ModuleNotFoundError: No module named 'sounddevice'"

**Cause**: Not using virtual environment or dependencies not installed

**Solution**:
1. Ensure virtual environment is activated:
   ```powershell
   .venv\Scripts\Activate.ps1
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Use virtual environment Python:
   ```bash
   .venv\Scripts\python.exe main.py
   ```

#### Issue: "Error: Audio input was too silent or corrupted"

**Cause**: Recording was too quiet or microphone not working

**Solutions**:
1. **Check microphone**: Ensure it's connected and not muted
2. **Speak louder**: Project your voice more
3. **Get closer to mic**: Move within 6-12 inches of microphone
4. **Check system settings**: Ensure correct input device is selected
5. **Test microphone**: Use Windows Sound Recorder to verify it works

#### Issue: "PortAudioError: Error opening InputStream"

**Cause**: Another application is using the microphone or no microphone available

**Solutions**:
1. **Close other apps**: Close Zoom, Teams, or other apps using microphone
2. **Check device**: Ensure microphone is connected
3. **Select correct device**: Modify code to specify device ID:
   ```python
   # In record_audio function
   sd.rec(..., device=1)  # Use device ID from sd.query_devices()
   ```

#### Issue: Scores are consistently very low (0-20%)

**Possible Causes**:
1. **Reference recording poor quality**: Re-record reference with clear pronunciation
2. **User speaking different sound**: Ensure you're practicing the correct sound
3. **Microphone issues**: Test with different microphone
4. **Background noise**: Record in quiet environment

**Solutions**:
1. Re-record reference with therapist or clear speaker
2. Practice simple sounds first (vowels like "ah", "ee")
3. Use headset microphone for consistent positioning
4. Record in quiet room, away from noise sources

#### Issue: Scores are consistently very high (95-100%) but speech doesn't sound right

**Possible Causes**:
1. **Reference and user are same person**: System is comparing you to yourself
2. **Both recordings poor quality**: Noise is similar in both
3. **Algorithm limitations**: DTW may not capture all speech aspects

**Solutions**:
1. Use reference from different speaker (therapist or clear speaker)
2. Ensure high-quality reference recording
3. Remember this is a tool, not replacement for professional assessment

#### Issue: "PermissionError: [Errno 13] Permission denied"

**Cause**: File is open in another program or write permissions issue

**Solutions**:
1. **Close audio players**: Close any program playing the WAV file
2. **Check permissions**: Ensure you have write access to directories
3. **Run as administrator**: On Windows, right-click and "Run as administrator"

#### Issue: Installation fails with "Microsoft Visual C++ 14.0 is required"

**Cause**: Some packages require C++ build tools on Windows

**Solution**:
1. Install Microsoft Visual C++ Build Tools from Microsoft website
2. Or use pre-built wheels:
   ```bash
   pip install --only-binary :all: -r requirements.txt
   ```

#### Issue: Virtual environment activation fails with "running scripts is disabled"

**Cause**: PowerShell execution policy restricts execution

**Solution**:
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```
Then try activation again.

### Debug Mode

To get more detailed error information, you can modify the code to add print statements:

```python
# In main.py, add after feature extraction
print(f"Reference features shape: {ref_feat.shape if ref_feat is not None else 'None'}")
print(f"User features shape: {user_feat.shape if user_feat is not None else 'None'}")
```

### Getting Help

If issues persist:
1. Check that all files are present (audio_engine.py, compare.py, main.py)
2. Verify Python version: `python --version` (should be 3.10+)
3. Reinstall dependencies: `pip install --force-reinstall -r requirements.txt`
4. Test with a simple script to verify microphone works

---

## Advanced Usage

### Customizing Parameters

You can modify parameters in the code for different use cases:

**Change recording duration** (in main.py):
```python
record_audio(ref_path, duration=3.0)  # Increase to 3 seconds
```

**Change number of MFCCs** (in audio_engine.py):
```python
def extract_features(audio_path: str, n_mfcc: int = 20):  # Use 20 instead of 13
```

**Change DTW max expected distance** (in compare.py):
```python
max_expected_distance = 100.0  # More lenient scoring
```

### Batch Processing

To process multiple recordings automatically, you could create a batch script:

```python
# batch_process.py
from audio_engine import extract_features
from compare import calculate_similarity_score, get_feedback
import os

sounds = ['pa', 'ba', 'ma', 'ah', 'ee']

for sound in sounds:
    ref_path = f"references/{sound}_ref.wav"
    user_path = f"recordings/attempt_{sound}.wav"
    
    if os.path.exists(ref_path) and os.path.exists(user_path):
        ref_feat = extract_features(ref_path)
        user_feat = extract_features(user_path)
        
        if ref_feat and user_feat:
            distance, score = calculate_similarity_score(user_feat, ref_feat)
            feedback = get_feedback(score)
            print(f"{sound}: {score}% - {feedback}")
```

### Integration with Speech Therapy

This tool can be integrated into a speech therapy workflow:

1. **Therapist creates references**: Record clear target sounds
2. **Patient practices at home**: Uses tool to get immediate feedback
3. **Progress tracking**: Save scores over time to track improvement
4. **Remote sessions**: Share recordings with therapist for remote assessment

---

## Future Enhancements

Potential improvements for the system:

1. **Graphical User Interface**: Use Streamlit for a web-based interface
2. **Visual Feedback**: Display spectrograms or waveform visualizations
3. **Multiple References**: Allow comparing against multiple reference speakers
4. **Progress Tracking**: Save scores to database and show trends over time
5. **Sound Categories**: Organize sounds by difficulty or speech category
6. **Real-time Feedback**: Provide feedback during recording (not after)
7. **Advanced Features**: Add pitch analysis, formant tracking, etc.
8. **Mobile App**: Port to mobile for on-the-go practice
9. **Therapist Dashboard**: Web portal for therapists to monitor patient progress
10. **Gamification**: Add points, levels, or achievements to encourage practice

---

## License and Attribution

This project is for educational and research purposes. The libraries used have their own licenses:
- librosa: ISC License
- numpy: BSD License
- scipy: scipy BSD License
- sounddevice: MIT License
- fastdtw: MIT License
- streamlit: Apache License 2.0

---

## Contact and Support

For questions, issues, or contributions, please refer to the project repository or contact the development team.

---

**End of Documentation**
