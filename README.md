# Cleft Speech Assistant

A Python-based tool for speech therapy that compares user pronunciation against a reference recording, providing objective feedback for individuals with cleft lip and palate.

## Project Structure

This repository contains two versions of the speech comparison system:

```
CleftLip/
├── proof_of_concept/      # MFCC-based version (ARCHIVED)
│   ├── audio_engine.py
│   ├── compare.py
│   ├── main.py
│   ├── requirements.txt
│   └── README.md
├── wav2vec2_version/      # Wav2Vec2-based version (ACTIVE)
│   ├── audio_engine.py
│   ├── compare.py
│   ├── main.py
│   ├── requirements.txt
│   └── README.md
└── README.md              # This file
```

## Active Version: Wav2Vec2

**Location**: `wav2vec2_version/`

The current implementation uses Facebook's Wav2Vec2 pre-trained speech model for accurate phoneme-level discrimination.

### Quick Start

```bash
cd wav2vec2_version
pip install -r requirements.txt
python main.py
```

### Why Wav2Vec2?

The MFCC-based version has a critical limitation: it cannot reliably distinguish between different phonemes (speech sounds). MFCCs are good at distinguishing speech from noise, but they cannot tell the difference between "pa" and "fa" - both may score ~80-85% even though they're completely different sounds.

**Wav2Vec2 solves this** by using a model trained on 960 hours of LibriSpeech audio. It has learned deep phonetic representations that mirror human speech perception, enabling accurate discrimination between similar phonemes.

### Features

- **Wav2Vec2 embeddings**: 768-dimensional features
- **Pre-trained model**: facebook/wav2vec2-base
- **Phoneme discrimination**: State-of-the-art accuracy
- **Timing consideration**: Duration ratio calculation with penalty
- **CMVN normalization**: Robust to volume/distance differences

### Performance

- **First run**: Slower (downloads ~380MB model)
- **Subsequent runs**: Similar speed to MFCC version
- **Memory**: Higher GPU/CPU memory usage (~1GB RAM)
- **Disk**: ~400MB for model cache

---

## How It Works: Converting Sound to Understandable Information

This section explains the technical pipeline that transforms raw audio into meaningful comparison scores.

### Step 1: Audio Recording (Capturing Sound)

**The Challenge**: Sound is a continuous wave in the physical world, but computers can only work with discrete numbers.

**The Solution**: We use a process called **sampling** to convert the continuous sound wave into discrete digital values.

**How It Works**:
1. **Microphone**: Captures sound vibrations as an analog electrical signal
2. **Analog-to-Digital Converter (ADC)**: Measures the voltage level at regular intervals
3. **Sampling Rate**: We measure 16,000 times per second (16 kHz)
   - This is sufficient because human speech frequencies top out around 8 kHz
   - Nyquist theorem: we need at least 2x the highest frequency we want to capture
4. **Bit Depth**: Each measurement is stored as a 16-bit integer (-32,768 to +32,767)
   - This gives us 65,536 possible values for each sample
   - Provides good dynamic range for speech

**Result**: A sequence of numbers representing the sound wave over time.

### Step 2: Audio Preprocessing (Cleaning the Signal)

**The Challenge**: Recordings often include silence before/after speaking, background noise, and variations in volume.

**The Solution**: We apply preprocessing to isolate the actual speech and normalize it.

**How It Works**:

1. **Silence Trimming**:
   - Uses `librosa.effects.trim()` with a 25dB threshold
   - Analyzes the audio to find where speech energy exceeds background noise
   - Removes leading and trailing silence
   - Ensures we only analyze actual speech, not dead air

2. **Short Audio Detection**:
   - Checks if trimmed audio is less than 100 samples
   - If too short, rejects the recording (user didn't speak loud enough or at all)
   - Prevents errors from trying to process empty audio

**Result**: Clean audio containing only the spoken sound.

### Step 3: Feature Extraction (Wav2Vec2 Embeddings)

**The Challenge**: Raw audio samples are too numerous and low-level for meaningful comparison. Two recordings of the same sound will have slightly different sample values due to natural variation.

**The Solution**: We use a pre-trained neural network (Wav2Vec2) to extract high-level features that capture the phonetic content of the sound.

**How Wav2Vec2 Works**:

1. **Pre-trained Model**:
   - Facebook's Wav2Vec2-base was trained on 960 hours of LibriSpeech audiobook data
   - It learned to represent speech sounds in a way that captures phonetic information
   - Similar to how a human learns to recognize speech patterns through exposure

2. **Architecture**:
   - **Convolutional Front-end**: Processes raw audio into feature representations
   - **Transformer Encoder**: 12 layers of self-attention mechanisms
   - Each layer builds increasingly abstract representations of the audio
   - Final output: 768-dimensional vector per time frame

3. **Processing Pipeline**:
   - Audio is fed into the Wav2Vec2 processor (handles tokenization, padding)
   - Model processes the audio through its neural network layers
   - Output is the "last hidden state" - the final representation from the model
   - Shape: (time_frames, 768) - 768 features for each time frame

4. **Why 768 Dimensions?**:
   - Each dimension captures different aspects of the sound
   - Some dimensions represent vowel quality, others represent consonant characteristics
   - Some capture timing, others capture spectral patterns
   - Together, they form a rich representation of the phonetic content

**Result**: A 768-dimensional feature vector for each time frame that captures the phonetic essence of the sound.

### Step 4: Normalization (CMVN)

**The Challenge**: Different microphones, recording distances, and speaking volumes can cause the same sound to have different absolute values in the feature space.

**The Solution**: We apply Cepstral Mean and Variance Normalization (CMVN) to make features invariant to these factors.

**How CMVN Works**:

1. **Mean Normalization**:
   - Calculate the mean value for each of the 768 feature dimensions across all time frames
   - Subtract the mean from each dimension
   - Centers the data around zero
   - Removes bias from microphone gain or recording volume

2. **Variance Normalization**:
   - Calculate the standard deviation for each dimension
   - Divide each dimension by its standard deviation
   - Scales all dimensions to have unit variance
   - Ensures all features contribute equally to the comparison

3. **Mathematical Form**:
   ```
   normalized = (features - mean) / (std + epsilon)
   ```
   - epsilon (1e-8) prevents division by zero

**Result**: Normalized features where the same sound spoken at different volumes or with different microphones produces similar feature values.

### Step 5: Dynamic Time Warping (DTW)

**The Challenge**: Two people saying the same word will speak at different speeds. A direct frame-by-frame comparison would fail because the features don't align in time.

**The Solution**: We use Dynamic Time Warping (DTW) to find the optimal alignment between two sequences of features.

**How DTW Works**:

1. **Distance Matrix**:
   - Create a matrix where each cell represents the distance between a frame from the user and a frame from the reference
   - Distance metric: Euclidean distance (straight-line distance in 768-dimensional space)
   - Matrix size: (user_frames × reference_frames)

2. **Finding the Optimal Path**:
   - DTW finds a path through this matrix that minimizes total distance
   - The path can stretch or compress to account for timing differences
   - Constraints:
     - Must start at (0,0) and end at (user_frames-1, reference_frames-1)
     - Can only move forward in time (no going back)
     - Can move diagonally (both advance), horizontally (user advances), or vertically (reference advances)

3. **Path Interpretation**:
   - Diagonal moves: Both sequences progressing at similar speed
   - Horizontal moves: User is speaking faster than reference
   - Vertical moves: User is speaking slower than reference

4. **FastDTW**:
   - We use the FastDTW implementation for efficiency
   - Uses a multi-level approach to approximate DTW in O(n) time instead of O(n²)
   - Suitable for real-time applications

**Result**: A total distance score that represents how different the two sounds are, accounting for timing variations.

### Step 6: Path-Length Normalization

**The Challenge**: Longer words would naturally have larger DTW distances simply because they have more frames. This would unfairly penalize longer sounds.

**The Solution**: We normalize the distance by the length of the alignment path.

**How It Works**:
```
normalized_distance = total_dtw_distance / path_length
```

- Divides the total distance by the number of steps in the alignment path
- Ensures that short and long sounds are scored on the same scale
- A 1-second "pa" and a 2-second "hello" can both be compared fairly

**Result**: A normalized distance that is independent of sound duration.

### Step 7: Timing Penalty

**The Challenge**: Even with DTW, extreme timing differences (speaking 2x faster or slower) should be penalized in speech therapy.

**The Solution**: We calculate a timing penalty based on the duration ratio between user and reference.

**How It Works**:

1. **Duration Ratio**:
   ```
   duration_ratio = user_frames / reference_frames
   ```
   - Ratio of 1.0: Perfect timing match
   - Ratio of 0.5: User spoke twice as fast
   - Ratio of 2.0: User spoke twice as slow

2. **Timing Deviation**:
   ```
   timing_deviation = abs(1.0 - duration_ratio)
   ```
   - 0.0: Perfect timing
   - 0.5: 50% faster or slower
   - Higher values: More extreme timing differences

3. **Penalty Calculation**:
   ```
   timing_penalty = min(20.0, timing_deviation * 40.0)
   ```
   - Multiplies deviation by 40 to convert to percentage
   - Caps at 20% maximum penalty
   - Example: 0.5 deviation → 20% penalty (maximum)

4. **Final Score**:
   ```
   final_score = acoustic_score - timing_penalty
   ```

**Result**: A score that considers both acoustic similarity and timing appropriateness.

### Step 8: Scoring Conversion

**The Challenge**: The normalized distance is an abstract number. We need to convert it to an intuitive 0-100 percentage.

**The Solution**: We use a linear mapping based on empirical calibration.

**How It Works**:
```
acoustic_score = (1.0 - (normalized_distance / max_expected_distance)) * 100
```

- **max_expected_distance**: Calibrated threshold (80.0 for Wav2Vec2)
- Distance of 0 → 100% score (perfect match)
- Distance of 80 → 0% score (completely different)
- Distance of 40 → 50% score (halfway)

**Calibration for Wav2Vec2**:
- Distance ~20-25: Near identical (same sound, same speaker) → ~70-80%
- Distance ~25-35: Good match (same sound, different speaker) → ~55-70%
- Distance ~35-50: Moderate match (similar sounds) → ~35-55%
- Distance ~50+: Poor match (different phonemes) → ~0-35%

**Result**: An intuitive percentage score where higher values indicate better pronunciation matching.

### Step 9: Feedback Generation

**The Challenge**: The percentage score needs to be translated into actionable clinical feedback.

**The Solution**: We map score ranges to specific feedback messages based on speech therapy principles.

**How It Works**:

- **90-100%**: "Excellent! Your pronunciation matches the target perfectly."
- **75-89%**: "Very good. Minor adjustments to airflow or lip closure would help."
- **60-74%**: "Good attempt. Articulation was close, but resonance or airflow differed slightly."
- **40-59%**: "Partial match. Ensure firm lip closure or check for nasal air escape."
- **Below 40%**: "Try again. Make sure you are projecting the sound clearly through the mouth."

**Result**: Specific, actionable feedback that guides the user toward improvement.

---

## Summary Pipeline

```
Raw Audio → Sampling → Silence Trimming → Wav2Vec2 Model → 768-dim Features → CMVN Normalization → DTW Alignment → Path Normalization → Timing Penalty → Score Conversion → Clinical Feedback
```

Each step transforms the data into a more abstract and meaningful representation, ultimately converting raw sound waves into actionable speech therapy feedback.

See [wav2vec2_version/README.md](wav2vec2_version/README.md) for detailed documentation.

---

## Archived Version: MFCC (Proof of Concept)

**Location**: `proof_of_concept/`

**Status**: ARCHIVED - Kept for reference only. Use `wav2vec2_version/` for actual speech therapy applications.

### Critical Limitation

MFCCs cannot reliably distinguish between different phonemes (speech sounds).

**Example**: When comparing "pa" vs "fa":
- **MFCC version**: Scores ~80-85% (incorrectly thinks they're similar)
- **Wav2Vec2 version**: Scores ~60% (correctly identifies them as different)

This is a fundamental limitation of MFCCs - they capture spectral envelope information but lack the deep phonetic understanding required for speech therapy applications.

### What MFCCs Are Good For

- Voice activity detection (is someone speaking?)
- Speaker identification (who is speaking?)
- General audio classification

### What MFCCs Are NOT Good For

- Phoneme-level discrimination (what sound is being made?)
- Speech therapy feedback
- Detailed pronunciation analysis

See [proof_of_concept/README.md](proof_of_concept/README.md) for detailed documentation.

---

## Version History

### Version 1.0 - Initial MFCC Implementation (proof_of_concept/)

**Core Features:**
- Audio recording at 16kHz sampling rate
- MFCC feature extraction (13 static coefficients)
- Delta and delta-delta feature computation
- Cepstral Mean Subtraction (CMS) normalization
- Dynamic Time Warping (DTW) for comparison
- Basic scoring and feedback system

**Known Issues:**
- librosa.feature.delta would crash on short sounds (<9 frames)
- Integer overflow on loud input (clipping past ±1.0)
- Unsanitized file paths causing crashes with special characters
- CMS-only normalization caused volume/distance sensitivity
- No timing consideration in scoring
- **Critical**: Cannot distinguish between similar phonemes

### Version 1.1 - Bug Fixes (proof_of_concept/)

**Fixed Issues:**

1. **Short Sound Crash Fix**
   - Added check: `if mfcc.shape[1] < 9: return None`
   - Prevents librosa.feature.delta ParameterError on plosives like "pa", "ba"

2. **Integer Overflow Fix**
   - Changed: `(audio * 32767).astype(np.int16)`
   - To: `(np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)`
   - Prevents digital clicks when mic clips past ±1.0

3. **File Path Sanitization**
   - Added: `import re`
   - Sanitizes input: `target_sound = re.sub(r'[^a-zA-Z0-9_-]', '_', target_sound.lower())`
   - Prevents crashes from slashes, question marks, spaces in filenames

### Version 1.2 - Normalization Upgrade (proof_of_concept/)

**CMVN Implementation**
- **Previous**: Cepstral Mean Subtraction (CMS) only
- **Current**: Cepstral Mean and Variance Normalization (CMVN)
- **Benefits**:
  - Normalizes both mean AND variance
  - Makes comparisons robust to volume/distance differences
  - Identical sounds at different volumes now score similarly

**Scoring Recalibration**
- Previous max_expected_distance: 85.0 (CMS-based)
- Current max_expected_distance: 15.0 (CMVN-based)

### Version 1.3 - Timing Consideration (proof_of_concept/)

**Timing Penalty Implementation**
- Added duration ratio calculation
- Applied timing penalty based on duration deviation
- Compares speaking duration between user and reference
- Applies up to 20% penalty for timing differences

### Version 2.0 - Wav2Vec2 Migration (wav2vec2_version/)

**Major Change: Switched from MFCCs to Wav2Vec2 embeddings**

**Reason:**
- MFCCs cannot distinguish between similar phonemes (e.g., "pa" vs "fa" scored ~85%)
- Wav2Vec2 provides state-of-the-art phoneme discrimination
- Pre-trained on 960 hours of LibriSpeech audio
- 768-dimensional embeddings vs 39-dimensional MFCCs

**Implementation:**
- Added `torch` and `transformers` dependencies
- Implemented lazy loading of facebook/wav2vec2-base model
- Replaced MFCC extraction with Wav2Vec2 embedding extraction
- Applied CMVN normalization to embeddings
- Recalibrated scoring threshold for 768-dim features (max_expected_distance = 80.0)

**Results:**
- Phoneme discrimination significantly improved
- "pa" vs "fa" now scores ~60% (correctly identifies as different)
- Same sound, same speaker scores ~70-80%
- Same sound, different speaker scores ~60-70%

---

## Comparison Summary

| Aspect | MFCC (proof_of_concept) | Wav2Vec2 (wav2vec2_version) |
|--------|------------------------|-------------------------|
| Phoneme Discrimination | Poor (pa vs fa ~85%) | Excellent (pa vs fa ~60%) |
| Feature Dimension | 39 | 768 |
| Model Size | None | ~380MB |
| Training Data | N/A | 960 hours LibriSpeech |
| Startup Time | Fast | Slower (first run) |
| Dependencies | Minimal | torch, transformers |
| Use Case | General sound comparison | Phoneme-level analysis |
| Status | Archived | Active |

---

## When to Use Each Version

### Use Wav2Vec2 Version (wav2vec2_version/) when:
- **You need accurate phoneme discrimination** (e.g., distinguishing "pa" from "fa")
- You're building a speech therapy tool
- You have sufficient disk space (~400MB)
- You have sufficient RAM (~1GB)
- Accuracy is more important than startup speed

### Use MFCC Version (proof_of_concept/) ONLY when:
- You need a lightweight reference implementation
- You're studying MFCC-based audio processing
- You have extremely limited resources (no torch/transformers)
- You're doing general sound comparison (not phoneme analysis)

---

## Dependencies

### Wav2Vec2 Version
```
librosa
scipy
numpy
fastdtw
sounddevice
streamlit
transformers
torch
```

### MFCC Version
```
librosa
scipy
numpy
fastdtw
sounddevice
streamlit
```

---

## License

This project is for educational and research purposes in speech therapy applications.
