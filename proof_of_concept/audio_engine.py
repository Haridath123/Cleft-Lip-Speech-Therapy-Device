import numpy as np
import sounddevice as sd
import scipy.io.wavfile as wav
import librosa

SAMPLE_RATE = 16000  # Standard sampling rate for speech models


def record_audio(filename: str, duration: float = 2.5):
    """Records audio from the microphone and saves as a mono WAV file."""
    print(f"🎤 Recording for {duration} seconds... Speak now!")
    audio = sd.rec(int(duration * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1, dtype='float32')
    sd.wait()
    print(" Recording complete.")
    
    # Save as 16-bit PCM WAV (clip to prevent overflow on loud input)
    scaled_audio = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
    wav.write(filename, SAMPLE_RATE, scaled_audio)
    return filename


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

    # Check if audio is long enough for delta computation (requires at least 9 frames)
    if mfcc.shape[1] < 9:
        return None

    # 4. Deltas: capture temporal changes/dynamics between sounds
    mfcc_delta = librosa.feature.delta(mfcc)
    mfcc_delta2 = librosa.feature.delta(mfcc, order=2)

    # Stack: 13 static + 13 velocity + 13 acceleration = 39 features per frame
    combined_features = np.vstack([mfcc, mfcc_delta, mfcc_delta2])

    # 5. Cepstral Mean and Variance Normalization (normalize against mic volume/distance)
    mean = np.mean(combined_features, axis=1, keepdims=True)
    std = np.std(combined_features, axis=1, keepdims=True)
    normalized = (combined_features - mean) / (std + 1e-8)
    return normalized
