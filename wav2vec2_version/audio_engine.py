import numpy as np
import sounddevice as sd
import scipy.io.wavfile as wav
import librosa
import torch
from transformers import Wav2Vec2Model, Wav2Vec2Processor

SAMPLE_RATE = 16000  # Standard sampling rate for speech models

# Load wav2vec2 model and processor (lazy load on first use)
_model = None
_processor = None

def get_model():
    global _model, _processor
    if _model is None:
        print("Loading wav2vec2 model (this may take a moment on first run)...")
        _processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base")
        _model = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base")
        _model.eval()
        print("Model loaded.")
    return _model, _processor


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


def extract_features(audio_path: str):
    """
    Loads audio and extracts wav2vec2 embeddings for accurate phoneme-level comparison.
    Returns normalized feature matrix: shape (features, time_frames).
    """
    # 1. Load audio at 16kHz mono
    y, sr = librosa.load(audio_path, sr=SAMPLE_RATE)

    # 2. Trim silence (top_db=25 removes background noise/dead air)
    y_trimmed, _ = librosa.effects.trim(y, top_db=25)

    if len(y_trimmed) < 100:  # Audio too short / empty
        return None

    # 3. Get wav2vec2 model
    model, processor = get_model()

    # 4. Process audio for wav2vec2
    inputs = processor(y_trimmed, sampling_rate=SAMPLE_RATE, return_tensors="pt", padding=True)

    with torch.no_grad():
        hidden_states = model(**inputs).last_hidden_state

    # 5. Convert to numpy and transpose to (features, time_frames)
    embeddings = hidden_states.squeeze(0).cpu().numpy().T  # Shape: (768, time_frames)

    # 6. Normalize embeddings (mean + variance normalization)
    mean = np.mean(embeddings, axis=1, keepdims=True)
    std = np.std(embeddings, axis=1, keepdims=True)
    normalized = (embeddings - mean) / (std + 1e-8)

    return normalized
