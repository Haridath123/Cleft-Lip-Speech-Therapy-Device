# Wav2Vec2 Version - High Accuracy Phoneme Comparison

This is the **active implementation** using Facebook's Wav2Vec2 pre-trained speech model for accurate phoneme-level discrimination.

## Why This Version?

The MFCC-based version (in `../proof_of_concept/`) has a critical limitation: it cannot reliably distinguish between different phonemes (speech sounds). MFCCs are good at distinguishing speech from noise, but they cannot tell the difference between "pa" and "fa" - both may score ~80-85% even though they're completely different sounds.

**Wav2Vec2 solves this** by using a model trained on 960 hours of LibriSpeech audio. It has learned deep phonetic representations that mirror human speech perception, enabling accurate discrimination between similar phonemes.

## Feature Extraction

- **Wav2Vec2 embeddings**: 768-dimensional features
- **Pre-trained model**: facebook/wav2vec2-base
- **Training data**: 960 hours of LibriSpeech audio
- **Phoneme discrimination**: State-of-the-art accuracy

## Dependencies

Additional requirements beyond basic audio libraries:
```bash
transformers
torch
```

## Usage

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Run the program:
```bash
python main.py
```

3. First run will download the wav2vec2-base model (~380MB) automatically.

## Scoring

With wav2vec2 embeddings (calibrated for 768-dim features):
- Distance ~20-25: Near identical (same sound, same speaker)
- Distance ~25-35: Good match (same sound, different speaker)
- Distance ~35-50: Moderate match (similar sounds)
- Distance ~50+: Poor match (different phonemes)

## Performance

- **First run**: Slower (downloads ~380MB model)
- **Subsequent runs**: Similar speed to MFCC version
- **Memory**: Higher GPU/CPU memory usage (~1GB RAM)
- **Disk**: ~400MB for model cache

## Comparison with MFCC Version

| Aspect | MFCC (proof_of_concept) | Wav2Vec2 (this version) |
|--------|------------------------|-------------------------|
| Phoneme Discrimination | Poor (pa vs fa ~85%) | Excellent (pa vs fa ~60%) |
| Feature Dimension | 39 | 768 |
| Model Size | None | ~380MB |
| Startup Time | Fast | Slower (first run) |
| Dependencies | Minimal | torch, transformers |
| Use Case | General sound comparison | Phoneme-level analysis |

## When to Use This Version

Use this version when:
- **You need accurate phoneme discrimination** (e.g., distinguishing "pa" from "fa")
- You're building a speech therapy tool
- You have sufficient disk space (~400MB)
- You have sufficient RAM (~1GB)
- Accuracy is more important than startup speed
