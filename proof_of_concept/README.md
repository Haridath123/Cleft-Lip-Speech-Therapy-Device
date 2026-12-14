# Proof of Concept - MFCC-Based Speech Comparison

**Status**: ARCHIVED - This version is kept for reference only. Use `../wav2vec2_version/` for the active implementation.

## Critical Limitation

This implementation uses MFCC (Mel-Frequency Cepstral Coefficients) features. While MFCCs are effective for:
- Distinguishing speech from silence/noise
- General sound classification
- Basic audio analysis

**MFCCs cannot reliably distinguish between different phonemes (speech sounds).**

### Example: "pa" vs "fa" Comparison

When comparing the bilabial plosive "pa" with the labiodental fricative "fa":
- **This MFCC version**: Scores ~80-85% (incorrectly thinks they're similar)
- **Wav2Vec2 version**: Scores ~60% (correctly identifies them as different)

This is a fundamental limitation of MFCCs - they capture spectral envelope information but lack the deep phonetic understanding required for speech therapy applications.

## Features

- **Audio Processing**: 16kHz mono recording with clipping protection
- **Feature Extraction**: MFCCs (13 static + 13 delta + 13 delta-delta = 39 features)
- **Normalization**: Cepstral Mean and Variance Normalization (CMVN)
- **Comparison**: Dynamic Time Warping (DTW) with Euclidean distance
- **Timing**: Duration ratio calculation with timing penalty
- **Bug Fixes**: 
  - Short sound crash fix (minimum 9 frames)
  - Integer overflow fix (audio clipping)
  - File path sanitization

## Why This Version Was Replaced

The MFCC approach is suitable for:
- Voice activity detection (is someone speaking?)
- Speaker identification (who is speaking?)
- General audio classification

But it is **not suitable** for:
- Phoneme-level discrimination (what sound is being made?)
- Speech therapy feedback
- Detailed pronunciation analysis

For speech therapy, we need to distinguish between similar phonemes like "pa" vs "fa", "ba" vs "da", etc. This requires the deep phonetic representations that only pre-trained speech models like Wav2Vec2 can provide.

## When to Use This Version

Use this version ONLY if:
- You need a lightweight reference implementation
- You're studying MFCC-based audio processing
- You have extremely limited resources (no torch/transformers)
- You're doing general sound comparison (not phoneme analysis)

**For actual speech therapy use, use the Wav2Vec2 version in `../wav2vec2_version/`**
