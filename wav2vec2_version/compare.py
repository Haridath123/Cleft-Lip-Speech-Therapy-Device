import numpy as np
from fastdtw import fastdtw
from scipy.spatial.distance import euclidean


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

    print(f"DEBUG: User features shape: {u_frames.shape}")
    print(f"DEBUG: Ref features shape: {r_frames.shape}")
    print(f"DEBUG: User feature stats - mean: {np.mean(u_frames):.4f}, std: {np.std(u_frames):.4f}")
    print(f"DEBUG: Ref feature stats - mean: {np.mean(r_frames):.4f}, std: {np.std(r_frames):.4f}")
    print(f"DEBUG: Feature dimension: {u_frames.shape[1]} (wav2vec2 embeddings)")

    # Calculate timing difference (duration ratio)
    user_duration = u_frames.shape[0]
    ref_duration = r_frames.shape[0]
    duration_ratio = user_duration / ref_duration if ref_duration > 0 else 1.0
    timing_deviation = abs(1.0 - duration_ratio)  # 0 = perfect timing match, higher = worse

    print(f"DEBUG: User duration: {user_duration} frames, Ref duration: {ref_duration} frames")
    print(f"DEBUG: Duration ratio: {duration_ratio:.3f}, Timing deviation: {timing_deviation:.3f}")

    # Compute fast DTW path using Euclidean distance between feature frames
    distance, path = fastdtw(u_frames, r_frames, dist=euclidean)

    print(f"DEBUG: Raw DTW distance: {distance}")
    print(f"DEBUG: Path length: {len(path)}")

    # Normalize distance by alignment path length so longer words aren't penalized
    normalized_distance = distance / len(path)

    print(f"DEBUG: Normalized distance: {normalized_distance}")

    # Convert distance to an intuitive percentage (tuned for 768-dim wav2vec2 embeddings)
    # With wav2vec2, typical normalized distances range from ~30 (near identical) to ~80+ (completely off)
    max_expected_distance = 80.0
    acoustic_score = max(0.0, min(100.0, (1.0 - (normalized_distance / max_expected_distance)) * 100))

    # Apply timing penalty (max 20% penalty for extreme timing differences)
    timing_penalty = min(20.0, timing_deviation * 40.0)  # 0.5 deviation = 20% penalty
    final_score = acoustic_score - timing_penalty

    print(f"DEBUG: Acoustic score: {acoustic_score:.1f}%, Timing penalty: {timing_penalty:.1f}%")

    return round(normalized_distance, 2), round(max(0.0, final_score), 1)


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
