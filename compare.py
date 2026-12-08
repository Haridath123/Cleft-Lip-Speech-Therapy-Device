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

    # Compute fast DTW path using Euclidean distance between feature frames
    distance, path = fastdtw(u_frames, r_frames, dist=euclidean)

    # Normalize distance by alignment path length so longer words aren't penalized
    normalized_distance = distance / len(path)

    # Convert distance to an intuitive percentage (tuned for 39-feature MFCCs)
    # Typical normalized distances range from ~25 (near identical) to ~90+ (completely off)
    max_expected_distance = 85.0
    score = max(0.0, min(100.0, (1.0 - (normalized_distance / max_expected_distance)) * 100))

    return round(normalized_distance, 2), round(score, 1)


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
