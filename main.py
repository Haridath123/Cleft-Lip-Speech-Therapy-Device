import os
import re
from audio_engine import record_audio, extract_features
from compare import calculate_similarity_score, get_feedback

os.makedirs("references", exist_ok=True)
os.makedirs("recordings", exist_ok=True)

target_sound = input("Enter the sound or word to practice (e.g., 'pa', 'ba', 'ah'): ").strip()
# Sanitize target_sound to prevent invalid file paths
target_sound = re.sub(r'[^a-zA-Z0-9_-]', '_', target_sound.lower())
ref_path = f"references/{target_sound}_ref.wav"

# Check if reference sound exists; if not, record one
if not os.path.exists(ref_path):
    print(f"\nNo baseline found for '{target_sound}'. Let's record the target reference sound first.")
    input("Press Enter when ready to record the CLEAR target sound...")
    record_audio(ref_path, duration=2.0)
    print(f"Reference saved at {ref_path}.\n")

print(f"\nNow test your pronunciation for: '{target_sound}'")
input("Press Enter when you are ready to record your attempt...")
user_path = f"recordings/attempt_{target_sound}.wav"
record_audio(user_path, duration=2.0)

print("\nAnalyzing acoustic patterns...")
ref_feat = extract_features(ref_path)
user_feat = extract_features(user_path)

if user_feat is None or ref_feat is None:
    print("Error: Audio input was too silent or corrupted. Try speaking closer to the mic.")
else:
    distance, score = calculate_similarity_score(user_feat, ref_feat)
    feedback = get_feedback(score)

    print("\n" + "="*40)
    print(f" Target Sound      : {target_sound}")
    print(f" Acoustic Distance : {distance}")
    print(f" Accuracy Match    : {score}%")
    print(f" Feedback          : {feedback}")
    print("="*40 + "\n")
