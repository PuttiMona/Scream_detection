import os
import shutil
import glob

# Paths
raw_data = r"C:\Users\chara\Desktop\PROJECTS\screem_detection\dataset\raw"
output_folder = r"C:\Users\chara\Desktop\PROJECTS\screem_detection\dataset\updated_dataset"

positive_folder = os.path.join(raw_data, "positive")
negative_folder = os.path.join(raw_data, "negative")

# Create output folders
positive_out = os.path.join(output_folder, "positive")
negative_out = os.path.join(output_folder, "negative")
os.makedirs(positive_out, exist_ok=True)
os.makedirs(negative_out, exist_ok=True)

# Process positive -> scream
for i, filepath in enumerate(glob.glob(os.path.join(positive_folder, "**", "*.wav"), recursive=True), start=1):
    new_name = f"scream_{i}.wav"
    shutil.copy(filepath, os.path.join(positive_out, new_name))

# Process negative -> not_scream
for i, filepath in enumerate(glob.glob(os.path.join(negative_folder, "**", "*.wav"), recursive=True), start=1):
    new_name = f"not_scream_{i}.wav"
    shutil.copy(filepath, os.path.join(negative_out, new_name))

print("✅ All .wav files renamed and saved in:", output_folder)
