# ==========================================
# 1_extract_landmarks.py
# Using New MediaPipe Tasks API
# ==========================================

import os
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import pandas as pd
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")

# ---------------- Configuration ----------------
DATASET_PATH = r"../Dataset/asl_alphabet_train"   # Apna path yahan set karo
OUTPUT_CSV = "landmarks_data/asl_landmarks.csv"
MODEL_PATH = "hand_landmarker.task"                       # Model file ka path
MAX_IMAGES_PER_CLASS = 1200
CLASSES = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

os.makedirs("landmarks_data", exist_ok=True)

# ---------------- MediaPipe Setup (New API) ----------------
base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.5
)
detector = vision.HandLandmarker.create_from_options(options)


def extract_landmarks(image):
    """
    Extract 21 hand landmarks relative to wrist using new MediaPipe Tasks API.
    """
    # Convert BGR to RGB
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)

    detection_result = detector.detect(mp_image)

    if detection_result.hand_landmarks:
        landmarks = detection_result.hand_landmarks[0]

        # Wrist (index 0) as origin
        base_x = landmarks[0].x
        base_y = landmarks[0].y

        row = []
        for lm in landmarks:
            row.extend([lm.x - base_x, lm.y - base_y])
        return row

    return None


# ---------------- Main Extraction ----------------
data = []
labels = []

print("Starting landmark extraction (New MediaPipe API)...\n")

for label in CLASSES:
    folder_path = os.path.join(DATASET_PATH, label)

    if not os.path.exists(folder_path):
        print(f"Folder not found: {folder_path}")
        continue

    image_files = [f for f in os.listdir(folder_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    successful = 0
    print(f"Processing class: {label}")

    for img_name in tqdm(image_files, desc=f"  {label}"):
        if successful >= MAX_IMAGES_PER_CLASS:
            break

        img_path = os.path.join(folder_path, img_name)
        image = cv2.imread(img_path)

        if image is None:
            continue

        landmarks = extract_landmarks(image)

        if landmarks is not None:
            data.append(landmarks)
            labels.append(label)
            successful += 1

    print(f"  → Successfully extracted: {successful} images\n")

# ---------------- Save CSV ----------------
columns = []
for i in range(1, 22):
    columns.extend([f"x{i}", f"y{i}"])

df = pd.DataFrame(data, columns=columns)
df["label"] = labels
df.to_csv(OUTPUT_CSV, index=False)

print("=" * 55)
print("Extraction Completed!")
print(f"Total samples : {len(df)}")
print(f"Features      : {df.shape[1] - 1}")
print(f"Classes       : {df['label'].nunique()}")
print(f"Saved to      : {OUTPUT_CSV}")
print("=" * 55)
print("\nClass distribution:")
print(df["label"].value_counts().sort_index())