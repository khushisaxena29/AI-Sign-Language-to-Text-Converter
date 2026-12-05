import os
import cv2
import mediapipe as mp
import pandas as pd

# -------------------------------
# Initialize MediaPipe Hands
# -------------------------------
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# -------------------------------
# Paths
# -------------------------------
images_folder = "dataset_images"  # folder with subfolders: Indian
output_folder = "dataset"         # folder to save CSV

# Create output folder if it doesn't exist
if not os.path.exists(output_folder):
    os.mkdir(output_folder)
elif not os.path.isdir(output_folder):
    os.remove(output_folder)
    os.mkdir(output_folder)

# -------------------------------
# List to store all keypoints
# -------------------------------
all_data = []

# -------------------------------
# Function to extract keypoints from an image
# -------------------------------
def extract_keypoints(img, hands):
    # Resize if too small
    if img.shape[0] < 100 or img.shape[1] < 100:
        img = cv2.resize(img, (224, 224))

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result = hands.process(img_rgb)
    if result.multi_hand_landmarks:
        hand_landmarks = result.multi_hand_landmarks[0]
        coords = []
        for lm in hand_landmarks.landmark:
            coords.append(lm.x)
            coords.append(lm.y)
        return coords
    return None

# -------------------------------
# Process each class folder
# -------------------------------
with mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.5) as hands:  # lower confidence
    for class_label in os.listdir(images_folder):
        class_folder = os.path.join(images_folder, class_label)
        if not os.path.isdir(class_folder):
            continue
        
        print(f"Processing class: {class_label}")
        processed_count = 0
        failed_images = []

        # Loop through subclass folders (1, 2, ..., A, ..., Z)
        for subclass_label in os.listdir(class_folder):
            subclass_folder = os.path.join(class_folder, subclass_label)
            if not os.path.isdir(subclass_folder):
                continue

            # Loop through images inside each subclass folder
            for img_name in os.listdir(subclass_folder):
                img_path = os.path.join(subclass_folder, img_name)

                # Skip if not a file
                if not os.path.isfile(img_path):
                    continue

                # Only read image files
                if not img_path.lower().endswith(('.png', '.jpg', '.jpeg')):
                    continue

                img = cv2.imread(img_path)
                if img is None:
                    print(f"Warning: Could not read {img_path}")
                    continue

                keypoints = extract_keypoints(img, hands)
                if keypoints:
                    keypoints.append(subclass_label)  # add subclass label as target
                    all_data.append(keypoints)
                    processed_count += 1
                else:
                    failed_images.append(img_path)

        print(f"Processed {processed_count} images for class '{class_label}'")
        if failed_images:
            print(f"Failed to detect hands in {len(failed_images)} images for class '{class_label}'")
            for f in failed_images:
                print(f"  {f}")

# -------------------------------
# Save all data to a single CSV
# -------------------------------
cols = [f"x{i}" for i in range(1, 21+1)] + [f"y{i}" for i in range(1, 21+1)] + ["label"]
df = pd.DataFrame(all_data, columns=cols)
csv_path = os.path.join(output_folder, "isl_keypoints.csv")
df.to_csv(csv_path, index=False)

print(f"\nKeypoints CSV saved at: {csv_path}")
print(f"Total samples: {len(all_data)}")
