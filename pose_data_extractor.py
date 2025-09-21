import cv2
import mediapipe as mp
import numpy as np
import csv
import os
from PIL import Image

# --- Setup and Initialization ---
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)

# Path to the directory containing sub-folders of yoga pose images
IMAGE_DIR = "yoga_images"
OUTPUT_FILE = "yoga_feats.csv"

# --- Helper Functions ---
def calculate_angle(a, b, c):
    """Calculates the angle between three points (a, b, c)."""
    a_coords = np.array([a.x, a.y])
    b_coords = np.array([b.x, b.y])
    c_coords = np.array([c.y, c.y])

    ab = a_coords - b_coords
    cb = c_coords - b_coords

    dot_product = np.dot(ab, cb)
    magnitude_ab = np.linalg.norm(ab)
    magnitude_cb = np.linalg.norm(cb)
    angle = np.degrees(np.arccos(dot_product / (magnitude_ab * magnitude_cb)))

    return angle

def get_landmark_angles(landmarks):
    """Calculates key joint angles from MediaPipe landmarks."""
    if not landmarks:
        return {}

    shoulder_left = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value]
    elbow_left = landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value]
    wrist_left = landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value]
    
    shoulder_right = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value]
    elbow_right = landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value]
    wrist_right = landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value]

    hip_left = landmarks[mp_pose.PoseLandmark.LEFT_HIP.value]
    knee_left = landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value]
    ankle_left = landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value]

    hip_right = landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value]
    knee_right = landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value]
    ankle_right = landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value]

    angles = {
        "left_elbow": calculate_angle(shoulder_left, elbow_left, wrist_left),
        "right_elbow": calculate_angle(shoulder_right, elbow_right, wrist_right),
        "left_shoulder": calculate_angle(hip_left, shoulder_left, elbow_left),
        "right_shoulder": calculate_angle(hip_right, shoulder_right, elbow_right),
        "left_knee": calculate_angle(hip_left, knee_left, ankle_left),
        "right_knee": calculate_angle(hip_right, knee_right, ankle_right)
    }
    return angles

def process_all_poses():
    """Processes all images in the yoga_images directory and saves the data."""
    if not os.path.exists(IMAGE_DIR):
        print(f"Error: Directory '{IMAGE_DIR}' not found. Please create it and add your pose images.")
        return

    pose_data = {}
    print("Starting pose data extraction...")
    
    for pose_name in os.listdir(IMAGE_DIR):
        pose_folder = os.path.join(IMAGE_DIR, pose_name)
        if not os.path.isdir(pose_folder):
            continue
            
        print(f"Processing pose: {pose_name}")
        all_angles = {
            "left_elbow": [], "right_elbow": [],
            "left_shoulder": [], "right_shoulder": [],
            "left_knee": [], "right_knee": [],
        }
        
        # Specific image files to process
        image_files = ['1.png', '2.png', '3.png']
        
        if not image_files:
            print(f"No images specified. Skipping.")
            continue
            
        for image_file in image_files:
            image_path = os.path.join(pose_folder, image_file)
            
            # Check if the image file exists
            if not os.path.exists(image_path):
                print(f"Warning: Image '{image_file}' not found in '{pose_folder}'. Skipping.")
                continue

            # Use Pillow to open the image and convert it to a format OpenCV can use
            img_pil = Image.open(image_path).convert('RGB')
            img_np = np.array(img_pil)
            image_rgb = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
            
            # Process the image with MediaPipe
            results = pose.process(image_rgb)

            # Extract angles if landmarks are detected
            angles = {}
            if results.pose_landmarks:
                angles = get_landmark_angles(results.pose_landmarks.landmark)
            
            if angles:
                for key, value in angles.items():
                    all_angles[key].append(value)
                    
        # Calculate the average angle for each joint for this pose
        avg_angles = {key: np.mean(values) if values else 0 for key, values in all_angles.items()}
        pose_data[pose_name] = avg_angles
        print(f"  - Extracted average data for '{pose_name}'.")

    # Save the processed data to a CSV file
    with open(OUTPUT_FILE, 'w', newline='') as csvfile:
        fieldnames = ['pose_name'] + list(next(iter(pose_data.values())).keys()) if pose_data else []
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        
        writer.writeheader()
        for pose_name, angles in pose_data.items():
            row = {'pose_name': pose_name, **angles}
            writer.writerow(row)
        
    print(f"\nPose data extraction complete! Data saved to {OUTPUT_FILE}")

if __name__ == "__main__":
    process_all_poses()
