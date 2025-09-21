import cv2
import mediapipe as mp
import numpy as np
import streamlit as st
import csv
import os
import time

# --- Streamlit Application UI ---
st.set_page_config(page_title="Yoga AI Trainer", layout="wide")
st.markdown(
    """
    <style>
    .reportview-container {
        background: #f0f2f6;
    }
    .main .block-container {
        padding-top: 2rem;
    }
    .stButton>button {
        background-color: #4CAF50;
        color: white;
        padding: 15px 32px;
        text-align: center;
        text-decoration: none;
        display: inline-block;
        font-size: 16px;
        margin: 4px 2px;
        cursor: pointer;
        border-radius: 12px;
        border: none;
        box-shadow: 0 4px 8px 0 rgba(0,0,0,0.2);
        transition: 0.3s;
    }
    .stButton>button:hover {
        box-shadow: 0 8px 16px 0 rgba(0,0,0,0.2);
        transform: scale(1.05);
    }
    .st-emotion-cache-1pxx9f1 h1 {
        text-align: center;
        color: #1a1a1a;
        font-family: 'Times New Roman', Times, serif;
    }
    .st-emotion-cache-1pxx9f1 h3 {
        text-align: center;
        color: #333;
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.title("🧘‍♀️ Real-time Yoga AI Trainer")
st.markdown("### Welcome to your personal yoga instructor!")

# --- Setup and Initialization ---
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

# Check if the pose data file exists before starting the app
POSE_DATA_FILE = "yoga_feats.csv"
if not os.path.exists(POSE_DATA_FILE):
    st.error(f"Error: The '{POSE_DATA_FILE}' file was not found. Please run 'python pose_data_extractor.py' first.")
    st.stop()

# Load the reference pose data from the CSV file
yoga_poses = {}
with open(POSE_DATA_FILE, 'r') as csvfile:
    reader = csv.DictReader(csvfile)
    for row in reader:
        pose_name = row.pop('pose_name')
        yoga_poses[pose_name] = {k: float(v) for k, v in row.items()}

pose_sequence = list(yoga_poses.keys())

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

def calculate_accuracy(user_angles, target_angles):
    """Calculates the accuracy score based on the difference between user and target angles."""
    if not user_angles:
        return 0
    total_error = 0
    num_joints = 0
    for joint, target_angle in target_angles.items():
        if joint in user_angles:
            error = abs(user_angles[joint] - target_angle)
            normalized_error = error / 180.0
            total_error += normalized_error
            num_joints += 1
    if num_joints == 0:
        return 0
    average_normalized_error = total_error / num_joints
    accuracy = (1.0 - average_normalized_error) * 100
    return max(0, min(100, int(accuracy)))

# --- Streamlit Session State Management ---
if 'current_pose_index' not in st.session_state:
    st.session_state.current_pose_index = 0
if 'accuracy' not in st.session_state:
    st.session_state.accuracy = 0
if 'start_stream' not in st.session_state:
    st.session_state.start_stream = False

# --- Streamlit App Layout ---
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("IP Webcam Video Stream")
    ip_url = st.text_input("Enter your IP Webcam URL:", "http://<IP_ADDRESS>:<PORT>/video")
    
    if st.button("Start Stream"):
        st.session_state.start_stream = True
        
    if st.session_state.start_stream:
        # Placeholder for video feed
        video_placeholder = st.empty()
        
        # Initialize pose detection model
        pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)
        
        # Connect to the IP webcam URL
        cap = cv2.VideoCapture(ip_url)
        
        if not cap.isOpened():
            st.error("Error: Could not connect to IP Webcam stream. Please check the URL.")
            st.session_state.start_stream = False
        else:
            st.success("Connected to IP Webcam! Processing video feed...")
            while st.session_state.start_stream:
                ret, frame = cap.read()
                if not ret:
                    st.warning("Failed to read frame from stream. Stopping.")
                    st.session_state.start_stream = False
                    break
                
                # Flip the frame horizontally for a mirrored view
                frame = cv2.flip(frame, 1)

                # Convert the BGR frame to RGB for MediaPipe
                image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image_rgb.flags.writeable = False

                # Process the frame
                results = pose.process(image_rgb)
                image_rgb.flags.writeable = True

                # Draw landmarks and calculate accuracy
                if results.pose_landmarks:
                    mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
                    landmarks = results.pose_landmarks.landmark
                    user_angles = get_landmark_angles(landmarks)
                    
                    if pose_sequence:
                        current_pose_name = pose_sequence[st.session_state.current_pose_index]
                        target_angles = yoga_poses[current_pose_name]
                        st.session_state.accuracy = calculate_accuracy(user_angles, target_angles)
                        
                        # Draw overlay text
                        cv2.putText(frame, f"Pose: {current_pose_name}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
                        cv2.putText(frame, f"Accuracy: {st.session_state.accuracy}%", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
                        
                        if st.session_state.accuracy >= 80:
                            cv2.putText(frame, "Great job! Hold the pose!", (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
                else:
                    cv2.putText(frame, "No pose detected. Please step back.", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)

                # Display the processed frame
                video_placeholder.image(frame, channels="BGR", use_column_width=True)

            cap.release()

with col2:
    st.header("Yoga Session")
    st.markdown(
        """
        <div style="background-color:#F5F5F5;padding:10px;border-radius:10px;text-align:center;">
        <h3 style="color:#333;margin:0;">Current Pose</h3>
        <h1 style="color:#5a5a5a;font-size:3em;margin:0;">
        """
        + (pose_sequence[st.session_state.current_pose_index] if pose_sequence else "No Poses") +
        """
        </h1>
        </div>
        """,
        unsafe_allow_html=True
    )
    
    st.image("https://placehold.co/600x400/222/FFF?text=Yoga+Pose+Image", use_column_width=True)
    st.write(f"")
    
    st.subheader("Accuracy Score")
    st.progress(st.session_state.accuracy / 100)
    st.markdown(f"<h3 style='text-align: center;'>{st.session_state.accuracy}%</h3>", unsafe_allow_html=True)
    
    if st.session_state.accuracy >= 80:
        st.success("You are doing great! Keep it up!")

    if st.button("Next Pose"):
        st.session_state.current_pose_index = (st.session_state.current_pose_index + 1) % len(pose_sequence)
        st.session_state.accuracy = 0
        st.experimental_rerun()

    if st.button("Reset"):
        st.session_state.current_pose_index = 0
        st.session_state.accuracy = 0
        st.experimental_rerun()