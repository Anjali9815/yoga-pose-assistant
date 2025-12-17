import streamlit as st
import cv2
import math
import json
import joblib
import numpy as np
from ultralytics import YOLO
from PIL import Image

# --- 1. CONFIGURATION AND UI SETUP ---
st.set_page_config(
    page_title="Jetson Yoga Pose Classifier",
    page_icon="🧘",
    layout="wide"
)
st.title("🧘 Real-Time Yoga Assistant (Jetson Nano) 🚀")

# --- 2. GLOBAL CONSTANTS AND CACHED RESOURCES ---

# Jetson Nano Configuration (Used inside predict_pose_from_frame)
DEVICE = 'cuda:0' 
HALF_PRECISION = True 
# Minimum confidence (0.0 to 1.0) required for EACH critical keypoint
MIN_KEYPOINT_CONFIDENCE = 0.6 

# Keypoints indices (COCO order for YOLO pose)
LEFT_SH, RIGHT_SH = 5, 6
LEFT_EL, RIGHT_EL = 7, 8
LEFT_WR, RIGHT_WR = 9, 10
LEFT_HP, RIGHT_HP = 11, 12
LEFT_KN, RIGHT_KN = 13, 14
LEFT_AN, RIGHT_AN = 15, 16

# Use Streamlit caching for resources that load once and don't change
@st.cache_resource
def load_resources():
    try:
        # Load the trained scikit-learn classifier
        clf = joblib.load("yoga_pose_classifier.pkl")
    except Exception as e:
        st.error(f"Error loading classifier (yoga_pose_classifier.pkl). Please check file and Scikit-learn versions (Error: {e}).")
        st.stop()
    
    try:
        # Load the order of features (angles)
        with open("feature_order.json", "r") as f:
            features = json.load(f)
    except FileNotFoundError:
        st.error("Error: Feature order file 'feature_order.json' not found.")
        st.stop()

    try:
        # Load the YOLO model
        model = YOLO("yolov8n-pose.pt")
    except Exception as e:
        st.error(f"Error loading YOLOv8 model: {e}")
        st.stop()
        
    return clf, features, model

# Load all necessary resources
clf, FEATURES, model = load_resources()

# --- 3. HELPER FUNCTIONS (FROM YOUR CODE) ---

def angle(p1, p2, p3):
    """Calculates the angle (0-360) between three keypoints (p1-p2-p3)."""
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = p3
    
    ang = math.degrees(
        math.atan2(y3 - y2, x3 - x2) -
        math.atan2(y1 - y2, x1 - x2)
    )
    if ang < 0:
        ang += 360
    return ang

def extract_angles(pts):
    """Computes a dictionary of key joint angles from 17 keypoints (pts)."""
    return {
        "left_elbow_angle": angle(pts[LEFT_SH], pts[LEFT_EL], pts[LEFT_WR]),
        "right_elbow_angle": angle(pts[RIGHT_SH], pts[RIGHT_EL], pts[RIGHT_WR]),
        "left_shoulder_angle": angle(pts[LEFT_EL], pts[LEFT_SH], pts[LEFT_HP]),
        "right_shoulder_angle": angle(pts[RIGHT_EL], pts[RIGHT_SH], pts[RIGHT_HP]), 
        "left_knee_angle": angle(pts[LEFT_HP], pts[LEFT_KN], pts[LEFT_AN]),
        "right_knee_angle": angle(pts[RIGHT_HP], pts[RIGHT_KN], pts[RIGHT_AN]),
    }

def predict_pose_from_frame(frame):
    """
    Run YOLO pose with CUDA/FP16 optimization and keypoint visibility check.
    Returns: (pred_label or None, annotated_frame)
    """
    global model, clf, FEATURES, DEVICE, HALF_PRECISION, MIN_KEYPOINT_CONFIDENCE
    
    # Run YOLOv8 inference with Jetson optimizations
    results = model(
        frame, 
        device=DEVICE, 
        half=HALF_PRECISION, 
        verbose=False,
        conf=0.4 # Use a lower threshold for person detection
    )

    # If no person detected
    if len(results[0].keypoints.xy) == 0:
        annotated = results[0].plot()
        return None, annotated

    # Take the first detected person (Index 0)
    pts = results[0].keypoints.xy[0].cpu().numpy()
    confs = results[0].keypoints.conf[0].cpu().numpy().flatten()
    
    # 2. Keypoint Visibility Check (Guardrail)
    critical_indices = [
        LEFT_SH, RIGHT_SH, LEFT_EL, RIGHT_EL, LEFT_WR, RIGHT_WR, 
        LEFT_HP, RIGHT_HP, LEFT_KN, RIGHT_KN, LEFT_AN, RIGHT_AN
    ]
    
    all_critical_visible = True
    for index in critical_indices:
        if confs[index] < MIN_KEYPOINT_CONFIDENCE:
            all_critical_visible = False
            break 

    annotated = results[0].plot()

    if not all_critical_visible:
        # Prediction is unreliable, return None
        cv2.putText(annotated, "AWAITING VISIBLE KEYPOINTS", (20, 80), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2, cv2.LINE_AA)
        return None, annotated
        
    # 3. If check passes, proceed with calculation and prediction
    angles = extract_angles(pts)
    X = np.array([angles[f] for f in FEATURES]).reshape(1, -1)
    pred = clf.predict(X)[0]

    return pred, annotated

# --- 4. STREAMLIT MAIN LOOP ---

# Sidebar for controls
st.sidebar.header("⚙️ Controls")
st.sidebar.info("Model weights are loaded and cached.")

# Camera selection
source_options = ["0 (Webcam/CSI)", "1", "2"] # You might need to adjust these indices
selected_source = st.sidebar.selectbox("Camera Source Index", source_options)
camera_index = int(selected_source.split(' ')[0])

# Start/Stop Button logic
if 'run_detection' not in st.session_state:
    st.session_state.run_detection = False

def start_stop_detection():
    st.session_state.run_detection = not st.session_state.run_detection

st.sidebar.button("🔴 Start/Stop Detection", on_click=start_stop_detection)

# Main content layout
col1, col2 = st.columns([3, 1])

video_placeholder = col1.empty()
pose_box = col2.empty()

# --- Video Processing Loop ---
if st.session_state.run_detection:
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        st.error(f"Cannot open video source: {camera_index}. Check permissions or index.")
        st.session_state.run_detection = False
    else:
        st.info("✅ Video feed started.")
        
        while st.session_state.run_detection:
            ret, frame = cap.read()
            if not ret or frame is None:
                st.error("⚠️ No frame received. Stopping.")
                st.session_state.run_detection = False
                break

            # --- RUN YOUR CORE LOGIC ---
            pred, annotated = predict_pose_from_frame(frame)
            
            # --- UI Update ---
            
            # Convert BGR annotated frame to RGB for Streamlit
            annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            
            # Display the video frame
            video_placeholder.image(annotated_rgb, caption="Live Pose Detection", use_column_width=True)

            # Update the status box
            if pred is not None:
                pose_box.markdown(
                    f"**Predicted Pose:** <span style='font-size: 28px; color: #00FF00;'>{pred}</span>", 
                    unsafe_allow_html=True
                )
            else:
                pose_box.markdown(
                    "**Status:** <span style='font-size: 28px; color: #FFA500;'>Processing / Keypoints Low Confidence</span>", 
                    unsafe_allow_html=True
                )
            
        # Cleanup
        cap.release()
        st.info("🛑 Detection Stopped.")

else:
    col1.warning("Press 'Start/Stop Detection' in the sidebar to begin.")
