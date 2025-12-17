import sys
import joblib
import cv2
import math
import json
import joblib
import numpy as np
from ultralytics import YOLO

# --- Jetson Nano Configuration ---
# Explicitly target the GPU for inference
DEVICE = 'cuda:0' 
# Use half-precision (FP16) for significant speedup on NVIDIA hardware
HALF_PRECISION = True 
# Minimum confidence (0.0 to 1.0) required for EACH critical keypoint 
# to allow a pose prediction. Adjust this value if you need more or less strictness.
MIN_KEYPOINT_CONFIDENCE = 0.6 
# --- End Configuration ---

# ---------------------------------------
# Load classifier + feature order
# ---------------------------------------
try:
    # Load the trained scikit-learn classifier
    clf = joblib.load("Output/Random_Forest/yoga_pose_classifier.pkl")
    print("Classifier loaded: yoga_pose_classifier.pkl")
except FileNotFoundError:
    print("Error: Classifier file 'yoga_pose_classifier.pkl' not found.")
    sys.exit(1)
except Exception as e:
    # Catches the scikit-learn version mismatch error
    print(f"Error loading classifier (version mismatch likely): {e}")
    sys.exit(1)


try:
    # Load the order of features (angles) used during training
    with open("Output/Random_Forest/feature_order.json", "r") as f:
        FEATURES = json.load(f)
    print("Features loaded: feature_order.json")
except FileNotFoundError:
    print("Error: Feature order file 'feature_order.json' not found.")
    sys.exit(1)


# ---------------------------------------
# Load YOLO model
# ---------------------------------------
# Use the smallest, fastest pre-trained pose model
model = YOLO("yolov8n-pose.pt")

# Keypoints indices (COCO order for YOLO pose)
LEFT_SH, RIGHT_SH = 5, 6
LEFT_EL, RIGHT_EL = 7, 8
LEFT_WR, RIGHT_WR = 9, 10
LEFT_HP, RIGHT_HP = 11, 12
LEFT_KN, RIGHT_KN = 13, 14
LEFT_AN, RIGHT_AN = 15, 16

## --- Helper Functions ---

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
    # Run YOLOv8 inference with Jetson optimizations
    results = model(
        frame, 
        device=DEVICE, 
        half=HALF_PRECISION, 
        verbose=False,
        conf=0.4 # Use a lower threshold for person detection, rely on keypoint conf
    )

    # If no person detected
    if len(results[0].keypoints.xy) == 0:
        annotated = results[0].plot()
        return None, annotated

    # Take the first detected person (Index 0)
    pts = results[0].keypoints.xy[0].cpu().numpy()
    confs = results[0].keypoints.conf[0].cpu().numpy().flatten()
    
    # 2. Keypoint Visibility Check (Guardrail)
    
    # Indices of all keypoints involved in the 6 angle calculations
    critical_indices = [
        LEFT_SH, RIGHT_SH, LEFT_EL, RIGHT_EL, LEFT_WR, RIGHT_WR, 
        LEFT_HP, RIGHT_HP, LEFT_KN, RIGHT_KN, LEFT_AN, RIGHT_AN
    ]
    
    # Check if ALL critical keypoints meet the minimum confidence threshold
    all_critical_visible = True
    for index in critical_indices:
        if confs[index] < MIN_KEYPOINT_CONFIDENCE:
            all_critical_visible = False
            break 

    if not all_critical_visible:
        # Prediction is unreliable, return None
        annotated = results[0].plot()
        # Draw a warning message
        cv2.putText(annotated, "AWAITING VISIBLE KEYPOINTS", (20, 80), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2, cv2.LINE_AA)
        return None, annotated
        
    # 3. If check passes, proceed with calculation and prediction

    # Compute angles
    angles = extract_angles(pts)

    # Prepare input for classifier
    X = np.array([angles[f] for f in FEATURES]).reshape(1, -1)

    # Predict pose
    pred = clf.predict(X)[0]

    annotated = results[0].plot()
    return pred, annotated

# ---------------------------------------
# Main: video / webcam loop
# ---------------------------------------
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 realtime_yoga_classifier.py <camera_index|video_path>")
        print("Examples:")
        print("python3 realtime_yoga_classifier.py 0")
        print("python3 realtime_yoga_classifier.py yoga_video.mp4")
        sys.exit(1)

    source = sys.argv[1]
    
    # Open the video source
    cap = None
    if source.isdigit():
        camera_index = int(source)
        cap = cv2.VideoCapture(camera_index)
    else:
        cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"Cannot open video source: {source}")
        print("Hint: If using a Jetson CSI camera, you may need a GStreamer pipeline string.")
        sys.exit(1)

    print("Video source opened. Press 'q' to quit.")
    
    # Main Loop
    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            print("No frame received (end of video or camera error).")
            break

        # Run pose prediction
        pred, annotated = predict_pose_from_frame(frame)

        # Overlay prediction text
        if pred is not None:
            text = f"Pose: {pred}"
            color = (0, 255, 0) # Green for a valid prediction
        else:
            text = "Processing..."
            color = (0, 0, 255) # Red/Blue for waiting/no detection

        cv2.putText(
            annotated,
            text,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            color,
            2,
            cv2.LINE_AA
        )
        
        
        # Show the frame
        cv2.imshow("Yoga Pose Realtime", annotated)

        # Quit on 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Session ended.")
