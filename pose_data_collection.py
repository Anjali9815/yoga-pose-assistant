import os
import math
import pandas as pd
from ultralytics import YOLO

# ------------------------------------------------------------
# 1) Load YOLO pose model
# ------------------------------------------------------------
model = YOLO("yolov8n-pose.pt")   # or another *-pose model you downloaded

# COCO keypoint indices for YOLO pose (17 points)
NOSE          = 0
LEFT_EYE      = 1
RIGHT_EYE     = 2
LEFT_EAR      = 3
RIGHT_EAR     = 4
LEFT_SHOULDER = 5
RIGHT_SHOULDER= 6
LEFT_ELBOW    = 7
RIGHT_ELBOW   = 8
LEFT_WRIST    = 9
RIGHT_WRIST   = 10
LEFT_HIP      = 11
RIGHT_HIP     = 12
LEFT_KNEE     = 13
RIGHT_KNEE    = 14
LEFT_ANKLE    = 15
RIGHT_ANKLE   = 16

# ------------------------------------------------------------
# # 2) Helper functions
# # ------------------------------------------------------------
# def run_yolo_pose(image_path):
#     """
#     Run YOLO pose on an image path.
#     Returns:
#         kp_dict: {ID: (x, y, score)} for one person, or {} if no pose.
#     """
#     results = model(image_path, verbose=False)
#     if len(results) == 0 or results[0].keypoints is None:
#         return {}

#     # take first detected person
#     kpts_xy = results[0].keypoints.xy[0]      # [num_kpts, 2] in pixels
#     kpts_conf = results[0].keypoints.conf[0]  # [num_kpts]

#     kp_dict = {}
#     for i, (pt, conf) in enumerate(zip(kpts_xy, kpts_conf)):
#         x, y = float(pt[0]), float(pt[1])
#         score = float(conf)
#         if score > 0:   # keep all detected
#             kp_dict[i] = (x, y, score)

#     return kp_dict

def run_yolo_pose(image_path):
    """
    Run YOLO pose on an image path.
    Returns:
        kp_dict: {ID: (x, y, score)} for one person, or {} if no pose.
    """
    results = model(image_path, verbose=False)

    if len(results) == 0 or results[0].keypoints is None:
        return {}

    # If keypoints exist but YOLO detected None
    if results[0].keypoints.xy is None:
        return {}

    if len(results[0].keypoints.xy) == 0:
        return {}

    # take first detected person (safe now)
    kpts_xy = results[0].keypoints.xy[0]      # [num_kpts, 2] in pixels
    kpts_conf = results[0].keypoints.conf[0]  # [num_kpts]

    kp_dict = {}
    for i, (pt, conf) in enumerate(zip(kpts_xy, kpts_conf)):
        x, y = float(pt[0]), float(pt[1])
        score = float(conf)
        if score > 0:
            kp_dict[i] = (x, y, score)

    return kp_dict


def calculateAngle(p1, p2, p3):
    x1, y1, _ = p1
    x2, y2, _ = p2
    x3, y3, _ = p3
    angle = math.degrees(
        math.atan2(y3 - y2, x3 - x2) -
        math.atan2(y1 - y2, x1 - x2)
    )
    if angle < 0:
        angle += 360
    return angle


def angles_finder(kp_dict):
    angles = {}

    def add_angle(name, id1, id2, id3):
        if id1 in kp_dict and id2 in kp_dict and id3 in kp_dict:
            angles[name] = calculateAngle(
                kp_dict[id1], kp_dict[id2], kp_dict[id3]
            )

    add_angle('left_elbow_angle',    LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST)
    add_angle('right_elbow_angle',   RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST)
    add_angle('left_shoulder_angle', LEFT_ELBOW, LEFT_SHOULDER, LEFT_HIP)
    add_angle('right_shoulder_angle',RIGHT_HIP, RIGHT_SHOULDER, RIGHT_ELBOW)
    add_angle('left_knee_angle',     LEFT_HIP, LEFT_KNEE, LEFT_ANKLE)
    add_angle('right_knee_angle',    RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE)

    return angles

# ------------------------------------------------------------
# 3) Paths and DataFrame
# ------------------------------------------------------------
IMG_DIR = "images/Triangle/Images"
OUT_CSV = "Dataset_Triangle_Angles_YOLO.csv"

df = pd.DataFrame(
    columns=[
        "Label",
        "left_elbow_angle",
        "right_elbow_angle",
        "left_shoulder_angle",
        "right_shoulder_angle",
        "left_knee_angle",
        "right_knee_angle",
    ]
)

# ------------------------------------------------------------
# 4) Loop over images
# ------------------------------------------------------------
for fname in os.listdir(IMG_DIR):
    if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
        continue

    img_path = os.path.join(IMG_DIR, fname)

    kp_dict = run_yolo_pose(img_path)

    print("\nImage:", img_path)
    print("Detected keypoint IDs:", sorted(kp_dict.keys()))

    if not kp_dict:
        print("  -> No pose detected, skipping")
        continue

    angles = angles_finder(kp_dict)
    if len(angles) == 0:
        print("  -> No angles could be computed, skipping")
        continue

    row = {
        "Label": img_path,
        "left_elbow_angle":    angles.get("left_elbow_angle"),
        "right_elbow_angle":   angles.get("right_elbow_angle"),
        "left_shoulder_angle": angles.get("left_shoulder_angle"),
        "right_shoulder_angle":angles.get("right_shoulder_angle"),
        "left_knee_angle":     angles.get("left_knee_angle"),
        "right_knee_angle":    angles.get("right_knee_angle"),
    }

    df = pd.concat(
        [df, pd.DataFrame.from_records([row])],
        ignore_index=True,
    )
import numpy as np
print(df.head())
df.to_csv(OUT_CSV, index=False)
print(f"Saved CSV to: {OUT_CSV}")
print(df.isnull().sum())

print("***")
df.fillna(np.nan, inplace=True)
df.replace(["", np.inf], np.nan, inplace=True)
print(df.isnull().sum())
