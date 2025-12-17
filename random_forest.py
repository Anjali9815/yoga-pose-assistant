import pandas as pd
import joblib
import json
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score 
from sklearn.svm import SVC 
from sklearn.linear_model import LogisticRegression 
import numpy as np 

# Set random state for reproducibility
RANDOM_STATE = 42

# ---------------------------------------
# 1. Load all 8 datasets
# ---------------------------------------
print("Loading all 8 pose datasets...")

# Load the initial 3 files (from previous context)
df1 = pd.read_csv("Dataset_BaddhaKonasana_Angles_YOLO.csv")
df2 = pd.read_csv("Dataset_ArdhaChandrasana_Angles_YOLO.csv")
df3 = pd.read_csv("Dataset_Natarajasana_Angles_YOLO.csv")

# Load the 5 new files
df4 = pd.read_csv("Dataset_Downward_dog_Angles_YOLO.csv")
df5 = pd.read_csv("Dataset_Triangle_Angles_YOLO.csv")
# Note: Assuming this file name should end in .csv, matching the others
df6 = pd.read_csv("Dataset_UtkataKonasana_Angles_YOLO.csv") 
df7 = pd.read_csv("Dataset_Veerabhadrasana_Angles_YOLO.csv")
df8 = pd.read_csv("Dataset_Vrukshasana_Angles_YOLO.csv")


# Assign pose labels
df1["pose"] = "BaddhaKonasana"
df2["pose"] = "ArdhaChandrasana"
df3["pose"] = "Natarajasana"
df4["pose"] = "DownwardDog"
df5["pose"] = "Triangle"
df6["pose"] = "UtkataKonasana"
df7["pose"] = "Veerabhadrasana"
df8["pose"] = "Vrukshasana"

# Concatenate all 8 DataFrames
df_list = [df1, df2, df3, df4, df5, df6, df7, df8]
df = pd.concat(df_list, ignore_index=True)

print(f"Loaded a total of {len(df)} samples across the following {df['pose'].nunique()} classes:")
print(df['pose'].unique().tolist())

# ---------------------------------------
# 2. Select angle features
# ---------------------------------------
features = [
    "left_elbow_angle", "right_elbow_angle",
    "left_shoulder_angle", "right_shoulder_angle",
    "left_knee_angle", "right_knee_angle",
]

X = df[features]
y = df["pose"]

# Split data into 80% training and 20% testing (stratified to ensure class balance)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

# ---------------------------------------
# 3. Model Benchmarking
# ---------------------------------------
# Compare different algorithms suitable for classification on structured data.
models = {
    "LogisticRegression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE, n_jobs=-1), 
    "SVM (RBF Kernel)": SVC(kernel="rbf", random_state=RANDOM_STATE),
    "RandomForest": RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)
}

results = {}
best_model = None
best_accuracy = 0.0

print("\n--- Model Benchmarking (Training and Test Accuracy) ---")
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    test_accuracy = accuracy_score(y_test, y_pred)
    
    # Use 5-fold cross-validation on the full dataset for a robust score
    cv_score = np.mean(cross_val_score(model, X, y, cv=5, n_jobs=-1))

    results[name] = {"Accuracy": test_accuracy, "CrossVal": cv_score}
    print(f"[{name: <20}] Test Acc: {test_accuracy:.4f} | 5-Fold CV Acc: {cv_score:.4f}")

    if test_accuracy > best_accuracy:
        best_accuracy = test_accuracy
        best_model = model

print(f"\nBest model selected: {type(best_model).__name__} with Test Accuracy: {best_accuracy:.4f}")

# ---------------------------------------
# 4. Final Evaluation of Best Model (RandomForest)
# ---------------------------------------
clf = best_model
y_pred_final = clf.predict(X_test)

print("\n--- Final Evaluation of RandomForestClassifier ---")
print(f"Training Set Accuracy (Internal): {clf.score(X_train, y_train):.4f}")
print(f"Test Set Accuracy (Unseen Data): {best_accuracy:.4f}")

print("\nDetailed Classification Report (Test Set):")
print(classification_report(y_test, y_pred_final))


# ---------------------------------------
# 5. Save Model and Artifacts
# ---------------------------------------
joblib.dump(clf, "Output/Random_Forest/yoga_pose_classifier.pkl")
print("\nSaved: yoga_pose_classifier.pkl")

with open("Output/Random_Forest/feature_order.json", "w") as f:
    json.dump(features, f, indent=4)
print("Saved: feature_order.json")

# ---------------------------------------
# 6. Save correct posture angle ranges
# ---------------------------------------
angle_ranges = {}

for pose in df["pose"].unique():
    subset = df[df["pose"] == pose]
    angle_ranges[pose] = {
        "mean": subset[features].mean().to_dict(),
        "std": subset[features].std().to_dict()
    }

with open("Output/Random_Forest/angle_reference_ranges.json", "w") as f:
    json.dump(angle_ranges, f, indent=4)

print("Saved: angle_reference_ranges.json")
