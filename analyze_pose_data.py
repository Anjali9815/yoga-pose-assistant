import matplotlib
matplotlib.use("Agg")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns        # <-- ADD THIS
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression



# -------------------------------------------------------
# 1. LOAD DATASETS
# -------------------------------------------------------
df1 = pd.read_csv("Dataset_BaddhaKonasana_Angles_YOLO.csv")
df2 = pd.read_csv("Dataset_ArdhaChandrasana_Angles_YOLO.csv")

df1["pose"] = "BaddhaKonasana"
df2["pose"] = "ArdhaChandrasana"

df = pd.concat([df1, df2], ignore_index=True)

print("\nLoaded dataset:")
print(df.head())
print("\nClass counts:")
print(df["pose"].value_counts())

# -------------------------------------------------------
# 2. SUMMARY TABLE: MEAN, STD, DIFFERENCE
# -------------------------------------------------------
angles = [
    "left_elbow_angle", "right_elbow_angle",
    "left_shoulder_angle", "right_shoulder_angle",
    "left_knee_angle", "right_knee_angle"
]

summary = {}

for angle in angles:
    a = df1[angle].mean()
    b = df2[angle].mean()
    summary[angle] = {
        "BaddhaKonasana_mean": a,
        "ArdhaChandrasana_mean": b,
        "Difference": abs(a - b)
    }

summary_df = pd.DataFrame(summary).T
print("\n=== ANGLE DIFFERENCE TABLE ===")
print(summary_df)

summary_df.to_csv("angle_difference_table.csv", index=True)
print("Saved: angle_difference_table.csv")

# -------------------------------------------------------
# 3. ANGLE DISTRIBUTION PLOTS (boxplots)
# -------------------------------------------------------
for angle in angles:
    plt.figure(figsize=(7,4))
    sns.boxplot(x="pose", y=angle, data=df)
    plt.title(f"Distribution of {angle} by Pose")
    plt.savefig(f"plot_box_{angle}.png")
    plt.close()

print("Saved boxplots for each angle.")

# -------------------------------------------------------
# 4. PCA 2D VISUALIZATION
# -------------------------------------------------------
X = df[angles]
y = df["pose"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

pca = PCA(n_components=2)
components = pca.fit_transform(X_scaled)

plt.figure(figsize=(7,5))
sns.scatterplot(x=components[:,0], y=components[:,1], hue=y)
plt.title("PCA Clustering of Yoga Poses")
plt.savefig("pca_pose_clusters.png")
plt.close()

print("Saved PCA cluster plot.")

# -------------------------------------------------------
# 5. CORRELATION HEATMAP
# -------------------------------------------------------
plt.figure(figsize=(8,6))
sns.heatmap(df[angles].corr(), annot=True, cmap="coolwarm")
plt.title("Angle Correlation Matrix")
plt.savefig("correlation_matrix.png")
plt.close()

print("Saved correlation heatmap.")

# -------------------------------------------------------
# 6. MODEL BENCHMARKING
# -------------------------------------------------------
models = {
    "RandomForest": RandomForestClassifier(),
    "SVM": SVC(kernel="rbf"),
    "LogisticRegression": LogisticRegression(max_iter=1000)
}

results = {}

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    cv_score = cross_val_score(model, X, y, cv=5).mean()
    results[name] = {"Accuracy": acc, "CrossVal": cv_score}
    print(f"\n{name} → Accuracy: {acc:.3f}, Cross-val: {cv_score:.3f}")

# results_df = pd.DataFrame(results).T
# results_df.to_csv("Output/Random_Forest/model_benchmark_results.csv")
