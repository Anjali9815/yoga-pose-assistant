# Jetson Yoga Pose Assistant  
### Real-Time Pose Detection & Classification using YOLO + RandomForest (Jetson-Optimized)

---

## 🚀 Overview

**Jetson Yoga Pose Assistant** is an advanced real-time pose classification system built for **NVIDIA Jetson devices**, combining:

- **YOLOv8-Pose** for fast GPU-accelerated keypoint detection  
- **RandomForest Classifier** for robust multi-class yoga pose prediction  
- **Jetson Utils** for high-performance camera/image handling  
- **Custom angle-based feature engineering** for interpretable ML  

The objective is to deliver a **low-latency, on-device yoga assistant** capable of recognizing poses, providing feedback, and running efficiently on edge AI hardware.

---

# 🧱 System Architecture

```
                +-------------------------------+
                |     Yoga Pose Image / Video   |
                +-------------------------------+
                                |
                                v
                     [ YOLOv8-Pose Model ]
                  - Detects 17 keypoints
                  - Runs entirely on GPU
                                |
                                v
                   Angle Feature Engineering
                  - Elbow, Shoulder, Knee Angles
                  - Hip alignment & custom metrics
                                |
                                v
                 RandomForest ML Classifier (8 Poses)
                  - Predicts yoga pose label
                  - Outputs confidence score
                                |
                                v
                Real-Time Feedback on Jetson Display
```

---

# 🧪 Supported Yoga Poses

- ArdhaChandrasana  
- BaddhaKonasana  
- Vrukshasana  
- Downward Dog  
- Triangle  
- Natarajasana  
- UtkataKonasana  
- Veerabhadrasana  

---

# 🧠 ML Model Benchmarking  
RandomForest was selected as the final classifier after comparing multiple models.

### **Model Performance Summary**

| Model | Test Accuracy | Cross‑Validation |
|-------|--------------|------------------|
| ⭐ **RandomForestClassifier** | **78.12%** | **78.72%** |
| SVM (RBF Kernel) | 71.88% | 71.61% |
| Logistic Regression | 44.79% | 55.11% |

---

### **Pose‑wise F1‑Scores (RandomForest)**

| Pose | F1‑Score | Pose | F1‑Score |
|------|----------|------|----------|
| ⭐ BaddhaKonasana | **0.96** | ArdhaChandrasana | 0.64 |
| ⭐ Vrukshasana | **0.91** | Triangle | 0.69 |
| DownwardDog | 0.80 | Natarajasana | 0.70 |
| UtkataKonasana | 0.80 | Veerabhadrasana | 0.76 |

---

# 🎯 Key Features

### ✔ Real-Time GPU Pose Detection  
Runs at **25–35 FPS** on Jetson Nano / Xavier / Orin.

### ✔ Modular Architecture  
Separate modules for dataset creation, angle extraction, model training, and inference.

### ✔ Jetson‑Optimized Pipeline  
No heavy CPU-bound frameworks.  
YOLO + Jetson Utils ensure smooth CUDA acceleration.

---

# 📸 Jetson Real-Time Results

Below images come from:  
`yoga-pose-assistant/jetson-result/`

<p align="center">
  <img src="jetson-result/Screenshot%20from%202025-12-09%2011-56-44.png" width="350"/>
  <img src="jetson-result/Screenshot%20from%202025-12-09%2011-58-19.png" width="350"/>
</p>

<p align="center">
  <img src="jetson-result/Screenshot%20from%202025-12-09%2012-00-35.png" width="350"/>
  <img src="jetson-result/Screenshot%20from%202025-12-09%2012-04-18.png" width="350"/>
</p>

---

# ⚙️ Jetson Setup & Troubleshooting

### Jetson devices often face issues with:
❌ scikit‑learn  
❌ OpenCV pip conflicts  
❌ TLS memory allocation errors (`cannot allocate memory in static TLS block`)

### ✔ FIXED using the environment setup script below:

```bash
#!/bin/bash
echo "Starting environment setup for Jetson inference..."

# 1. Clean conflicting OpenCV builds
pip3 uninstall opencv-python opencv-contrib-python opencv-python-headless -y
rm -rf /usr/local/lib/python3.8/dist-packages/cv2/
rm -rf /usr/local/lib/python3.8/dist-packages/opencv*

# 2. Install correct dependencies
pip3 install numpy==1.23.5
pip3 install scikit-learn==1.3.2 joblib==1.4.2

sudo apt update
sudo apt install -y python3-opencv

# 3. Critical TLS Fix
export LD_PRELOAD=/usr/lib/aarch64-linux-gnu/libgomp.so.1

echo "Setup complete."
```

---

# 📦 Repository Structure

```
yoga-pose-assistant/
│
├── data/
│   ├── images/
│   ├── angles/
│   └── results/
│
├── model/
│   ├── yoga_pose_classifier.pkl
│   ├── feature_order.json
│   └── angle_reference_ranges.json
│
├── src/
│   ├── yolo_pose_angles.py
│   ├── train_random_forest.py
│   ├── yoga_pose_predict_image.py
│   └── yoga_pose_predict_realtime.py
│
└── jetson-result/
```

---

# ▶️ Usage

### **1️⃣ Generate Angle Dataset**
```bash
python3 yolo_pose_angles.py
```

### **2️⃣ Train RandomForest Model**
```bash
python3 train_random_forest.py
```

### **3️⃣ Predict Pose on an Image**
```bash
python3 yoga_pose_predict_image.py test1.jpg
```

### **4️⃣ Real-Time Jetson Camera Inference**
```bash
python3 yoga_pose_predict_realtime.py /dev/video0 display://0
```

---

# 🔮 Future Enhancements

- Add LSTM/Transformers for temporal pose correction  
- Posture scoring system with feedback  
- Multi-person yoga detection  
- On-device TFLite/GPU TensorRT acceleration  
- Mobile app integration  

---

# 🙏 Acknowledgements

Dataset inspired by:  
https://github.com/Manoj-2702/Yoga_Poses-Dataset

YOLO Pose by Ultralytics  
Jetson Utils & Jetson Inference by NVIDIA  

---

# 📄 License  
MIT License — free for personal and commercial use.