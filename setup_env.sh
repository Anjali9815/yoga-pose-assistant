#!/bin/bash

echo "Starting environment setup for Jetson inference..."

# --- 1. Aggressive Cleanup of Conflicting PIP OpenCV ---
echo "1. Cleaning up residual pip OpenCV files..."
pip3 uninstall opencv-python opencv-contrib-python opencv-python-headless -y
rm -rf /usr/local/lib/python3.8/dist-packages/cv2/
rm -rf /usr/local/lib/python3.8/dist-packages/opencv*

# --- 2. Install/Verify Required Packages ---
echo "2. Installing required library versions..."

# Install the correct NumPy version to avoid the 'np.float' error
pip3 install numpy==1.23.5

# Install the correct Scikit-learn version to match your model
pip3 install scikit-learn==1.3.2 joblib==1.4.2

# Install the system OpenCV (relies on previous apt installation)
sudo apt update
sudo apt install -y python3-opencv

# --- 3. Apply the Critical TLS Linker Fix ---
echo "3. Applying static TLS linker fix (libgomp preload)..."
# Set the environment variable to force the linker to load libgomp first.
# You can put this line directly into your ~/.bashrc or run it before your script.
export LD_PRELOAD=/usr/lib/aarch64-linux-gnu/libgomp.so.1

echo "Setup complete. You can now run your script."
