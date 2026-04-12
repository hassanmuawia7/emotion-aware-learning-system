import tensorflow as tf
import mediapipe as mp
import cv2
import numpy as np

print("--- Compatibility Check ---")
print(f"TensorFlow: {tf.__version__}")
print(f"MediaPipe: {mp.__version__}")
print(f"NumPy: {np.__version__}")

# Quick check to ensure Keras can initialize without crashing
try:
    from tensorflow.keras.models import load_model
    print("Keras Load Status: Ready")
except Exception as e:
    print(f"Keras Load Error: {e}")