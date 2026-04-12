import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.efficientnet import preprocess_input

# Import your custom preprocessor
from ml.preprocess import EmotionPreprocessor 

# 1. Configuration & Model Loading
MODEL_PATH = 'ml/models/efficientnetb0_final.h5'
EMOTION_LABELS = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

print("Loading Adaptive Learning System Model...")
model = load_model(MODEL_PATH)
preprocessor = EmotionPreprocessor(target_size=(224, 224))

# 2. Initialize Webcam
cap = cv2.VideoCapture(0)
print("Starting Webcam... Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    # 3. Detect and crop the face using MediaPipe
    face_img = preprocessor.detect_and_crop(frame)
    
    # Resize to EfficientNet's required input size
    resized_face = cv2.resize(face_img, (224, 224))
    
    # 4. Prepare for the model
    img_array = np.expand_dims(resized_face, axis=0).astype('float32')
    img_array = preprocess_input(img_array) # Applies EfficientNet scaling

    # 5. Prediction
    predictions = model.predict(img_array, verbose=0)
    max_index = np.argmax(predictions[0])
    emotion = EMOTION_LABELS[max_index]
    confidence = predictions[0][max_index]

    # 6. Display formatting
    label = f"{emotion} ({confidence*100:.1f}%)"
    
    # Draw the text on the main frame
    cv2.putText(frame, label, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 
                1, (0, 255, 0), 2, cv2.LINE_AA)
    
    # Show the video feed
    cv2.imshow('Adaptive Learning System - Emotion Tracker', frame)

    # Press 'q' to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()